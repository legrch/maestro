"""Run-owned OpenCode admission and observed exclusions; no persistent state."""
from contextlib import contextmanager
import threading
import os
import re
import stat
import tempfile
import hashlib
import fcntl
import time


def solo_model(model):
    return isinstance(model, str) and model.startswith('opencode-go/') and model.rsplit('/', 1)[-1] in (
        'qwen3.8-flash', 'kimi-k3.1-pro', 'kimi-k3', 'deepseek-v4-pro')


class AdmissionStopped(Exception):
    def __init__(self, status):
        self.status = status


class OpenCodeRun:
    def __init__(self, policy=None, cancelled=None, clock=None, training=None):
        self.clock = clock or time.monotonic
        self.policy = policy
        # Registry-flagged training IDs (training families always count);
        # dropped for Vault workspaces before dispatch.
        self.training = frozenset(training or ())
        self.cancelled = cancelled or (lambda: False)
        self.scope = os.environ.get("SPINE_OPENCODE_RUN")
        if self.scope is not None and re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", self.scope) is None:
            raise ValueError("invalid-opencode-run-scope")
        self.local = threading.local()
        self.condition = threading.Condition()
        self.active = 0
        self.exclusive = False
        self.waiting = 0
        self.excluded_models = set()
        self.go_pool_exhausted = False
        self.go_deepseek_region_unavailable = False
        self.lifetime_unresolved = False

    def exclusion(self, model, workspace=None):
        from opencode_policy import model_eligible, training_excluded
        if not model_eligible(model, self.policy):
            return 'policy-ineligible'
        excluded = training_excluded(model, workspace, self.training)
        if excluded:
            return excluded
        with self.condition:
            if model in self.excluded_models:
                return 'observed-model-limit'
            if model.startswith('opencode-go/') and self.go_pool_exhausted:
                return 'observed-go-pool-limit'
            if model.startswith('opencode-go/deepseek-') and self.go_deepseek_region_unavailable:
                return 'observed-region-unavailable'
        return None

    def observe(self, model, result):
        details = result.result if isinstance(result.result, dict) else {}
        evidence = result.evidence
        # Only a result produced after the installed CLI was handed to Process
        # carries these lifetime observations. Predispatch refusals do not.
        dispatched_cli = (details.get('transport') == 'installed-opencode-cli'
                          and not (evidence and evidence.dispatch == 'not-started')
                          and details.get('worker_dispatched') is not False)
        if dispatched_cli and (details.get('root_reaped') is not True
                               or details.get('cleanup_complete') is not True):
            with self.condition:
                self.lifetime_unresolved = True
                self.condition.notify_all()
            if self.scope is not None:
                fd = getattr(self.local, 'scope_fd', None)
                if fd is not None:
                    if os.pwrite(fd, b'1', 0) != 1:
                        raise OSError('opencode-lifetime-marker-write-failed')
                else:
                    # Normal callers observe inside admission, but direct users
                    # must publish the same fail-closed scope marker as well.
                    fd = self._scope_fd()
                    try:
                        if os.pwrite(fd, b'1', 0) != 1:
                            raise OSError('opencode-lifetime-marker-write-failed')
                    finally:
                        os.close(fd)
            return
        # A retired repository reviewer may have used read tools; its typed
        # limit still names an exhausted model for the rest of this run.
        if not (evidence and evidence.root_reaped is True and evidence.cleanup_complete is True
                and (evidence.proof_kind == 'readonly-cli-attempt' and evidence.tool_effects is False
                     or evidence.proof_kind == 'readonly-repository-attempt')):
            return
        with self.condition:
            if result.status == 'quota':
                self.excluded_models.add(model)
                if model.startswith('opencode-go/') and result.result.get('quota_scope') == 'pool':
                    self.go_pool_exhausted = True
            elif result.status == 'provider-unavailable' and result.result.get('region_unavailable') is True:
                self.go_deepseek_region_unavailable = True

    @contextmanager
    def admit(self, candidate, deadline, cancelled=None):
        cancelled = cancelled or self.cancelled
        model = candidate.route.model
        solo = solo_model(model)
        acquired = False
        with self.condition:
            if solo:
                self.waiting += 1
            try:
                while True:
                    if self.lifetime_unresolved:
                        raise AdmissionStopped('cancelled')
                    if cancelled():
                        raise AdmissionStopped('cancelled')
                    if self.clock() >= deadline:
                        raise AdmissionStopped('timeout')
                    if not self.exclusive and (self.active == 0 if solo else self.waiting == 0):
                        self.active += 1
                        self.exclusive = solo
                        acquired = True
                        break
                    self.condition.wait(min(.05, max(0, deadline - self.clock())))
            finally:
                if solo:
                    self.waiting -= 1
                if not acquired:
                    self.condition.notify_all()
        try:
            with self.cross_process(solo, deadline, cancelled):
                previous = getattr(self.local, 'model', None)
                self.local.model = model
                try:
                    yield
                finally:
                    self.local.model = previous
        finally:
            with self.condition:
                self.active -= 1
                if solo:
                    self.exclusive = False
                self.condition.notify_all()

    def _scope_fd(self, suffix=""):
        token = hashlib.sha256(self.scope.encode()).hexdigest()[:24]
        path = os.path.join(tempfile.gettempdir(), f'spine-opencode-{os.getuid()}-{token}{suffix}.lock')
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        info = os.fstat(fd)
        if not (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
                and info.st_nlink == 1 and stat.S_IMODE(info.st_mode) & 0o077 == 0):
            os.close(fd)
            raise ValueError('unqualified-opencode-run-lock')
        return fd

    @contextmanager
    def cross_process(self, solo, deadline, cancelled):
        """Only helpers explicitly bound to the same Maestro run share this lock.

        Keep the inode for the scope lifetime: unlinking on each release
        would let newcomers lock a different inode while an old holder runs.
        A single byte marks unresolved process cleanup; no prompts, results or
        review receipts are stored here. Any unexpected content fails closed.
        A registry mutex makes writer intent visible before later readers can
        acquire the main lock. Each solo holds one of 24 intent locks, which
        the OS releases on process exit; registry files are never unlinked.
        """
        if self.scope is None:
            yield
            return
        fd = self._scope_fd()
        mutex = None
        intent = None

        def check_wait():
            if cancelled():
                raise AdmissionStopped('cancelled')
            if self.clock() >= deadline:
                raise AdmissionStopped('timeout')

        def acquire(lock_fd, mode):
            while True:
                check_wait()
                try:
                    fcntl.flock(lock_fd, mode | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    time.sleep(min(.05, max(0, deadline - self.clock())))

        try:
            mutex = self._scope_fd('-registry')
            if solo:
                acquire(mutex, fcntl.LOCK_EX)
                try:
                    for index in range(24):
                        check_wait()
                        slot = self._scope_fd(f'-intent-{index}')
                        try:
                            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            os.close(slot)
                        except BaseException:
                            os.close(slot)
                            raise
                        else:
                            intent = slot
                            break
                    if intent is None:
                        raise AdmissionStopped('cancelled')
                finally:
                    fcntl.flock(mutex, fcntl.LOCK_UN)
                acquire(fd, fcntl.LOCK_EX)
            else:
                while True:
                    acquire(mutex, fcntl.LOCK_EX)
                    try:
                        check_wait()
                        pending = False
                        for index in range(24):
                            check_wait()
                            slot = self._scope_fd(f'-intent-{index}')
                            try:
                                try:
                                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                except BlockingIOError:
                                    pending = True
                                    break
                                else:
                                    fcntl.flock(slot, fcntl.LOCK_UN)
                            finally:
                                os.close(slot)
                        if not pending:
                            try:
                                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                            except BlockingIOError:
                                pass
                            else:
                                break
                    finally:
                        fcntl.flock(mutex, fcntl.LOCK_UN)
                    time.sleep(min(.05, max(0, deadline - self.clock())))
            try:
                if os.pread(fd, 2, 0) != b'':
                    with self.condition:
                        self.lifetime_unresolved = True
                        self.condition.notify_all()
                    raise AdmissionStopped('cancelled')
                previous_fd = getattr(self.local, 'scope_fd', None)
                self.local.scope_fd = fd
                try:
                    yield
                finally:
                    self.local.scope_fd = previous_fd
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            if intent is not None:
                fcntl.flock(intent, fcntl.LOCK_UN)
                os.close(intent)
            if mutex is not None:
                os.close(mutex)
            os.close(fd)
