"""Shared bounded POSIX child invocation, with no shell or stored sessions.

WNOWAIT reserves our child PID until group cleanup; a reaped/reusable PID is
never signalled. An inherited pipe cannot extend an exited leader's lifetime.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import errno
import math
import selectors
import signal
import subprocess
import threading
import time
from typing import Mapping, Sequence

from .process_group import group_quiescent
from .process_identity import capture_child, observe as observe_original


@dataclass(frozen=True)
class ProcessObservation:
    identity: dict | None
    native_status: str
    root_reaped: bool
    cleanup_complete: bool
    detail: str = ""
    execution_status: str | None = None
    exit_code: int | None = None

    def __post_init__(self):
        from .process_identity import validate
        if self.identity is not None:
            validate(self.identity)
        if (type(self.native_status) is not str or len(self.native_status) > 80
                or not all(c.isalnum() or c == '-' for c in self.native_status)
                or type(self.root_reaped) is not bool or type(self.cleanup_complete) is not bool
                or type(self.detail) is not str or len(self.detail) > 512
                or any(not (c.isalnum() or c in ':;-') for c in self.detail)):
            raise ValueError('invalid-process-observation')
        if ((self.execution_status is not None and (type(self.execution_status) is not str
                or len(self.execution_status) > 80
                or not all(c.isalnum() or c == '-' for c in self.execution_status)))
                or (self.exit_code is not None and type(self.exit_code) is not int)):
            raise ValueError('invalid-process-observation')


@dataclass(frozen=True)
class CommandResult:
    status: str
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    detail: str = ""
    root_reaped: bool = False
    cleanup_complete: bool = False
    process_identity: dict | None = None
    execution_status: str | None = None
    stdout_eof: bool | None = None
    stderr_eof: bool | None = None

    @property
    def observation(self):
        return ProcessObservation(self.process_identity, self.status, self.root_reaped,
                                  self.cleanup_complete, self.detail, self.execution_status, self.exit_code)

    @property
    def has_exit_result(self) -> bool:
        """Owned exit and cleanup were observed; this does not validate stdout."""
        return self.root_reaped is True and self.cleanup_complete is True and type(self.exit_code) is int and (
            (self.status == 'completed' and self.exit_code == 0)
            or (self.status == 'failed' and self.exit_code != 0))


# Owner decision 2026-12-05: a reviewer may read as much as it wants. The per-call ceiling is a memory
# guard far above any realistic stdout/stderr size, not a limit on what a child may print. A codex
# `exec --json` reviewer prints every tool-command output as a stdout event. The Critic runtime
# repeats this number as limits.PROCESS_OUTPUT_BYTES and a test keeps the two equal.
MAX_OUTPUT_LIMIT = 256 * 1024 * 1024


class Process:
    def __init__(self, *, limit: int = 2_000_000, cancel: threading.Event | None = None,
                 terminate_grace: float = 0.08):
        if type(limit) is not int or limit <= 0:
            raise ValueError("output limit must be positive")
        if type(terminate_grace) not in (int, float) or not math.isfinite(terminate_grace) \
                or not 0 <= terminate_grace <= 5:
            raise ValueError("termination grace must be between zero and five seconds")
        self.limit = limit
        self.cancel = cancel or threading.Event()
        self.terminate_grace = float(terminate_grace)

    def run(self, argv: Sequence[str], *, cwd: str, data: bytes | None, deadline: float | None = None,
            env: Mapping[str, str] | None = None, on_birth=None, output_limit=None,
            require_stdout_eof: bool = False, require_stderr_eof: bool = False,
            deadline_provider=None, on_output=None) -> CommandResult:
        """Own one child through retirement, with an optional renewable lease.

        A supplier returns a finite absolute monotonic deadline on each poll.
        With no fixed deadline, only that renewable lease limits execution.
        A supplied fixed deadline remains an upper bound. Callbacks are trusted,
        synchronous, bounded memory bookkeeping, never disk/network operations;
        they cannot be preempted. Callback failure does not authorize replay.
        """
        if type(require_stdout_eof) is not bool:
            raise ValueError('require_stdout_eof must be a boolean')
        if type(require_stderr_eof) is not bool:
            raise ValueError('require_stderr_eof must be a boolean')
        if deadline is None and deadline_provider is None:
            raise ValueError('a fixed deadline or renewable lease is required')
        if deadline_provider is not None and not callable(deadline_provider):
            raise ValueError('deadline_provider must be callable')
        if on_output is not None and not callable(on_output):
            raise ValueError('on_output must be callable')
        class SupervisionFailed(Exception):
            pass

        def current_deadline():
            if deadline_provider is None:
                return deadline
            try:
                supplied = deadline_provider()
                if type(supplied) not in (int, float) or not math.isfinite(supplied):
                    raise ValueError
                return supplied if deadline is None else min(deadline, supplied)
            except Exception:
                raise SupervisionFailed from None

        limit = self.limit if output_limit is None else output_limit
        if output_limit is not None and (type(limit) is not int or not 1 <= limit <= MAX_OUTPUT_LIMIT):
            raise ValueError('process output limit must be between 1 byte and 256 MiB')
        if self.cancel.is_set():
            return CommandResult("cancelled", None, b"", b"")
        try:
            initial_deadline = current_deadline()
        except SupervisionFailed:
            return CommandResult('supervision-failed', None, b'', b'', 'supervision-callback:FAILED')
        if self.cancel.is_set():
            return CommandResult('cancelled', None, b'', b'')
        if time.monotonic() >= initial_deadline:
            return CommandResult("timeout", None, b"", b"")
        if not all(hasattr(os, name) for name in ("waitid", "WNOWAIT", "WNOHANG", "P_PID", "killpg")):
            return CommandResult("unavailable", None, b"", b"")
        try:
            selector = selectors.DefaultSelector()
        except OSError:
            return CommandResult("unavailable", None, b"", b"")
        try:
            child = subprocess.Popen(list(argv), cwd=cwd, env=env, start_new_session=True,
                                     stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     bufsize=0, close_fds=True)
        except PermissionError as exc:
            selector.close()
            return CommandResult("denied", None, b"", b"", "spawn:" + errno.errorcode.get(exc.errno, "UNKNOWN"))
        except OSError as exc:
            selector.close()
            return CommandResult("unavailable", None, b"", b"", "spawn:" + errno.errorcode.get(exc.errno, "UNKNOWN"))
        class BirthObservationFailed(Exception):
            pass

        original_identity = None
        output = bytearray()
        errors = bytearray()
        stdout_eof = False
        stderr_eof = False
        status = "completed"
        exit_code = None
        pending = memoryview(data or b'')
        child_identity_owned = True
        drain_deadline = None
        diagnostics = []

        def note(operation: str, error: OSError) -> None:
            diagnostics.append(operation + ":" + errno.errorcode.get(error.errno, "UNKNOWN"))

        def unregister(stream) -> None:
            try:
                selector.unregister(stream)
            except KeyError:
                pass
            stream.close()

        try:
            # Capture failure cannot bypass the existing owned-child finally.
            original_identity = capture_child(child.pid)
            if on_birth is not None:
                try:
                    on_birth(original_identity)
                except Exception:
                    diagnostics.append('birth-callback:FAILED')
                    raise BirthObservationFailed from None
            for stream, event, name in ((child.stdin, selectors.EVENT_WRITE, "in"),
                                        (child.stdout, selectors.EVENT_READ, "out"),
                                        (child.stderr, selectors.EVENT_READ, "err")):
                if stream is None:
                    continue
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, event, name)
            while True:
                if self.cancel.is_set():
                    status = "cancelled"
                    break
                now = time.monotonic()
                if drain_deadline is not None and now >= drain_deadline:
                    break
                remaining = current_deadline() - now
                if remaining <= 0:
                    # A proved terminal leader is not a provider timeout merely
                    # because a descendant still holds its output pipes open.
                    if drain_deadline is None:
                        status = "timeout"
                    break
                wait = min(0.05, remaining)
                if drain_deadline is not None:
                    wait = min(wait, max(0.0, drain_deadline - now))
                for key, _ in selector.select(wait):
                    stream = key.fileobj
                    if key.data == "in":
                        if not pending:
                            unregister(stream)
                            continue
                        try:
                            count = os.write(stream.fileno(), pending[:65536])
                            pending = pending[count:]
                        except BrokenPipeError:
                            unregister(stream)
                        except BlockingIOError:
                            pass
                    else:
                        try:
                            chunk = os.read(stream.fileno(), 65536)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            if key.data == 'out':
                                stdout_eof = True
                            elif key.data == 'err':
                                stderr_eof = True
                            unregister(stream)
                            continue
                        buffer = output if key.data == "out" else errors
                        available = limit - len(output) - len(errors)
                        buffer.extend(chunk[:max(0, available)])
                        if len(chunk) > available:
                            status = "output-limit"
                            break
                        if on_output is not None:
                            try:
                                on_output('stdout' if key.data == 'out' else 'stderr', chunk)
                            except Exception:
                                raise SupervisionFailed from None
                if status != "completed":
                    break
                info = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if info is not None and info.si_pid:
                    if drain_deadline is None:
                        drain_deadline = time.monotonic() + 0.15
                        if child.stdin is not None and not child.stdin.closed:
                            unregister(child.stdin)
                    if not selector.get_map():
                        break
                if not selector.get_map():
                    time.sleep(min(0.01, max(0.0, remaining)))
            if status == 'completed' and ((require_stdout_eof and not stdout_eof)
                                        or (require_stderr_eof and not stderr_eof)):
                status = 'incomplete-output'
        except BirthObservationFailed:
            # The child may already have executed. Preserve uncertainty even if
            # owned cleanup succeeds; the prior durable intent remains issued.
            status = "cleanup-unknown"
        except SupervisionFailed:
            diagnostics.append('supervision-callback:FAILED')
            status = 'supervision-failed'
        except PermissionError as exc:
            note("observe", exc)
            status = "denied"
        except ChildProcessError as exc:
            note("observe", exc)
            child_identity_owned = False
            status = "cleanup-unknown"
        except OSError as exc:
            note("observe", exc)
            status = "cleanup-unknown"
        finally:
            execution_status = status  # Preserve the stop before cleanup can fail.
            # Do not poll()/wait() before signalling the owned group. Our
            # unreaped leader pins the identifier, including on normal exit.
            cleanup_ok = True
            group_retired = False
            # EOF is not a process-lifetime proof. On Darwin and Linux, however,
            # a complete group metadata snapshot can prove all members zombies.
            # XNU returns EPERM for such an existing but unsignalable group.
            # Avoid unnecessary signals only with that positive proof; unknown
            # observations keep the original group-cleanup requirement.
            for sig, pause in (((signal.SIGTERM, self.terminate_grace), (signal.SIGKILL, 0.0))
                               if child_identity_owned else ()):
                before_signal = group_quiescent(child.pid)
                if before_signal is True:
                    group_retired = True
                    break
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    group_retired = True
                    break
                except PermissionError as exc:
                    # The group can become zombie-only between inspection and
                    # killpg. A fresh read may prove that race; never infer it
                    # from errno, EOF, a missing marker or leader exit alone.
                    after_refusal = group_quiescent(child.pid)
                    if after_refusal is not True:
                        note("signal-owned-group", exc)
                        diagnostics.extend(("signal-name:" + signal.Signals(sig).name,
                            "group-before-signal:" + ("LIVE" if before_signal is False else "UNKNOWN"),
                            "group-after-refusal:" + ("LIVE" if after_refusal is False else "UNKNOWN")))
                        cleanup_ok = False
                    else:
                        group_retired = True
                    # No signal retry or stronger signal after a denial.
                    break
                except OSError as exc:
                    note("signal-owned-group", exc)
                    cleanup_ok = False
                if pause:
                    time.sleep(pause)
            # A successful SIGKILL is a request, not terminal observation.
            # Keep the root unreaped so group identity cannot be reused while
            # checking remaining members. Unknown metadata supplies no proof.
            if child_identity_owned and cleanup_ok and not group_retired:
                retire_deadline = time.monotonic() + .2
                while True:
                    observation = group_quiescent(child.pid)
                    if observation is True:
                        group_retired = True
                        break
                    if observation is None or time.monotonic() >= retire_deadline:
                        break
                    time.sleep(.01)
            try:
                exit_code = child.wait(timeout=2)
            except OSError as exc:
                note("reap-owned-child", exc)
                cleanup_ok = False
            except subprocess.TimeoutExpired:
                diagnostics.append("reap-owned-child:TIMEOUT")
                cleanup_ok = False
            # An unavailable pre-reap snapshot is not permanent uncertainty.
            # One read-only birth-bound observation may positively prove group
            # absence after reap. Never signal a reusable ID or override denial.
            if (cleanup_ok and child_identity_owned and not group_retired
                    and original_identity is not None and type(exit_code) is int):
                observed = observe_original(original_identity)
                if observed.get('status') == 'retired' and observed.get('cleanup_complete') is True:
                    group_retired = True
            selector.close()
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream and not stream.closed:
                    stream.close()
            if not group_retired and not diagnostics:
                diagnostics.append("retire-owned-group:UNOBSERVED")
            if not cleanup_ok:
                status = "cleanup-unknown"
        if status == "completed" and exit_code != 0:
            status = "failed"
        # An exited child can close its pipe without reading the full request
        # and still emit a plausible successful response. Never certify that
        # response when bytes were not even delivered to its stdin pipe.
        if status == "completed" and pending:
            status = "input-incomplete"
            diagnostics.append("stdin:incomplete")
        return CommandResult(status, exit_code, bytes(output), bytes(errors), ";".join(diagnostics),
                             root_reaped=type(exit_code) is int,
                             cleanup_complete=cleanup_ok and child_identity_owned and group_retired,
                             process_identity=original_identity, execution_status=execution_status,
                             stdout_eof=stdout_eof, stderr_eof=stderr_eof)
