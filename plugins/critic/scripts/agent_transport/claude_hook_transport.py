"""One task-owned hook connection to a live in-memory Claude consumer.

This is a bounded invocation transport, not a daemon or resumable session store.
The caller owns its consumer, admission and lifecycle and closes it explicitly.
"""
import json
import os
from pathlib import Path
import socket
import stat
import sys
import threading
import time

from .claude_agent_stream import _decode

LIMIT = 4 * 1024 * 1024


def endpoint(path):
    path = Path(path)
    parent = path.parent.lstat()
    if not path.is_absolute() or not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError('private-hook-endpoint-required')
    return path


def receive(connection, timeout=3):
    raw = bytearray()
    deadline = time.monotonic() + timeout
    while b'\n' not in raw:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError('hook-frame-deadline')
        connection.settimeout(remaining)
        chunk = connection.recv(min(65536, LIMIT + 1 - len(raw)))
        if not chunk or len(raw) + len(chunk) > LIMIT:
            raise ValueError('incomplete-hook-frame')
        raw.extend(chunk)
    line, tail = bytes(raw).split(b'\n', 1)
    if tail:
        raise ValueError('multiple-hook-frames')
    return _decode(line)


class HookTransport:
    def __init__(self, path, consumer, *, frame_timeout=3, close_timeout=4):
        if type(frame_timeout) not in (int, float) or not 0 < frame_timeout <= 3:
            raise ValueError('bounded-hook-frame-timeout-required')
        if type(close_timeout) not in (int, float) or not 0 < close_timeout <= 4:
            raise ValueError('bounded-hook-close-timeout-required')
        self.path, self.consumer = endpoint(path), consumer
        self.frame_timeout = frame_timeout
        self.close_timeout = close_timeout
        self.stop = threading.Event()
        self.closing = threading.Event()
        self.closed = False
        self.active = None
        self.dispatch_lock = threading.Lock()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # Existing endpoints are never adopted or removed.
        self.server.bind(str(self.path))
        info = self.path.lstat()
        self.identity = info.st_dev, info.st_ino
        os.chmod(self.path, 0o600)
        self.server.listen(2)
        self.server.settimeout(.1)
        self.thread = threading.Thread(target=self._serve, name='owned-claude-hook')
        self.thread.start()

    def _serve(self):
        while not self.stop.is_set() and not self.closing.is_set():
            try:
                connection, _ = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with connection:
                self.active = connection
                try:
                    event = receive(connection, self.frame_timeout)
                    with self.dispatch_lock:
                        if self.stop.is_set() or self.closing.is_set():
                            continue
                        decision = self.consumer.event(event)
                    connection.sendall(json.dumps({'decision':decision}).encode() + b'\n')
                except Exception:
                    # Invalid transport cannot authorize a tool. Do not export
                    # the original packet or native diagnostic.
                    try:
                        connection.sendall(b'{"decision":"deny"}\n')
                    except OSError:
                        pass
                finally:
                    self.active = None

    def close(self):
        if self.closed:
            return
        # Stop accepting work even if a trusted callback cannot yet drain.
        # In-flight callbacks retain their original identity; a timeout is not
        # permission to resume the listener or publish their eventual result.
        self.closing.set()
        connection = self.active
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        # Dispatch start and the stop transition share one linearization lock.
        # A blocked trusted callback is UNKNOWN, never a successful close.
        if not self.dispatch_lock.acquire(timeout=self.close_timeout):
            raise ValueError('hook-dispatch-cleanup-unknown')
        try:
            self.stop.set()
        finally:
            self.dispatch_lock.release()
        self.thread.join(timeout=4)
        self.server.close()
        if self.thread.is_alive():
            raise ValueError('hook-transport-cleanup-unknown')
        info = self.path.lstat()
        if self.identity != (info.st_dev, info.st_ino) or not stat.S_ISSOCK(info.st_mode):
            raise ValueError('hook-endpoint-identity-drift')
        self.path.unlink()
        self.closed = True


def hook_main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    decision = 'deny'
    kind = 'PreToolUse'
    try:
        if len(args) != 1:
            raise ValueError('one-hook-endpoint-required')
        path = endpoint(args[0])
        info = path.lstat()
        if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('private-hook-socket-required')
        raw = sys.stdin.buffer.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError('hook-input-limit')
        event = _decode(raw)
        kind = event.get('hook_event_name', kind)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(3)
            connection.connect(str(path))
            connection.sendall(json.dumps(event).encode() + b'\n')
            decision = receive(connection).get('decision')
    except Exception:
        pass
    print(json.dumps({'hookSpecificOutput':{'hookEventName':'PreToolUse',
        'permissionDecision':'allow' if decision == 'allow' else 'deny'}})
        if kind == 'PreToolUse' else '{}')


if __name__ == '__main__':
    hook_main()
