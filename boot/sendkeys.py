#!/usr/bin/env python3
"""Types keys into a QEMU guest once its serial log shows a line (roadmap M14.1b2b).

  boot/sendkeys.py <monitor-socket> <serial-log> <timeout-seconds> <after-line> <key>...

Waits for QEMU's human monitor on the unix socket, then for <after-line> in the serial log, then
sends one `sendkey <key>` per key (QEMU key names: a, shift-1, ret, ...). Each command's monitor
reply must be empty (QEMU prints e.g. "invalid parameter: <key>" for a key it rejects). Exits 1 on a
timeout or a rejected key.
"""

import socket
import sys
import time

PROMPT = b"(qemu) "


def until_prompt(monitor: socket.socket, deadline: float) -> bytes | None:
    """Reads monitor output up to and including the next prompt; None if the deadline passes."""
    data = b""
    while not data.endswith(PROMPT):
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        monitor.settimeout(left)
        try:
            chunk = monitor.recv(4096)
        except TimeoutError:
            return None
        if not chunk:
            return None
        data += chunk
    return data


def reply_of(output: bytes) -> str:
    """The monitor's answer to one command: what it printed after echoing the command line."""
    body = output[: -len(PROMPT)]
    _, _, answer = body.partition(b"\r\n")
    return answer.decode(errors="replace").strip()


def main() -> int:
    path, log, limit, after, keys = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5:]
    deadline = time.monotonic() + limit
    monitor = None
    while monitor is None:
        try:
            monitor = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            monitor.connect(path)
        except OSError:
            monitor = None
            if time.monotonic() > deadline:
                print(f"sendkeys: no monitor at {path}", file=sys.stderr)
                return 1
            time.sleep(0.1)
    if until_prompt(monitor, deadline) is None:
        print("sendkeys: the monitor never showed its prompt", file=sys.stderr)
        return 1
    while True:
        try:
            with open(log, encoding="utf-8", errors="replace") as f:
                if after in f.read():
                    break
        except OSError:
            pass
        if time.monotonic() > deadline:
            print(f"sendkeys: '{after}' never appeared", file=sys.stderr)
            return 1
        time.sleep(0.1)
    for key in keys:
        left = deadline - time.monotonic()
        if left <= 0:
            print("sendkeys: out of time while typing", file=sys.stderr)
            return 1
        monitor.settimeout(left)
        monitor.sendall(f"sendkey {key}\n".encode())
        output = until_prompt(monitor, deadline)
        if output is None:
            print("sendkeys: out of time while typing", file=sys.stderr)
            return 1
        answer = reply_of(output)
        if answer:
            print(f"sendkeys: QEMU rejected key '{key}': {answer}", file=sys.stderr)
            return 1
        # One key at a time: each makes and breaks before the next.
        time.sleep(max(0.0, min(0.1, deadline - time.monotonic())))
    monitor.close()
    if time.monotonic() > deadline:
        print("sendkeys: out of time while typing", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
