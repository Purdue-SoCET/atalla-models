"""Small shared helpers: git facts without paths, hashing, logged subprocesses."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

RC_TIMEOUT = 124            # run_logged: the command was killed at the wall-clock limit


def git(repo: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30)
    except Exception:  # noqa: BLE001
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def git_info(path) -> dict | None:
    """``{sha, short_sha, branch, dirty}`` of a checkout, or None when ``path`` is not
    the top level of its own checkout (an empty submodule directory would otherwise
    report its parent repository)."""
    if path is None:
        return None
    real = Path(path).resolve()
    if not real.is_dir():
        return None
    top = git(real, "rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != real:
        return None
    return {"sha": git(real, "rev-parse", "HEAD"),
            "short_sha": git(real, "rev-parse", "--short", "HEAD"),
            "branch": git(real, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git(real, "status", "--porcelain", "--untracked-files=no",
                              "--ignore-submodules=all"))}


def tool(info: dict | None, **extra) -> dict | None:
    """A ``tools`` entry: git facts plus name/invocation/config. No filesystem paths."""
    if info is None and not extra:
        return None
    info = info or {}
    return {"sha": info.get("sha"), "short_sha": info.get("short_sha"),
            "branch": info.get("branch"), "dirty": info.get("dirty"), **extra}


def short(info: dict | None) -> str:
    return (info or {}).get("short_sha") or "unknown"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def images_sha256(programs: list[dict]) -> str | None:
    """SHA-256 of the sorted ``name:sha256`` lines (same rule as run_benchmark.node_images)."""
    if not programs:
        return None
    lines = sorted(f"{p['name']}:{p['sha256']}" for p in programs)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def now_utc() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def quote(cmd) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)


def kill_group(proc, sig=signal.SIGKILL) -> None:
    """Signal the process group of a child this process started with its own
    session (``start_new_session=True``), so its children go too. Falls back to
    the child alone when it is not the leader of its own group."""
    try:
        if os.getpgid(proc.pid) == proc.pid:
            os.killpg(proc.pid, sig)
            return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.send_signal(sig)
    except (ProcessLookupError, OSError):
        pass


def run_logged(cmd, log_path, *, cwd=None, env=None, timeout=None, on_start=None, shown=None) -> int:
    """Run ``cmd`` appending its command line and output to ``log_path``; returns rc.

    The child gets its own session, so a timeout or a cancel can stop it together
    with whatever it started. ``timeout`` is in seconds; when it expires the
    whole group is killed and the return code is :data:`RC_TIMEOUT` (124).
    ``on_start(proc)`` lets the caller remember the process (e.g. to stop it).
    ``shown`` is the command line written to the log instead of the real one (a
    portable form, for logs that are not git-ignored)."""
    with open(log_path, "ab") as lf:
        lf.write(("$ " + (shown if shown is not None else quote(cmd)) + "\n").encode())
        lf.flush()
        try:
            proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env,
                                    stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            lf.write(f"could not start: {e}\n".encode())
            return 127
        if on_start:
            on_start(proc)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_group(proc)
            proc.wait()
            lf.write(f"killed after {timeout:g} s (wall-clock limit)\n".encode())
            return RC_TIMEOUT


def run_captured(cmd, log_path, *, labels=None, **kw) -> tuple[int, str]:
    """:func:`run_logged`, also returning what the command wrote (stdout and stderr,
    read back from the log). The command gets its own session and ``on_start`` like
    every other harness child, so a cancel or the wall-clock limit stops it.
    ``labels`` (``{directory: text}``, see :func:`relabel`) are applied to the output
    as well, in the log and in the returned text, for a tool that prints its arguments."""
    log_path = Path(log_path)
    try:
        before = log_path.stat().st_size
    except OSError:
        before = 0
    rc = run_logged(cmd, log_path, **kw)
    with open(log_path, "rb+") as f:
        f.seek(before)
        text = f.read().decode(errors="replace")
        if labels:
            clean = relabel([text], labels)[0]
            if clean != text:
                f.seek(before)
                f.truncate()
                f.write(clean.encode())
                text = clean
    return rc, text.split("\n", 1)[1] if "\n" in text else ""      # drop the "$ command" line


class Deadline:
    """A time budget shared by the commands of one group.

    Counted on the monotonic clock, the one ``Popen.wait(timeout=...)`` uses to kill a
    command, so the budget and the kill agree. Time the machine spends suspended may
    not count on that clock (it does not on macOS)."""

    def __init__(self, seconds: float | None):
        self.seconds = seconds
        self.t0 = time.monotonic()

    def left(self) -> float | None:
        """Seconds left (at least 1, so a command started late still gets a kill), or None = no limit."""
        if not self.seconds:
            return None
        return max(1.0, self.seconds - (time.monotonic() - self.t0))

    def message(self) -> str:
        return f"killed after the {self.seconds:g} s wall-clock limit of the group (--wall-timeout)"


def portable_path(value, bases=()) -> str:
    """A path as it may be written into a file that gets committed: relative to the
    first of ``bases`` (then the current directory) that contains it, else its name
    only. Never an absolute path."""
    p = Path(str(value)).expanduser()
    if not p.is_absolute():
        return str(p)
    for base in [*bases, Path.cwd()]:
        try:
            return str(p.resolve().relative_to(Path(base).resolve()))
        except ValueError:
            continue
    return p.name


def relabel(argv, labels) -> list[str]:
    """``argv`` as strings, with each directory of ``labels`` (``{directory: text}``)
    replaced by its text wherever it occurs, longest directory first. For arguments
    that hold a path inside other text (``-v /abs/dir:/mount``)."""
    subs = sorted(((str(k), v) for k, v in (labels or {}).items() if k), key=lambda kv: -len(kv[0]))
    out = []
    for a in argv:
        a = str(a)
        for path, label in subs:
            a = a.replace(path, label)
        out.append(a)
    return out


def portable_command(argv, bases=(), labels=None) -> str:
    """A command line with every absolute path argument (bare or ``--flag=/abs``) made
    portable; ``labels`` are applied first (see :func:`relabel`)."""
    out = []
    for a in relabel(argv, labels):
        head, eq, tail = a.partition("=")
        if a.startswith(("/", "~")):
            a = portable_path(a, bases)
        elif eq and head.startswith("-") and tail.startswith(("/", "~")):
            a = head + "=" + portable_path(tail, bases)
        out.append(a)
    return quote(out)


def tail(path, n: int = 6, width: int = 300) -> str:
    try:
        lines = [l for l in Path(path).read_text(errors="replace").splitlines() if l.strip()]
    except OSError:
        return ""
    return " | ".join(l.strip()[:width] for l in lines[-n:])
