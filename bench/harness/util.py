"""Small shared helpers: git facts without paths, hashing, logged subprocesses."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import shlex
import subprocess
from pathlib import Path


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


def run_logged(cmd, log_path, *, cwd=None, env=None, timeout=None, on_start=None) -> int:
    """Run ``cmd`` appending its command line and output to ``log_path``; returns rc.
    ``on_start(proc)`` lets the caller remember the process (e.g. to stop it)."""
    with open(log_path, "ab") as lf:
        lf.write(("$ " + quote(cmd) + "\n").encode())
        lf.flush()
        try:
            proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=env,
                                    stdout=lf, stderr=subprocess.STDOUT)
        except OSError as e:
            lf.write(f"could not start: {e}\n".encode())
            return 127
        if on_start:
            on_start(proc)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            lf.write(f"killed after {timeout} s\n".encode())
            return 124


def tail(path, n: int = 6, width: int = 300) -> str:
    try:
        lines = [l for l in Path(path).read_text(errors="replace").splitlines() if l.strip()]
    except OSError:
        return ""
    return " | ".join(l.strip()[:width] for l in lines[-n:])
