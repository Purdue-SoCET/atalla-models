"""Group manager: the workbench on top of the unified harness (bench/atalla_bench.py).

A *group* is one model on one graph-compilation path (fx, elf, mlir) onto one or more
simulators (fsim, cycle, rtl), with opt-in cross-checks. The workbench does not
re-implement any of it: a launch is the command

    bench/atalla_bench.py run --model M --path P --targets T[,T] [--cross-check=PAIRS]
        --tag TAG --out-root <baselines> --group-id <id> --progress-jsonl <group>/progress.jsonl

started as an argv list (never through a shell) in its own process group, and
everything shown afterwards is read from what that command wrote (``group.json``,
the legs' ``summary.json``). The support matrix, doctor, compare and verify surfaces
call the same functions the command line prints from, so a combination the tool
refuses is shown here with the tool's own reason, never hidden and never replaced.

Ids from requests are checked with ``runs.valid_run_id`` and resolved only under the
baselines directory; no request value is used as a path.

No fastapi import here: bench/ui/server.py is the HTTP layer.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import harness  # noqa: E402,F401  (registers the adapters)
from bench.harness import (adapters, compare, config as hconfig, doctor, matrix, models,  # noqa: E402
                           orchestrator, util, verify)
from bench.ui.runs import BASELINES, DEFAULT_PYTHON, TAG_RE, RunError, leg_facts, valid_run_id  # noqa: E402

CLI = REPO_ROOT / "bench" / "atalla_bench.py"
PATHS, TARGETS, PAIRS = matrix.PATHS, matrix.TARGETS, orchestrator.PAIRS
CONFIG_TTL_S = 60.0
SIZE_KEYS = ("tokens", "dim", "hidden", "blocks")
TERMINAL = ("done", "error")
EXIT_CODES = {
    "0": "nothing requested was refused and nothing failed",
    "1": "an output check or a requested cross-check has verdict fail",
    "2": "usage error: nothing ran",
    "3": "a requested target is unsupported or unavailable on this machine",
    "4": "a requested cross-check compared nothing (not_comparable)",
    "5": "the build or a leg failed to execute",
}

_cfg_lock = threading.Lock()
_cfg_cache: dict = {"cfg": None, "at": 0.0}


def harness_config(fresh: bool = False):
    """The harness Config (checkout locations + cached probes), re-read every minute."""
    with _cfg_lock:
        if fresh or _cfg_cache["cfg"] is None or time.time() - _cfg_cache["at"] > CONFIG_TTL_S:
            _cfg_cache["cfg"], _cfg_cache["at"] = hconfig.load(), time.time()
        return _cfg_cache["cfg"]


def _no_home(obj):
    """The same structure with the user's home directory written as ``~`` (the workbench
    can be opened from another machine on the LAN; it has no need for the account name)."""
    home = str(Path.home())
    if isinstance(obj, str):
        return obj.replace(home, "~")
    if isinstance(obj, dict):
        return {k: _no_home(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_no_home(v) for v in obj]
    return obj


def support_matrix(model: Optional[str] = None, path: Optional[str] = None, cfg=None) -> dict:
    """``atalla_bench.py matrix --json`` plus the static table and the choices a form needs."""
    if model is not None and model not in models.ALL_MODELS:
        raise RunError(400, f"unknown model {model!r}; choose from {', '.join(models.ALL_MODELS)}")
    if path is not None and path not in PATHS:
        raise RunError(400, f"unknown path {path!r}; choose from {', '.join(PATHS)}")
    cfg = cfg or harness_config()
    data = matrix.as_json(cfg, model, path)
    data["static"] = [{"path": p, "target": t, "level": row["level"], "reports": row["reports"],
                       "limits": list(row["limits"])} for (p, t), row in matrix.STATIC.items()]
    data.update(models=list(models.ALL_MODELS), paths=list(PATHS), targets=list(TARGETS), pairs=list(PAIRS),
                size_params={k: list(v) for k, v in models.SIZE_PARAMS.items()},
                exit_codes=EXIT_CODES)
    return _no_home(data)


def doctor_report(cfg=None, fresh: bool = False) -> dict:
    return _no_home(doctor.report(cfg or harness_config(fresh)))


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _read_events(path: Path) -> list[dict]:
    out = []
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


class LiveGroup:
    def __init__(self, gid: str, proc: subprocess.Popen, cmd: list[str], request: dict, console: Path):
        self.gid, self.proc, self.cmd, self.request, self.console = gid, proc, cmd, request, console
        self.started = _dt.datetime.now(_dt.timezone.utc).isoformat()
        self.cancelled = False

    @property
    def returncode(self) -> Optional[int]:
        return self.proc.poll()


class GroupManager:
    def __init__(self, python: str = DEFAULT_PYTHON, baselines: Path = BASELINES, cli: Path = CLI,
                 busy_hook=None):
        self.python, self.baselines, self.cli = python, Path(baselines), Path(cli)
        self.busy_hook = busy_hook               # () -> id of a single run in flight, or None
        self._lock = threading.Lock()
        self.live: dict[str, LiveGroup] = {}
        self.current: Optional[LiveGroup] = None
        self._state_dir: Optional[Path] = None

    # ------------------------------------------------------------------ helpers
    def state_dir(self) -> Path:
        """Console output and request files of launches made by this server (not run data)."""
        if self._state_dir is None:
            self._state_dir = Path(tempfile.mkdtemp(prefix="atalla-workbench-"))
        return self._state_dir

    def running_id(self) -> Optional[str]:
        cur = self.current
        return cur.gid if cur is not None and cur.returncode is None else None

    def group_dir(self, gid: str, must_exist: bool = True) -> Path:
        if not valid_run_id(gid):
            raise RunError(400, f"invalid group id {gid!r}")
        d = self.baselines / gid
        if must_exist and not (d / "group.json").is_file() and gid not in self.live:
            raise RunError(404, f"group {gid} not found")
        return d

    def leg_dir(self, run_id: str) -> Path:
        if not valid_run_id(run_id):
            raise RunError(400, f"invalid run id {run_id!r}")
        d = self.baselines / run_id
        if not (d / "summary.json").is_file() and not (d / "group.json").is_file():
            raise RunError(404, f"run or group {run_id} not found")
        return d

    def status_of(self, gid: str) -> str:
        """running | done | partial | refused | failed | error (the command itself did not get to a group)."""
        lg = self.live.get(gid)
        if lg is not None and lg.returncode is None:
            return "running"
        group = _read_json(self.baselines / gid / "group.json")
        if group is None:
            return "error" if lg is not None else "missing"
        if group.get("status") == "running":           # the process is gone but never wrote a final status
            return "failed" if lg is None or lg.returncode is not None else "running"
        return group.get("status") or "error"

    # ------------------------------------------------------------------ launch
    def validate(self, req: dict) -> tuple[adapters.RunSpec, list[str], str]:
        """Check a launch request against the harness's own rules. Returns (spec, pairs, tag)."""
        model, path = str(req.get("model") or ""), str(req.get("path") or "")
        if path not in PATHS:
            raise RunError(400, f"unknown path {path!r}; choose from {', '.join(PATHS)}")
        raw = req.get("targets") or ["fsim"]
        if isinstance(raw, str):
            raw = [t for t in raw.split(",") if t.strip()]
        try:
            targets = orchestrator.parse_targets(",".join(str(t).strip() for t in raw))
        except orchestrator.UsageError as e:
            raise RunError(400, str(e))
        tag = TAG_RE.sub("-", str(req.get("tag") or "ui").strip()).strip("-.") or "ui"
        while "__" in tag or ".." in tag:               # "__" separates id parts; ".." is never a name
            tag = tag.replace("__", "_").replace("..", ".")
        cc = req.get("cross_check")
        if isinstance(cc, (list, tuple)):
            cc = ",".join(str(p) for p in cc) if cc else None
        elif cc is True:
            cc = ""
        elif cc in (False, None, ""):
            cc = None
        else:
            cc = str(cc)

        def number(key, kind):
            v = req.get(key)
            if v is None or v == "":
                return None
            try:
                return kind(v)
            except (TypeError, ValueError):
                raise RunError(400, f"{key} must be a number, got {v!r}")

        sizes = {k: number(k, int) for k in SIZE_KEYS}
        strict = req.get("strict")
        if strict not in (True, False, None):
            raise RunError(400, "strict must be true, false or null")
        spec = adapters.RunSpec(model=model, path=path, targets=targets, tag=tag, seed=number("seed", int),
                                scale=number("scale", float), strict=strict, **sizes)
        try:
            orchestrator.check_names(spec)
            pairs = orchestrator.parse_pairs(cc, targets)
        except orchestrator.UsageError as e:
            raise RunError(400, str(e))
        if model not in models.ALL_MODELS:               # no free MLIR text from the browser
            raise RunError(400, f"unknown model {model!r}; choose from {', '.join(models.ALL_MODELS)}")
        return spec, pairs, tag

    def command(self, spec: adapters.RunSpec, pairs: list[str], gid: str, req: dict,
                overrides_file: Optional[Path]) -> list[str]:
        cmd = [self.python, str(self.cli), "run", "--model", spec.model, "--path", spec.path,
               "--targets", ",".join(spec.targets), "--tag", spec.tag, "--out-root", str(self.baselines),
               "--group-id", gid, "--progress-jsonl", str(self.baselines / gid / "progress.jsonl")]
        if pairs:
            cmd.append("--cross-check=" + ",".join(pairs))
        if spec.seed is not None:
            cmd += ["--seed", str(spec.seed)]
        if spec.scale is not None:
            cmd += ["--scale", str(spec.scale)]
        for k, v in spec.size_args().items():
            cmd += [f"--{k}", str(v)]
        if spec.strict is True:
            cmd.append("--strict")
        elif spec.strict is False:
            cmd.append("--relaxed")
        if req.get("allow_unsupported"):
            cmd.append("--allow-unsupported")
        wall = req.get("wall_timeout")
        if wall not in (None, ""):
            try:
                cmd += ["--wall-timeout", str(float(wall))]
            except (TypeError, ValueError):
                raise RunError(400, f"wall_timeout must be a number of seconds, got {wall!r}")
        if overrides_file is not None:
            cmd += ["--overrides", str(overrides_file)]
        return cmd

    def start(self, req: dict) -> dict:
        with self._lock:
            if self.running_id():
                raise RunError(409, f"group {self.running_id()} is still running")
            other = self.busy_hook() if self.busy_hook else None
            if other:
                raise RunError(409, f"run {other} is still running")
            spec, pairs, tag = self.validate(req)
            try:
                gid = orchestrator.new_group_id(spec, self.baselines)
            except orchestrator.UsageError as e:
                raise RunError(400, str(e))
            overrides = req.get("overrides") or {}
            overrides_file = None
            if overrides.get("global") or overrides.get("nodes"):
                if spec.path != "fx":
                    raise RunError(400, "plan overrides belong to the fx path (run_graph.py --overrides)")
                overrides_file = self.state_dir() / f"{gid}.overrides.json"
                overrides_file.write_text(json.dumps(overrides, indent=2))
            cmd = self.command(spec, pairs, gid, req, overrides_file)
            console = self.state_dir() / f"{gid}.console.log"
            request = {"group_id": gid, "model": spec.model, "path": spec.path, "targets": list(spec.targets),
                       "cross_check": pairs, "tag": tag, "seed": spec.seed, "scale": spec.scale,
                       "strict": spec.strict, **spec.size_args(),
                       "command": util.portable_command(["bench/atalla_bench.py", *cmd[2:]], (REPO_ROOT,)),
                       "launched_utc": _dt.datetime.now(_dt.timezone.utc).isoformat()}
            self.baselines.mkdir(parents=True, exist_ok=True)
            log = open(console, "ab")
            try:
                proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                        start_new_session=True)
            except OSError as e:
                raise RunError(500, f"failed to launch: {e}")
            finally:
                log.close()
            lg = LiveGroup(gid, proc, cmd, request, console)
            self.live[gid] = lg
            self.current = lg
            return {"group_id": gid, "status": "running", "command": request["command"],
                    "cross_check": pairs, "targets": list(spec.targets)}

    # ------------------------------------------------------------------ read
    def _row(self, gid: str, group: Optional[dict]) -> dict:
        lg = self.live.get(gid)
        g = group or {}
        req = lg.request if lg else {}
        legs = [{k: l.get(k) for k in ("target", "status", "reason", "run_id", "support_level", "verdict",
                                       "cycles", "rtl_cycles", "dyn_packets", "simulator_sha", "elapsed_s",
                                       "notes")} for l in g.get("legs", [])]
        return {"group_id": gid, "model": g.get("model") or req.get("model"),
                "path": g.get("path") or req.get("path"), "tag": g.get("tag") or req.get("tag"),
                "targets": [l["target"] for l in legs] or req.get("targets") or [],
                "status": self.status_of(gid), "exit_code": g.get("exit_code"),
                "started": g.get("timestamp_utc") or (lg.started if lg else None),
                "legs": legs,
                "cross_checks_requested": g.get("cross_checks_requested", req.get("cross_check") or []),
                "cross_checks": [{"pair": c.get("pair"), "verdict": c.get("verdict"), "reason": c.get("reason")}
                                 for c in g.get("cross_checks", [])],
                "live": lg is not None and lg.returncode is None}

    def list_groups(self) -> list[dict]:
        rows: dict[str, dict] = {}
        if self.baselines.is_dir():
            for d in self.baselines.iterdir():
                if not d.is_dir() or not valid_run_id(d.name):
                    continue
                group = _read_json(d / "group.json")
                if group is None or not str(group.get("schema", "")).startswith("atalla-bench-group/"):
                    continue
                rows[d.name] = self._row(d.name, group)
        for gid in self.live:
            rows.setdefault(gid, self._row(gid, None))
        out = list(rows.values())
        out.sort(key=lambda r: (r.get("started") or "", r["group_id"]), reverse=True)
        return out

    def detail(self, gid: str) -> dict:
        d = self.group_dir(gid)
        group = _read_json(d / "group.json")
        lg = self.live.get(gid)
        status = self.status_of(gid)
        legs = []
        for l in (group or {}).get("legs", []):
            row = dict(l)
            s = _read_json(self.baselines / l["run_id"] / "summary.json") if l.get("run_id") else None
            if s is not None:
                oc = s.get("output_check") or {}
                row.update(leg_facts(s))
                row.update(final_cosine=s.get("final_cosine"), dyn_packets=l.get("dyn_packets"),
                           cycles=l.get("cycles"), rtl_cycles=l.get("rtl_cycles"),
                           output_check={k: oc.get(k) for k in ("verdict", "reference", "method", "source",
                                                                "atol", "rtol", "nodes_total", "nodes_passed",
                                                                "failing_nodes", "final_cosine", "reason")},
                           target_metrics=(s.get("target_metrics") or {}).get(l["target"]),
                           tools={k: v for k, v in (s.get("tools") or {}).items() if v},
                           leg_notes=s.get("notes") or [])
            legs.append(row)
        if group is not None:
            group = {**group, "summary": orchestrator.summary_line(group) if group.get("exit_code") is not None
                     else None}
        return {"group_id": gid, "status": status, "live": lg is not None and lg.returncode is None,
                "group": _no_home(group), "legs": _no_home(legs),
                "request": lg.request if lg else None,
                "progress": _read_events(d / "progress.jsonl"),
                "console": _no_home(_tail(lg.console)) if lg else None,
                "exit_codes": EXIT_CODES}

    def log(self, gid: str, tail: Optional[int] = None) -> str:
        d = self.group_dir(gid)
        lg = self.live.get(gid)
        parts = []
        if lg is not None and lg.console.is_file():
            parts.append("# console output of the command\n" + lg.console.read_text(errors="replace"))
        if (d / "group.log").is_file():
            parts.append("# group.log\n" + (d / "group.log").read_text(errors="replace"))
        if not parts:
            raise RunError(404, f"no log for {gid}")
        text = _no_home("\n".join(parts))
        return "\n".join(text.splitlines()[-int(tail):]) if tail else text

    # ------------------------------------------------------------------ events
    def _terminal(self, gid: str) -> dict:
        """A terminal event built from what is on disk, when the command did not emit one."""
        status = self.status_of(gid)
        group = _read_json(self.baselines / gid / "group.json") or {}
        lg = self.live.get(gid)
        now = time.time()
        if status in ("done", "partial", "refused"):
            return {"event": "done", "group_id": gid, "group_status": status, "exit_code": group.get("exit_code"),
                    "summary": orchestrator.summary_line(group) if group.get("exit_code") is not None else None,
                    "ts": now, "synthesized": True}
        msg = "cancelled" if lg is not None and lg.cancelled else None
        if msg is None and group:
            msg = (group.get("build") or {}).get("reason") or "; ".join(
                f"{l['target']}: {l['reason']}" for l in group.get("legs", []) if l.get("status") == "failed") or None
        if msg is None and lg is not None:
            tail = [l for l in _tail(lg.console, 6).splitlines() if l.strip()]
            msg = (f"exit code {lg.returncode}: " if lg.returncode is not None else "") + (tail[-1] if tail else "no output")
        return {"event": "error", "group_id": gid, "group_status": status, "exit_code": group.get("exit_code"),
                "message": _no_home(str(msg or "the group did not finish"))[:500], "node": None, "ts": now,
                "synthesized": True}

    def events(self, gid: str, poll_s: float = 0.2, max_wait_s: float = 4 * 3600.0) -> Iterator[dict]:
        """Replay the group's progress.jsonl, then tail it until its terminal event or the process exits."""
        d = self.group_dir(gid)
        path = d / "progress.jsonl"
        lg = self.live.get(gid)
        pos, buf, t0 = 0, "", time.time()
        while True:
            if path.exists():
                with open(path, "r", errors="replace") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
                buf += chunk
                *lines, buf = buf.split("\n")
                for line in lines:
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("event") in TERMINAL:
                        if lg is not None:               # let the command finish writing group.json
                            try:
                                lg.proc.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                pass
                        yield {**ev, "group_status": self.status_of(gid)}
                        return
                    yield ev
            if self.status_of(gid) != "running":
                if path.exists() and path.stat().st_size > pos:
                    continue                             # drain what was written just before exit
                yield self._terminal(gid)
                return
            if time.time() - t0 > max_wait_s:
                yield {"event": "error", "message": "event stream timed out", "ts": time.time(), "synthesized": True}
                return
            time.sleep(poll_s)

    # ------------------------------------------------------------------ cancel
    def cancel(self, gid: str) -> bool:
        """SIGTERM the command this server started (its own process group); the harness's handler then
        stops what it started (engine scripts, its own docker container) and records the cancel."""
        self.group_dir(gid, must_exist=False)
        lg = self.live.get(gid)
        if lg is None:
            raise RunError(404, f"group {gid} was not started by this server")
        if lg.returncode is not None:
            return False
        lg.cancelled = True
        util.kill_group(lg.proc, signal.SIGTERM)
        for _ in range(50):
            if lg.proc.poll() is not None:
                break
            time.sleep(0.2)
        else:
            util.kill_group(lg.proc, signal.SIGKILL)
            lg.proc.wait(timeout=5)
        return True

    # ------------------------------------------------------------------ compare / verify
    def verify(self, gid: str, pairs=None, all_pairs: bool = False, atol=None, rtol=None) -> dict:
        """Re-evaluate the stored checks of a group or a leg; cross-checks only for the pairs asked for."""
        d = self.leg_dir(gid)
        pairs = [str(p) for p in (pairs or [])]
        bad = [p for p in pairs if p not in PAIRS]
        if bad:
            raise RunError(400, f"unknown cross-check pair(s) {', '.join(bad)}; choose from {', '.join(PAIRS)}")
        if pairs and not compare.is_group(d):
            raise RunError(400, "pairs name the legs of a group; give a group id")
        try:
            data = verify.verify_dir(d, all_pairs=bool(all_pairs), pairs=pairs, atol=atol, rtol=rtol)
        except orchestrator.UsageError as e:
            raise RunError(400, str(e))
        except FileNotFoundError as e:
            raise RunError(404, str(e))
        return _no_home({"id": gid, **data})

    def compare(self, ids: list[str]) -> dict:
        """Side-by-side rows and pairwise cross-checks of legs / groups named by id."""
        if not ids:
            raise RunError(400, "give at least one run or group id")
        if len(ids) > 12:
            raise RunError(400, "at most 12 ids")
        try:
            data = compare.compare_dirs([self.leg_dir(i) for i in ids])
        except FileNotFoundError as e:
            raise RunError(404, str(e))
        return _no_home(data)
