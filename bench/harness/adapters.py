"""Adapter interfaces and registry of the unified benchmark harness.

A run is a *group*: one model, one graph-compilation path, N simulator targets.
A :class:`PathAdapter` builds the program artifact once; each
:class:`TargetAdapter` turns that artifact into one *leg* (an ordinary run
directory with a ``summary.json``). This module knows no tool.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ClassVar, Mapping

LEVELS = ("supported", "experimental", "unsupported")


@dataclass(frozen=True)
class RunSpec:
    model: str
    path: str
    targets: tuple[str, ...]
    scale: float | None = None
    seed: int | None = None
    tokens: int | None = None
    dim: int | None = None
    hidden: int | None = None
    blocks: int | None = None
    tag: str = "default"
    atol: float = 0.01
    rtol: float = 0.03
    limit: int = 20_000_000
    rtl_timeout_cycles: int = 20_000_000
    strict: bool | None = None                 # fx only; None = run_graph default
    env: Mapping[str, str] = field(default_factory=dict)   # fx only
    fx_args: tuple[str, ...] = ()
    overrides: Path | None = None
    mlir_file: Path | None = None
    mlir_inputs: Path | None = None
    mlir_expected: Path | None = None
    mlir_kernels: str = "accel"
    wall_timeout_s: float | None = 7200.0      # wall-clock budget of the whole group; None/0 = no limit

    def size_args(self) -> dict:
        return {k: getattr(self, k) for k in ("tokens", "dim", "hidden", "blocks")
                if getattr(self, k) is not None}


@dataclass(frozen=True)
class Support:
    level: str            # "supported" | "experimental" | "unsupported"
    available: bool       # usable on this machine now
    reason: str | None    # required when level == "unsupported" or not available
    caveats: tuple[str, ...] = ()

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"support level {self.level!r} not in {LEVELS}")
        if (self.level == "unsupported" or not self.available) and not self.reason:
            raise ValueError("an unsupported or unavailable combination needs a reason")

    @property
    def usable(self) -> bool:
        return self.level != "unsupported" and self.available


@dataclass
class ProgramArtifact:
    path: str
    kind: str                                   # "fx-node-images" | "elf"
    builder: str
    root: Path
    files: dict[str, Path] = field(default_factory=dict)
    programs: list[dict] = field(default_factory=list)   # [{"name", "file", "sha256"}]
    sha256: str | None = None
    opt_level: str | None = None
    tools: dict = field(default_factory=dict)
    model_meta: dict = field(default_factory=dict)
    reference: Path | None = None               # atalla-tensors/1 expected values, or None
    native: dict[str, Path] = field(default_factory=dict)   # target -> results the path driver already produced
    notes: list[str] = field(default_factory=list)


@dataclass
class BuildContext:
    cfg: object
    group_dir: Path
    artifacts_dir: Path
    leg_dir: Callable[[str], Path]
    log: Callable[[str], None]
    env: dict[str, str]
    group_id: str = ""
    progress: Callable[[dict], None] | None = None     # orchestrator's event sink, or None
    active: dict = field(default_factory=dict)         # what is running now ("container": name), for cancel
    notes: list = field(default_factory=list)          # the group's notes; an adapter may append to them
    echo: Callable[[str], None] = lambda _msg: None    # one line to the person running the command
    deadline: object = None                            # util.Deadline of the group, or None

    def time_left(self) -> float | None:
        """Wall-clock seconds a command started now may take (None = no limit)."""
        return self.deadline.left() if self.deadline is not None else None

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def say(self, text: str) -> None:
        """A progress line: to the group log and to whoever is watching the command."""
        self.log(text)
        self.echo(text)


@dataclass
class LegResult:
    target: str
    status: str                                 # "ran" | "failed"
    reason: str | None
    summary: dict
    tensors: Path | None = None
    returncode: int | None = None
    elapsed_s: float | None = None
    notes: list = field(default_factory=list)   # shown under the leg's line and added to the group's notes


class BuildError(Exception):
    """The path adapter could not produce a program artifact."""


class PathAdapter(ABC):
    name: ClassVar[str]
    artifact_kind: ClassVar[str]

    @abstractmethod
    def supports(self, spec: RunSpec, cfg) -> Support: ...

    @abstractmethod
    def build(self, spec: RunSpec, ctx: BuildContext, targets: tuple[str, ...]) -> ProgramArtifact: ...

    def plan(self, spec: RunSpec, cfg, targets: tuple[str, ...]) -> list[str]:
        """Commands a build would run (for --dry-run); informational."""
        return []


class TargetAdapter(ABC):
    name: ClassVar[str]

    @abstractmethod
    def supports(self, path: PathAdapter, spec: RunSpec, cfg) -> Support: ...

    @abstractmethod
    def run(self, artifact: ProgramArtifact, spec: RunSpec, ctx: BuildContext, leg_dir: Path) -> LegResult: ...

    def plan(self, path: PathAdapter, spec: RunSpec, cfg) -> list[str]:
        return []


class Registry:
    def __init__(self):
        self.paths: dict[str, PathAdapter] = {}
        self.targets: dict[str, TargetAdapter] = {}

    def register_path(self, a: PathAdapter) -> None:
        if a.name in self.paths:
            raise ValueError(f"path adapter {a.name!r} is already registered")
        self.paths[a.name] = a

    def register_target(self, a: TargetAdapter) -> None:
        if a.name in self.targets:
            raise ValueError(f"target adapter {a.name!r} is already registered")
        self.targets[a.name] = a

    def get_path(self, name: str) -> PathAdapter:
        try:
            return self.paths[name]
        except KeyError:
            raise KeyError(f"unknown path {name!r}; registered: {sorted(self.paths)}") from None

    def get_target(self, name: str) -> TargetAdapter:
        try:
            return self.targets[name]
        except KeyError:
            raise KeyError(f"unknown target {name!r}; registered: {sorted(self.targets)}") from None

    def combined_support(self, path: str, target: str, spec: RunSpec, cfg) -> Support:
        """The weaker of path support and target support; reasons are concatenated."""
        pa, ta = self.get_path(path), self.get_target(target)
        ps, ts = pa.supports(spec, cfg), ta.supports(pa, spec, cfg)
        level = max(ps.level, ts.level, key=LEVELS.index)
        reasons = []
        for s in (ps, ts):
            if s.reason and s.reason not in reasons:
                reasons.append(s.reason)
        caveats = tuple(dict.fromkeys(ps.caveats + ts.caveats))
        return Support(level, ps.available and ts.available, "; ".join(reasons) or None, caveats)


REGISTRY = Registry()
register_path = REGISTRY.register_path
register_target = REGISTRY.register_target
get_path = REGISTRY.get_path
get_target = REGISTRY.get_target
combined_support = REGISTRY.combined_support
