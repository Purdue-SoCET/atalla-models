# Atalla Benchmark Workbench: API contract (v1, 2026-11-04)

Three parts are built in parallel against this document. Do not change field names without updating it.

## A. run_graph.py progress stream

`run_graph.py --progress-jsonl PATH` (also env `ATALLA_PROGRESS_JSONL`). Append one JSON object per line, flushed immediately:

```
{"event":"start","model":"gpt2_block","mode":"validate","total_nodes":47,"compute_nodes":29,"ts":1762266000.1}
{"event":"node_start","index":3,"name":"matmul","op":"matmul","backend":"emulator","shape":[32,32],"ts":...}
{"event":"node_done","index":3,"name":"matmul","op":"matmul","backend":"emulator","shape":[32,32],
   "cos":0.99999,"rel_l2":0.0012,"rel_max":0.004,"sched_packets":319,"packets":2148,"instructions":2453,
   "bytes_loaded":6208,"bytes_written":2048,"flops":74326,"elapsed_s":0.41,"ts":...}
{"event":"done","final_cosine":0.999995,"rel_l2":0.0029,"rel_max":0.0045,"strict_pass":true,"elapsed_s":11.8,
 "packetizer":"compiler","packet_rtl_legal":true,"packet_violating_rows":0,"ts":...}
{"event":"error","message":"...","node":"add_7","ts":...}
```
`backend` ∈ `emulator | numpy | passthrough | skip`. `index` counts all FX nodes in execution order (0-based); passthrough nodes also emit node_start/node_done (with null metrics) so progress is monotonic. Numbers may be null when unavailable.

## B. Plan overrides

`run_graph.py --overrides PATH` (also env `ATALLA_PLAN_OVERRIDES`). JSON:
```
{"global": {"gelu_kernel": "pytorch|horner|tanh", "sdpa": "numpy|flash", "add_numpy_threshold": 1024},
 "nodes": {"<fx node name>": {"backend": "emulator|numpy|skip", "kernel": "<variant or null>"}}}
```
Semantics (applied in `tile_planner`/`run_validate`): `numpy` forces the reference path for that node; `emulator` forces the Atalla kernel (error event if no emitter exists); `skip` replaces the node with identity on its first tensor input (error if shapes differ). `kernel` picks a variant where one exists (gelu: horner|tanh; sdpa: flash|numpy). `global` maps to the existing env knobs `ATALLA_GELU_KERNEL`, `ATALLA_SDPA_FLASH`, `ATALLA_FFN_ADD_NUMPY` and must be honored even when those env vars are unset. The same override file is honored by `--mode schedule`.

## C. Graph inspection (Python, no emulator run)

`bench/ui/inspect.py::inspect_graph(model: str, scale: float, seed: int, overrides: dict | None) -> dict`
```
{"model":"gpt2_block","model_class":"GPT2Block","input_shape":[32,32],
 "nodes":[{"id":"matmul","name":"matmul","op":"matmul","target":"aten.mm.default","phase":"forward",
           "shape":[32,32],"dtype":"bf16","backend":"emulator",
           "kernel":{"name":"gemm","source":"atalla-graph/kernels/gemm.py","variant":null,
                     "tile":{"kernel_type":"matmul","M":32,"N":32,"K":32,"tile":32,...tc.params...},
                     "dram_addr":"0x5000","params":{...}},
           "inputs":["layer_norm"],"reason":"planned by _plan_matmul","order":3}],
 "edges":[{"source":"layer_norm","target":"matmul"}],
 "counts":{"emulated":21,"numpy":1,"passthrough":7,"skip":0,"total":47},
 "effective_overrides":{...}}
```
`backend` must match what `run_validate` would actually do for that node under the same overrides (reuse the same decision code; do not re-implement heuristics). Include placeholder/get_attr/output nodes with backend `"graph"` so the call graph is complete.

## D. HTTP API (FastAPI, `bench/ui/server.py`, default http://127.0.0.1:8765)

| Method, path | Body / params | Returns |
|---|---|---|
| GET `/api/models` | | `[{"name":"gpt2_block","title":"GPT-2 block","description":"...","defaults":{"scale":null,"seed":42},"options":[{"key":"gelu_kernel","label":"GELU kernel","choices":["pytorch","horner","tanh"],"default":"pytorch"},{"key":"sdpa","label":"SDPA path","choices":["numpy","flash"],"default":"numpy"},{"key":"add_numpy_threshold","label":"Add → NumPy above N elems","type":"int","default":1000000}]}]` (only options relevant to the model) |
| POST `/api/graph` | `{"model","scale","seed","overrides"}` | the inspect dict (C) |
| GET `/api/kernels` | | `[{"name":"gemm","path":"atalla-graph/kernels/gemm.py","kind":"generator|static_c","ops":["matmul","linear"]}]` |
| GET `/api/kernels/{name}` | | `{"name","path","text"}` |
| POST `/api/runs` | `{"model","scale","seed","tag","strict":bool,"overrides"}` | `{"run_id"}`; starts `bench/run_benchmark.py` as a subprocess with `--extra-args "--progress-jsonl <run>/progress.jsonl --overrides <run>/overrides.json [--strict-end]"`; at most one run at a time (409 if busy) |
| GET `/api/runs` | | `[{"run_id","model","tag","status":"running|done|error","started","final_cosine","coverage":{"emulated","numpy","passthrough"},"dyn_packets","bytes_total", "path","target","path_inferred","run_group","leg_status","leg_status_reason","output_verdict","output_reason","cycles","rtl_cycles","simulator_sha","rtl_sha","opt_level"}]` newest first, from `docs/baselines/*/summary.json` plus live runs. `path` / `target` say which graph-compilation path and simulator the row is (schema 1.4; inferred and flagged with `path_inferred` for older summaries). `status` of a schema-1.4 summary follows `leg_status` (a leg that ran without a cosine, such as atalla-sim on FX programs, is `done`); group directories are listed by `/api/groups`, not here |
| GET `/api/runs/{id}` | | `{"status","config":<config.json>,"summary":<summary.json or null>,"progress":[events so far]}` |
| GET `/api/runs/{id}/events` | | Server-Sent Events: each progress line as `data: {...}\n\n`; closes after `done`/`error`; replays existing lines first |
| GET `/api/runs/{id}/log` | | text/plain run.log |
| GET `/api/runs/{id}/artifact` | `?node=matmul&kind=c|s|in` | `{"node","kind","path","text"}` from `<run>/out/` |
| POST `/api/runs/{id}/cancel` | | `{"ok":true}` |
| POST `/api/runs/{id}/export` | | `{"run_xlsx":"output/runs/<run_id>.xlsx","tracker_xlsx":"output/Atalla_Benchmarking_Tracker.xlsx"}` via `bench/tracker_export.py` |
| GET `/` and `/static/*` | | the UI (`bench/ui/static/index.html`, `app.js`, `style.css`) |

Run ids are the `docs/baselines/` directory names (`<model>__<tag>__<YYYYMMDD-HHMM>`). Errors return JSON `{"error": "..."}` with 4xx/5xx.

## E. Tracker export (`bench/tracker_export.py`)

Template: `bench/templates/Atalla_Benchmarking_Tracker.xlsx` (Robert's sheet: tabs Overview, Current Baseline, Metrics, Cost Model, Model Ops, Kernel Status, Planned Models, `Run - <name>`). `export_run(run_dir) -> run_xlsx` writes a standalone workbook with one `Run - <tag>` sheet in the template's run layout (Field/Value block, Aggregate metric block, "Kernel-level results from this run" table with columns Name, Op, Backend, Shape, Sched. pkts, Dyn. pkts, Retired, Load bytes, Write bytes, FLOPs, Cosine, Rel-L2, Rel-max). `rebuild_tracker(run_dirs) -> tracker_xlsx` copies the template and (1) replaces the data rows of "Current Baseline" with one row per run in the template's 14 columns, (2) replaces the "Current feature values" rows of "Cost Model" (Run, Traffic bytes, Dynamic pkts, Systolic ops, Vector ALU, Scalar ALU, Scalar mem, Branch/control, Use now), (3) adds/replaces a `Run - <tag>` sheet per run, (4) leaves Overview/Metrics/Model Ops/Kernel Status/Planned Models untouched except where a cell is explicitly updated by code with a measured fact. Keep the template's fonts/column widths where openpyxl allows.

## F. Unified harness (`bench/atalla_bench.py`) behind the workbench (added 2026-12-02)

`bench/ui/groups.py` is the layer; it launches the command and reads what the command wrote
(`docs/HARNESS.md`). It implements no check of its own. One job at a time across `/api/runs` and
`/api/groups` (409 otherwise). Every id is checked with `runs.valid_run_id` and resolved only under
`docs/baselines`; no request value is used as a path. The user's home directory is written as `~` in
every response.

| Method, path | Body / params | Returns |
|---|---|---|
| GET `/api/harness/matrix` | `?model=&path=` (both optional) | `atalla_bench.py matrix --json`: `rows:[{"model","path","target","level":"supported|experimental|unsupported","available":bool,"reason","caveats":[...]}]`, `cross_checks`, `not_in_v1`; plus `static` (the nine path x target rows), `models`, `paths`, `targets`, `pairs`, `size_params`, `exit_codes`. 400 for an unknown model or path |
| GET `/api/harness/doctor` | `?fresh=true` re-probes | `atalla_bench.py doctor --json`: `values`, `checkouts` (`short_sha`, `branch`, `dirty` per checkout), `probes`, `usable`, `notes` |
| GET `/api/groups` | | `[{"group_id","model","path","tag","targets":[...],"status":"running|done|partial|refused|failed|error","exit_code","started","legs":[{"target","status":"ran|failed|unsupported","reason","run_id","support_level","verdict","cycles","rtl_cycles","dyn_packets","simulator_sha","notes"}],"cross_checks_requested":[...],"cross_checks":[{"pair","verdict":"pass|fail|not_comparable","reason"}],"live":bool}]` newest first |
| POST `/api/groups` | `{"model","path":"fx|elf|mlir","targets":["fsim","cycle","rtl"],"cross_check":null|true|["cycle-rtl",...],"tag","seed","scale","strict":true|false|null,"tokens","dim","hidden","blocks","allow_unsupported":bool,"wall_timeout":seconds,"overrides":{...}}` | 201 `{"group_id","status":"running","command","cross_check":[pairs],"targets"}`. Starts `atalla_bench.py run --model M --path P --targets T --tag TAG --out-root docs/baselines --group-id ID --progress-jsonl <group>/progress.jsonl [--cross-check=PAIRS] ...` as an argv list in its own process group. `cross_check` null/false = none (the default: cross-checks are opt-in), true = every pair among the targets. 400 for anything the command would reject as a usage error; an unsupported combination is **not** a 400: it starts, and the group records the refusal with the tool's reason. `overrides` (section B) only with `path` fx |
| GET `/api/groups/{id}` | | `{"group_id","status","live","group":<group.json + "summary": the command's last line>,"legs":[group leg + "path","target","output_check","target_metrics","tools","final_cosine","leg_notes"],"request","progress":[events],"console","exit_codes"}` |
| GET `/api/groups/{id}/events` | | Server-Sent Events of the group's progress file: `start` (`mode:"group"`), `leg_start`, the forwarded FX events (`node_start`, `node_done`; run_graph's own terminal events arrive renamed `fx_start`/`fx_done`/`fx_error`), `program_done` (atalla-sim on one FX program), `rtl_container` (name of the docker container), `leg_done` (`status`, `verdict`, `cycles`, `run_id`), then exactly one `done` (`group_status`, `exit_code`, `summary`) or `error`; synthesised from `group.json` when the command emitted none |
| GET `/api/groups/{id}/log` | `?tail=N` | text/plain: the command's console output (when this server started it) and `group.log` |
| POST `/api/groups/{id}/cancel` | | `{"ok","killed","status"}`: SIGTERM to the command this server started; the command stops what it started (engine scripts, its own docker container) and records the cancel. 404 for a group this server did not start |
| POST `/api/groups/{id}/verify` | `{"pairs":["cycle-rtl"],"all_pairs":false,"atol","rtol"}` (all optional) | `atalla_bench.py verify --json`: `{"legs":[{"run_id","target","verdict","stored_verdict","recomputed":bool,"source","nodes_total","nodes_passed","failing_nodes","elements_compared":int|null}],"not_ran":[{"target","status","reason","run_id"}],"cross_checks":[...],"exit_code":0|1|4,"note"}`. `legs` are the legs that ran; `not_ran` lists the group's refused and failed legs (a failed one makes the exit code 4). Cross-checks only the pairs asked for; with none, only the per-leg output checks. 400 for an unknown pair, and for pairs asked of a single leg |
| POST `/api/harness/verify/{id}` | same body | the same for a single leg id or a group id |
| GET `/api/harness/compare` | `?runs=id1,id2,...` (leg or group ids, at most 12) | `atalla_bench.py compare --json`: `{"legs":[rows],"cross_checks":[every pair]}` |

A cross-check record: `{"pair","legs":[a,b],"program_equal":bool|null,"values":{"tensors_common","tensors_compared","tensors_equal","elements_compared","not_compared":[{"node","reason"}],"only_in_a","only_in_b","unknown_value_nodes","inconsistent","first_mismatch","equal"}|null,"cycles":{"a","b","delta","ratio"}|null,"verdict","reason"}`. `not_comparable` means nothing was compared; it is shown as such and never as a pass.
