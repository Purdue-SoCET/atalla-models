# Upstream re-baseline (compiler atalla-arch f6696bec, functional_sim main d3bff9d)

gemm.py change: weight rows pushed last-to-first for the lw.vi flip (fsim PR #3). The first version used
`while (wi >= 0)` counting down; on these pins that loop never terminated (basic ran 10+ min vs ~6 s).
Rewritten as a count-up loop with `wi = tile_sz - 1 - wc`, which works. Not yet isolated whether compiler or sim.

All 14 runs rc 0, seed 42, runs-upstream/.

- Coverage (E/N) and final cosine: identical to the 2026-11-04 baselines for every model.
- DRAM bytes loaded/written: identical for every run, both schedules.
- Static packets: +0.3 to +1.0%. Dynamic packets: +2 to +16% (basic largest). Part of this is the extra
  index arithmetic in the count-up workaround, which hits the baseline schedule (32 iterations) harder than
  double_buffer (16 iterations, unrolled by 2), so new-pin double_buffer packet savings are inflated
  (basic -13.4%, alexnet_small -6.5%, gpt2_block -4.4% vs -7.4/-2.8/-2.3% on old pins). Byte savings unchanged.
- Systolic share of retired instructions 0.8-2.9%; matmul share of FLOPs 73-97% (basic 76% vs 78% before).

Conclusion: the poster's claims (coverage/accuracy, instruction-share finding, schedule byte savings) hold on the
upstream heads; the poster keeps the old-pin numbers because the new-pin packet counts include the workaround.
