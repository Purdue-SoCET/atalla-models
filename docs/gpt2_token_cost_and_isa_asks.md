# GPT-2 token cost on Atalla, what the RTL does to compiled kernels, and ISA asks

2026-12-13, branch `break/funcsim-rs`. Every number here can be regenerated:

```bash
python bench/gpt2_token.py --tokens 1  --compiled     # decode
python bench/gpt2_token.py --tokens 32 --compiled     # prefill
python bench/cycle_check.py --static  <run dir>/*.in   # packets the RTL cannot execute
python bench/cycle_check.py --trim-stores <run dir>/*.in
```

Packets are from the Rust functional simulator. Cycles are from `atalla-sim`
(Purdue-SoCET, commit 72362a1), which transcribes the scheduler RTL on atalla
branch `scheduler_integration_SP26_joshklug`. No RTL simulation was run.

## 1. Full-size GPT-2 small (12 layers, width 768, vocabulary 50257)

Sections 1 to 4 were measured before the matmul kernel was reordered for issue
latency. Section 6 has the numbers after it: more packets, about a third of the cycles.

One of each kernel shape is simulated at its real size and multiplied by how
often it occurs. Context is 32 keys and values per head (the softmax kernel's
row limit). Embedding lookup is left out. Bias is preloaded into the matmul
output, so a linear layer is one kernel.

| | Decode, 1 token | Prefill, 32 tokens |
|---|---|---|
| Packets, packed kernels | 4,446,436 | 10,539,712 |
| Packets per token | 4,446,436 | 329,366 |
| Packets, compiled kernels | 77,491,431 (17.4x) | 139,954,675 without the LM head (15.3x; packed without it is 9,170,121) |
| Share in matmul | 99.4% | 94.1% |
| Largest single kernel | LM head, 30.8% | MLP c_fc, 26.9% |
| Packets carrying `gemm.vv` or `lw.vi` | 90.0% | 62.5% |
| Array use in those packets | 3.0% | 41.1% (50.0% without the LM head) |
| Slot fill | 49.7% | 55.2% |
| Matmul packets over the ISA floor | 1.10x | 1.51x |

What this says:

- **Prefilling 32 tokens costs 2.4x the packets of decoding one**, so 13.5x
  fewer packets per token. Decode pays the full weight stream for one row of
  activations.
- **Array use tops out at 50% for 32 rows.** A weight tile costs 32 `lw.vi`
  packets and then serves 32 `gemm.vv` packets. Decode gets 1 useful row out
  of 32 from each of those, hence 3%. Use above 50% needs more than 32 rows
  per weight tile (batch, or longer prefill), not a better kernel.
- **Scalar and branch instructions are 6.1% of instructions in decode and 3.0%
  in prefill.** In the packed kernels address generation and loop control are
  no longer where packets go. Vector loads and stores are 45% and 53%.
- **Everything except matmul is 0.6% of decode and 5.9% of prefill.**

## 2. Why compiled kernels do not run on the RTL

Three separate problems. All three are invisible on the functional simulators.

**a. The assembler puts several ALU instructions in one packet, and the RTL
drops all but the first.** `functional_sim/build_compiler.py` (`_can_admit`,
`_validate_packets`) packs under four rules only: four instructions, one vector
instruction, one memory instruction, no register read or written twice. It has
no model of the scalar execute units. In the RTL there is one of each:

| Unit | Instructions |
|---|---|
| EX1 | integer ALU, `lui`/`li`, branches, jumps |
| EX2 | divide, modulo, `rcp.bf`, `sqrt.bf`, int/BF16 conversion, `mv.stm` |
| EX3 | `add.bf`, `sub.bf`, `mul.bf`, `slt.bf` |
| EX4 | `mul.s` |
| EX5 | scalar load and store |

`xbar_4x5_exec_comb.sv` routes with a priority chain per unit
(`if (r1_ex1) … else if (r2_ex1) …`): the first slot that wants a unit gets it,
the others go nowhere. There is no stall and no error. Likewise
`source_reg_allocator.sv` has 4 scalar, 4 vector and 2 mask read ports, and
`scheduler_core.sv` routes at most `LANE_ISSUE_W = 2` lane operations.

Measured on the compiled baselines: 268 of 3,918 static packets in the GPT-2
block, 264 of 3,720 in AlexNet-small, 108 of 1,593 in `basic` break the
contract, every one of them the EX1 rule (typically `lui.s, addi.s, addi.s,
lui.s`). On the cycle simulator such a program loses a loop-counter or address
update and never halts.

`functional_sim/src/misc/packet_checker.py` does list one ALU instruction per
packet, but nothing imports it.

Fix, opt-in on our side because the assembler is another team's submodule:
`ATALLA_RTL_PACKETS=1` (`atalla-graph/codegen/rtl_packets.py`) adds one
instruction per scalar unit and four scalar reads to the admission test.
Result: zero illegal packets, identical per-layer accuracy, and the programs
halt on the cycle simulator. Cost: +9.7% packets on `basic` (2,941 to 3,226),
+13.5% on the GPT-2 block (50,553 to 57,378).

**b. The C compiler spills vector registers to the stack with scratchpad id 3.**
Compiled code contains `vreg_st v1, x10, x9, 31, 3` with `x10` a stack address.
The functional simulators treat id 3 as "write this vector to DRAM". The RTL
has four real scratchpads and no path from a vector register to DRAM, so the
spill lands in pad 3 at a row derived from a stack address.

**c. Nothing waits for a DMA to finish.** An SDMA holds its `rs1` register busy
until the data is in the scratchpad; that is the only interlock. Compiled code
does `lui_s x11, 0; scpad_ld x11, …` and then `vreg_ld v1, x10, x9, …`, which
does not read `x11`, so the load can read the pad before the DMA lands. The
hand-packed kernels had the same bug until 992a765.

With (a) fixed, compiled `add`, `mul`, `relu` and `matmul` run to `halt` with
no illegal packets but their outputs still differ from the functional
simulator. (b) and (c) are the remaining causes as far as I can tell from the
generated code; I did not fix them, since both are in the compiler.

The hand-packed kernels obey all of these: 0 illegal packets in 11,394 static
packets, 95 of 104 programs bit-identical on the cycle simulator.

## 3. Cycles: packets are not the cost any more

Packed kernels on the cycle simulator (cold instruction cache, DRAM latency 6):

| Kernel | Packets | Cycles | Cycles per packet |
|---|---|---|---|
| matmul 1x768x768 + bias | 21,005 | 349,458 | 16.6 |
| matmul 32x32x64 | 226 | 4,782 | 21.2 |
| layernorm 32x768 | 8,349 | 132,187 | 15.8 |
| softmax 32x32 | 191 | 3,356 | 17.6 |
| add 24,576 | 1,776 | 22,125 | 12.5 |
| GELU 98,304 | 27,103 | 192,937 | 7.1 |

At 16.6 cycles per packet a decoded token is roughly 74 million cycles
(extrapolated from the 768x768 matmul; the larger matmuls were not run).

Where the 349,458 cycles of the 768x768 matmul go:

| | Cycles | Share |
|---|---|---|
| `lw.vi` waiting for the `vreg.ld` that feeds it | 202,104 | 58% |
| Waiting for the weight-tile DMA into SP1 | 112,314 | 32% |
| Register-file read serialisation | 12,411 | 4% |
| Issuing packets | 21,005 | 6% |

A warm instruction cache changes nothing (349,363). DRAM latency 1 instead of 6
gives 275,347.

So a kernel that is within 10% of the packet floor still spends 94% of its
cycles stalled, on two things: the scratchpad-to-register-to-array trip for
every weight row, and the weight DMA.

The 32x768x768 matmul could not be run: its loop body is longer than the RTL's
branch reach (10-bit offset, about 102 packets either way). The functional
simulators count branch offsets differently and accept it.

## 4. Whole-model static schedule against per-op kernels

I did not build a whole-model schedule. What the measurements bound:

- **Removing activation traffic between ops is worth little.** All non-matmul
  kernels together are 0.6% of decode packets and 5.9% of prefill packets, and
  only part of that is the store-then-reload a fused schedule would remove.
- **Dispatch cost between kernels is not measurable here**: each kernel is a
  separate program, so there is no call sequence to time.
- **The lever a whole-model schedule does have is the weight stream.** 32% of
  matmul cycles are waits for the next weight tile. A schedule that knows the
  next op can start that DMA during the current op's last tile, and across op
  boundaries. Within one matmul the same overlap needs a second pad for
  weights, which the kernel can do today on four-pad hardware.

So the megakernel question, restated with numbers: per-op kernels are already
near the packet floor, fusion of ops saves at most a few percent of packets,
and the open gain is cycle-level overlap of weight loading, which is as much a
kernel and ISA matter as a scheduling one.

## 5. ISA and toolchain asks for Ax02

Ordered by measured effect.

1. **Push weights from a scratchpad row directly** (`lw` with a pad row
   operand, or a multi-row push). Today each weight row is `vreg.ld` then
   `lw.vi`; that pair is most of the 45–53% of instructions that are vector
   memory operations and 58% of matmul cycles. This is the largest single item.
2. **Let weight DMA overlap compute.** 32% of matmul cycles. Software half: use
   a second pad for weights (needs the functional simulators to model four
   pads; they model two plus the id-3 spill). Hardware half: an SDMA that does
   not block the pad's rows it is not writing.
3. **Accumulating `gemm.vv`** (add into the destination). Each extra K tile
   costs an `add.vv` and a lane slot; with two lane operations per packet this
   competes with everything else in the packet.
4. **Make an illegal packet a fault, not a silent drop.** Decode 2 already
   knows the unit each slot needs. A trap or a simulation assertion would have
   caught section 2a immediately.
5. **A defined vector spill, or none.** Either give the compiler a real
   register-to-DRAM path or make it stop emitting id-3 spills.
6. **A DMA completion that does not depend on which register the next
   instruction happens to read** (for example `vreg.ld` waiting on its pad's
   busy flag).
7. **Longer branch reach**, or the assembler inserting `jal` trampolines.

Not on the list: hardware loops and address-generation units. They were the
expected ask, and they would matter for compiled code, but in packed kernels
scalar and branch work is 3–6% of instructions.

Agreements needed between the simulators before any of this is comparable:
`jal` and branch offset units, weight column order after pushes, the DMA wait
rule, and `atalla-sim`'s DMA store writing whole 32-byte bursts past a narrow
row (worked around here with `--trim-stores`).

## 6. After reordering the matmul kernel for issue latency

Section 3 found the kernel stalled 94% of the time. Three changes to
`kernels/gemm_packed.py` and `kernels/packer.py`, all bit-exact on both
simulators:

- **Consumers sit a few rows behind their producers.** Issue is in packet
  order and a packet waits for every register it reads, so `vreg.ld` then
  `lw.vi` back to back stalls about 11 cycles, and `gemm.vv` then `vreg.st`
  about 45. A push now follows its load by 5 loads, an add follows its gemm by
  12 rows, a store follows its add by 3 (`ISSUE_GAP` in `packer.py`). This costs
  registers, not arithmetic.
- **A single-row matmul splits each weight tile over both scratchpads**: the
  first 16 rows to SP1, the rest to the top half of SP0, which a one-row A
  leaves empty. The two DMAs run side by side (204 cycles for a 32-row tile,
  108 for two halves) and the loads alternate between pads.
- **Branch reach is 100 packets**, so loops the RTL could not branch over use
  the jump form. The 32-row 768-wide matmuls now run on the cycle simulator.

| | Before | After |
|---|---|---|
| matmul 1x768x768 + bias, cycles | 349,458 | 113,068 (3.1x) |
| matmul 1x768x768 + bias, packets | 21,005 | 27,584 |
| matmul 32x32x64, cycles | 4,782 | 2,187 (2.2x) |
| matmul and conv kernels of the six test models, cycles | 191,176 | 73,428 (2.6x) |
| All 103 kernels of the six test models, cycles per packet | 17.0 | 9.7 |
| Decode, packets per token | 4,446,436 | 5,821,438 (+31%) |
| Prefill of 32, packets | 10,539,712 | 12,638,110 (+20%) |
| Decode, cycles per token | about 74 million | about 24 million |
| Prefill of 32, cycles | not runnable | about 76 million (2.4 million per token) |

Packets went up because a push or a store now often sits alone in a packet
instead of sharing one with the instruction that feeds it. Packets were the
wrong target once the kernel was near the floor: the trade is 20 to 31% more
packets for roughly a third of the cycles.

The cycle totals are sums of per-kernel runs. Not run and scaled from cycles
per packet of the nearest measured kernel: the LM head (both rows), and the two
32-row MLP matmuls in prefill.

Where the 1x768x768 matmul's 113,068 cycles go now: about 108 of the 197
cycles per weight tile are still the DMA. That is the next limit, and it is
ask 2 in section 5. The other kernels (layernorm, softmax, attention, the
element-wise ones) have not been reordered yet; layernorm is at 15.8 cycles
per packet.

Regression after the change: 57 of 57 kernel cases and 18 of 18 matmul shapes
identical to the compiled kernels; six models with identical per-layer
accuracy; Rust and Python simulators agree on 103 of 103 kernels; on the cycle
simulator 94 of 103 programs are bit-identical with no illegal packets, and the
other 9 are the same reduction-order differences as before.

## 7. Latency-aware packing for every kernel

The reordering of section 6 is now a rule in the packer (`LATENCY` in
`kernels/packer.py`) rather than something each kernel does by hand: an
instruction is placed at least its producer's latency, in packets, after the
producer, and other rows' work fills the gap when the kernel's register pools
allow rows to overlap. Softmax, layernorm and attention got wider register
pools for that. `ATALLA_PACK_LATENCY=0` gives the fewest-packets packing back.
`bench/packed_ops_check.py --cycles` reports cycles per kernel.

Latencies measured on atalla-sim, in cycles until a consumer can issue:
`vreg.ld` 12, lane add/sub/mul and compares 5, `expi.vi` 18, `rsum.vi` and
`rmax.vi` 36, `gemm.vv` 42, `rcp.bf` and `sqrt.bf` 14, `mul.bf`/`add.bf` 4.
Reductions, lane ops, loads and `gemm.vv` are pipelined (about 3 cycles an
instruction in a stream). `expi.vi` (16.5) and `rcp.bf`/`sqrt.bf` (14.7) are
not: one at a time.

| Kernel | Cycles, fewest packets | Cycles now | Packets, before and now |
|---|---|---|---|
| layernorm 32x768 | 132,187 | 52,068 (2.5x) | 8,349 / 14,783 |
| layernorm 32x32 | 5,537 | 3,027 (1.8x) | 371 / 545 |
| softmax 32x32 | 3,348 | 2,030 (1.6x) | 191 / 307 |
| fused attention 32x32 | 7,107 | 3,302 (2.2x) | 338 / 529 |
| GELU 98,304 | 192,937 | 134,040 (1.4x) | 27,103 / 35,551 |
| add 24,576 | 22,125 | 13,151 (1.7x) | 1,776 / 2,160 |
| all 103 kernels of the six test models | 287,705 | 133,264 (2.2x) | 16,941 / 20,123 |

Whole-token totals, with the 32-row MLP matmuls now measured (only the LM head
is still scaled from cycles per packet):

| | Packets | Cycles |
|---|---|---|
| Decode, 1 token | 5,952,847 | about 24.2 million |
| Prefill, 32 tokens | 14,802,175 | about 72.4 million (2.3 million per token) |

The matmul kernels gained nothing more from the general rule (they were already
reordered) and pay about 17% more packets for it in prefill. Softmax is now
bounded by straight-line code: its 307 packets run once, so about 460 of its
2,030 cycles are instruction fetch, and the unpipelined `expi.vi` sets the
floor after that.

Two more asks follow from this: a pipelined `expi.vi` and `rcp.bf`, and kernels
written as short loops rather than unrolled rows wherever fetch dominates.

## 8. Against the atalla-inference GPT-2 release

Release `gpt2-124m-rtl-e62d0fb` (SoCETOrganization/atalla-inference, 2026-12-14)
runs one token of real GPT-2 124M on the RTL-profile functional simulator in
162,389,265 packets with logits inside tolerance of the Hugging Face model.

| | Their release | Here, compiled | Here, packed |
|---|---|---|---|
| Functional packets, one token | 162.4M | 77.5M | 6.0M |
| Weights | real, validated | random | random |
| Attention context | 1 token | 32 | 32 |
| Linear layers | compensated sums (`linear_precise`) | plain BF16 | plain BF16 |
| Embedding lookup | included, about 1.1M | left out | left out |

These are not the same computation. Their notes say compensated Linear is the
main cost and is what brought the logits inside tolerance. The packed matmul
here is bit-identical to the plain compiled matmul, which has never been
checked against real GPT-2 weights at full size, so 6.0M is the cost of a
model that may not meet their tolerance. The useful next step between the two
efforts is a packed `linear_precise`, checked on their release's weights.

## 9. Real GPT-2 weights: plain BF16 matmul does not meet tolerance

`bench/gpt2_validate.py` runs every kernel of GPT-2 124M at full size on the
Rust simulator, chained, with the real weights (openai-community/gpt2,
revision 607a30d), and compares the 50257 logits with a float64 reference
computed from the same weights. The reference picks 198 for token 50256 and 11
for token 15496, the same as the atalla-inference release reports.

| Input token | Picked here | Reference | Logit error, max / mean | Logits inside atol 0.01, rtol 0.03 |
|---|---|---|---|---|
| 50256 | 464 (reference's second choice) | 198 | 10.6 / 8.3 | 0 of 50257 |
| 15496 | 11 | 11 | 9.4 / 7.7 | 0 of 50257 |

5,950,055 packets per token. The top five are the same tokens in a slightly
different order both times; the error is mostly a common offset of about 8 on
every logit, and the reference's top-two margin is only 0.5 and 0.2.

Where it comes from: one kernel. In layer 2 the MLP output projection
(3072 to 768) writes 2309.7 into residual dimension 447, one of GPT-2's few
very large dimensions, and the kernel returns a value 85.7 off (3.7%). Every
other kernel in that layer is within 0.83. Rounding the weights to BF16
accounts for 0.4 of it; the rest is the running sum. The sum is kept in BF16
across 96 K-tiles, and once it passes 2048 one BF16 step is 16, so each tile's
contribution is rounded to the nearest 16. The same effect gives 2.0 in
layer 0 and 6.3 in layer 11's attention projection (output -2585). After
layer 2 the residual stream carries an error of 50 to 100 in that dimension to
the end; the layers after it each add under 11.

So the 6.0M-packet figure is for a model that picks plausible tokens but is
not GPT-2 to the release's tolerance, and their compensated Linear is needed,
not optional. What would fix it here, cheapest first: sum the K-tiles
pairwise instead of as a running total (no new instructions, more vector
registers); a compensated sum in the packed kernel (about 3 extra lane ops per
tile); or a wider accumulator in the array (an Ax02 ask: `gemm.vv` that
accumulates in FP32 and rounds once).

### 9.1 Compensated tile sum (`ATALLA_GEMM_SUM=compensated`)

The single-row matmul can now add each tile with an error-free two-sum and
fold the collected rounding errors in once at the end (six more lane ops a
tile; other shapes keep the running sum; off by default because it is no
longer bit-identical to the compiled kernel).

| Input token | Sum | Picked (reference) | Top five match | Logit error, max / mean | Outside tolerance | Packets |
|---|---|---|---|---|---|---|
| 50256 | running | 464 (198) | same set, reordered | 10.6 / 8.3 | 50,257 | 5,950,055 |
| 50256 | compensated | 198 (198) | yes, in order | 3.1 / 2.25 | 50,257 | 6,704,556 |
| 15496 | running | 11 (11) | same set, reordered | 9.4 / 7.7 | 50,257 | 5,950,055 |
| 15496 | compensated | 11 (11) | four of five | 1.6 / 1.10 | 1,752 | 6,704,556 |

Both tokens are now right, for 12.7% more packets, but the logits are still
outside the release's tolerance. That is not the summation any more. A NumPy
model of the whole pass in which every Linear is summed exactly and rounded to
BF16 once gives mean logit errors of 1.8 and 1.0 and also fails the tolerance
(49,955 and 204 logits outside). The floor is BF16 itself: the residual stream
holds values near 2300 where one BF16 step is 16, and `gemm.vv` rounds each
32-term tile to BF16 before it can be summed (the layer-2 worst case is still
15.5 off, one BF16 step, after compensation). Meeting atol 0.01 / rtol 0.03
needs more than 16 bits somewhere: the residual stream kept as a high and low
BF16 pair, or FP32 accumulation and storage for it. The same NumPy model says
pairwise summation would do about as well as compensation (mean 0.6) at
no extra lane ops, but it does not fit a K loop.

On atalla-sim the compensated 1x768x768 matmul is bit-identical to the
functional result with no illegal packets and takes 129,253 cycles against
115,359 for the running sum (12% more).
