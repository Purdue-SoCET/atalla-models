# Size-sweep run folders, 2026-11-29

One folder per `bench/run_benchmark.py` run (seed 42, chained inputs, strict gate enforced; functional sim
d3bff9d, compiler a9f5d529). Each holds `config.json` (command, provenance), `summary.json`, `metrics.json`,
`layers.csv` and `run.log`; compiled artifacts (`out/`) are not committed. Analysis, root causes and the limiter
map: `docs/size_limits_2026-11-29.md`. The table below is `bench/collect_size_sweep.py docs/baselines-size-2026-11-29`;
the same rows as JSON are in `sweep.json`. Re-run the named largest configurations with `bench/run_size_baselines.sh`.

Notes on provenance:

* "Tree" is the atalla-models commit recorded when the run finished. All of them contain the GEMM layout fix
  (f7cdaa1); the transformer rows also need ef5b8b9 (wide softmax, size flags); the N=1024 row needs 72e4dd1.
  Later commits changed documentation, tests and buffer placement for operands above 1.9 MB only.
* "(dirty)" means a tracked file had uncommitted edits when the run finished (work in progress on the same
  branch: the softmax kernel for the two AlexNetSmall rows at f7cdaa1, a documentation file for the others).
* `alexnet_small__legal-scale1.0` started at 9d5b403 and finished after 72e4dd1 was committed; the code it ran
  was loaded at start.
* Runs that were interrupted by an unrelated process kill at 23:04 WET, and one run refused by
  `check_vector_spill_band` before the softmax placement fix, were rerun and are not in this folder.
* Wall seconds were taken under a host load average of 20 to 130; compare the CPU-second columns.

| Model | Size | Flags | Verdict | cos | rel-L2 | rel-max | Worst node (rel-L2) | FLOPs | Static pkts | Dyn pkts | Bytes loaded / written | E / N / P | Compile CPU s | Sim CPU s | Wall s | Tree | Run id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alexnet_small | scale 0.125 | - | PASS | 0.999980 | 0.006301 | 0.01163 | matmul (0.009341) | 10,048,727 | 3,631 | 581,054 | 1,912,808 / 301,396 | 21 / 0 / 4 | - | - | 65 | f7cdaa1 (dirty) | alexnet_small__scale0.125__20261129-2253 |
| alexnet_small | scale 0.25 | - | PASS | 0.999991 | 0.005228 | 0.004902 | matmul_1 (0.01255) | 30,237,278 | 3,631 | 1,934,724 | 7,029,928 / 995,988 | 21 / 0 / 4 | - | - | 166 | f7cdaa1 (dirty) | alexnet_small__scale0.25__20261129-2254 |
| alexnet_small | scale 0.5 | - | PASS | 0.999993 | 0.003755 | 0.00431 | matmul_1 (0.01689) | 106,158,785 | 3,631 | 7,138,638 | 26,728,488 / 3,425,556 | 21 / 0 / 4 | 29 | 166 | 674 | 1812b2f | alexnet_small__scale0.5__20261129-2305 |
| alexnet_small | scale 0.75 | - | PASS | 0.999981 | 0.006779 | 0.005208 | matmul_1 (0.02036) | 243,497,342 | 3,631 | 15,990,996 | 60,326,184 / 7,669,652 | 21 / 0 / 4 | 45 | 381 | 928 | 4dcd6ab | alexnet_small__scale0.75__20261129-2317 |
| alexnet_small | scale 1 | - | PASS | 0.999965 | 0.008549 | 0.0101 | matmul_1 (0.02423) | 419,265,553 | 3,631 | 27,961,434 | 105,801,256 / 13,060,628 | 21 / 0 / 4 | 68 | 650 | 1616 | 9f4932a | alexnet_small__scale1.0__20261129-2309 |
| alexnet_small | scale 1 | ATALLA_PACKETIZER=compiler | PASS | 0.999965 | 0.008549 | 0.0101 | matmul_1 (0.02423) | 419,265,574 | 6,169 | 82,919,890 | 105,801,256 / 13,060,628 | 21 / 0 / 4 | 65 | 923 | 1359 | 72e4dd1 | alexnet_small__legal-scale1.0__20261129-2336 |
| gpt2_block | N=32 D=32 H=128 x2 | --blocks 2 | PASS | 0.999992 | 0.004107 | 0.007299 | mul_1 (0.007979) | 1,980,314 | 7,560 | 99,192 | 325,376 / 122,880 | 42 / 2 / 14 | 30 | 3 | 93 | 536da0d | gpt2_block__n32-d32-b2__20261129-2304 |
| gpt2_block | N=1024 D=32 H=128 | --tokens 1024 --dim 32 | PASS | 0.999997 | 0.002464 | 0.006667 | mul (0.007356) | 176,747,676 | 3,871 | 9,691,058 | 27,682,816 / 12,124,160 | 21 / 1 / 7 | 31 | 266 | 496 | 72e4dd1 | gpt2_block__n1024-d32__20261129-2352 |
| gpt2_block | N=128 D=128 H=512 | --tokens 128 --dim 128 | PASS | 0.999996 | 0.002865 | 0.006803 | mul (0.008509) | 61,021,551 | 3,871 | 1,791,986 | 6,775,040 / 2,359,296 | 21 / 1 / 7 | 16 | 48 | 203 | 536da0d | gpt2_block__n128-d128__20261129-2306 |
| gpt2_block | N=128 D=256 H=1024 | --tokens 128 --dim 256 | PASS | 0.999995 | 0.003189 | 0.007353 | add_8 (0.01021) | 225,090,494 | 3,871 | 5,840,162 | 22,921,472 / 7,766,016 | 21 / 1 / 7 | 19 | 165 | 461 | 4dcd6ab | gpt2_block__n128-d256__20261129-2318 |
| gpt2_block | N=128 D=256 H=1024 | --tokens 128 --dim 256  ATALLA_PACKETIZER=compiler | PASS | 0.999995 | 0.003189 | 0.007353 | add_8 (0.01021) | 225,090,515 | 6,766 | 20,729,780 | 22,921,472 / 7,766,016 | 21 / 1 / 7 | 18 | 228 | 309 | 85bb768 | gpt2_block__n128-d256-legal__20261129-2332 |
| gpt2_block | N=128 D=256 H=1024 | --tokens 128 --dim 256 ATALLA_GELU_KERNEL=tanh | PASS | 0.999994 | 0.003389 | 0.007353 | matmul_7 (0.01148) | 228,150,668 | 4,176 | 6,589,437 | 23,183,616 / 8,028,160 | 22 / 0 / 7 | 19 | 169 | 231 | 9d5b403 | gpt2_block__size-n128-d256-gelu-emu__20261129-2339 |
| gpt2_block | N=128 D=32 H=128 | --tokens 128 --dim 32 | PASS | 0.999997 | 0.002576 | 0.003759 | mul (0.007758) | 5,715,411 | 3,871 | 298,094 | 922,880 / 368,640 | 21 / 1 / 7 | 15 | 8 | 58 | 615b2c9 | gpt2_block__n128-d32__20261129-2302 |
| gpt2_block | N=128 D=64 H=256 | --tokens 128 --dim 64 | PASS | 0.999996 | 0.002704 | 0.008197 | matmul (0.007703) | 17,698,823 | 3,871 | 649,178 | 2,277,632 / 835,584 | 21 / 1 / 7 | 16 | 18 | 104 | 536da0d | gpt2_block__n128-d64__20261129-2304 |
| gpt2_block | N=128 D=768 H=3072 | --tokens 128 --dim 768 | PASS | 0.999992 | 0.004025 | 0.006944 | matmul_7 (0.01518) | 1,913,681,408 | 3,873 | 45,533,668 | 182,862,080 / 60,850,176 | 21 / 1 / 7 | 32 | 1120 | 1750 | 9d5b403 | gpt2_block__n128-d768__20261129-2347 |
| gpt2_block | N=256 D=256 H=1024 | --tokens 256 --dim 256 | PASS | 0.999995 | 0.003079 | 0.007353 | add_8 (0.01006) | 484,969,214 | 3,871 | 12,625,874 | 49,349,120 / 16,777,216 | 21 / 1 / 7 | 20 | 343 | 579 | 9f4932a | gpt2_block__n256-d256__20261129-2325 |
| gpt2_block | N=32 D=128 H=512 | --tokens 32 --dim 128 | PASS | 0.999996 | 0.002915 | 0.003571 | mul (0.008277) | 13,606,948 | 3,780 | 395,529 | 1,513,984 / 522,240 | 21 / 1 / 7 | 15 | 10 | 72 | 615b2c9 | gpt2_block__n32-d128__20261129-2303 |
| gpt2_block | N=32 D=256 H=1024 | --tokens 32 --dim 256 | PASS | 0.999994 | 0.003453 | 0.007874 | matmul_7 (0.01024) | 53,011,224 | 3,780 | 1,370,853 | 5,401,600 / 1,824,768 | 21 / 1 / 7 | 16 | 36 | 169 | 1812b2f | gpt2_block__n32-d256__20261129-2310 |
| gpt2_block | N=32 D=32 H=128 | --tokens 32 --dim 32 | PASS | 0.999996 | 0.002945 | 0.004545 | mul (0.007425) | 990,157 | 3,780 | 49,596 | 162,688 / 61,440 | 21 / 1 / 7 | 14 | 1 | 35 | ef5b8b9 | gpt2_block__n32-d32__20261129-2259 |
| gpt2_block | N=32 D=64 H=256 | --tokens 32 --dim 64 | PASS | 0.999995 | 0.00301 | 0.009524 | matmul (0.007635) | 3,582,762 | 3,780 | 128,187 | 464,128 / 165,888 | 21 / 1 / 7 | 14 | 3 | 40 | 99f86fb | gpt2_block__n32-d64__20261129-2300 |
| gpt2_block | N=64 D=128 H=512 | --tokens 64 --dim 128 | PASS | 0.999996 | 0.002961 | 0.007143 | mul (0.008411) | 28,313,208 | 3,871 | 827,174 | 3,147,904 / 1,089,536 | 21 / 1 / 7 | 15 | 22 | 62 | 4dcd6ab | gpt2_block__n64-d128__20261129-2326 |
| gpt2_block | N=64 D=256 H=1024 | --tokens 64 --dim 256 | PASS | 0.999995 | 0.00327 | 0.007874 | add_8 (0.01024) | 108,197,088 | 3,871 | 2,802,302 | 11,022,464 / 3,727,360 | 21 / 1 / 7 | 17 | 74 | 311 | 1812b2f | gpt2_block__n64-d256__20261129-2312 |
| gpt2_block | N=64 D=32 H=128 | --tokens 64 --dim 32 | PASS | 0.999996 | 0.002706 | 0.003876 | mul (0.007657) | 2,273,130 | 3,871 | 116,948 | 370,816 / 143,360 | 21 / 1 / 7 | 14 | 3 | 38 | ef5b8b9 | gpt2_block__n64-d32__20261129-2300 |
| gpt2_block | N=64 D=64 H=256 | --tokens 64 --dim 64 | PASS | 0.999996 | 0.002818 | 0.008299 | matmul (0.007473) | 7,727,172 | 3,871 | 280,250 | 998,528 / 360,448 | 21 / 1 / 7 | 15 | 7 | 58 | 99f86fb | gpt2_block__n64-d64__20261129-2301 |
| gpt2_block | N=64 D=64 H=256 x2 | --tokens 64 --dim 64 --blocks 2 | PASS | 0.999991 | 0.004129 | 0.007519 | matmul_13 (0.009523) | 15,454,344 | 7,742 | 560,500 | 1,997,056 / 720,896 | 42 / 2 / 14 | 31 | 15 | 57 | 9d5b403 | gpt2_block__size-n64-d64-2blocks__20261129-2343 |
| gpt2_block | N=64 D=768 H=3072 | --tokens 64 --dim 768 | PASS | 0.999991 | 0.004152 | 0.006993 | matmul_7 (0.01521) | 943,890,050 | 3,873 | 22,453,216 | 90,198,144 / 30,007,296 | 21 / 1 / 7 | 27 | 554 | 681 | d191cf6 (dirty) | gpt2_block__n64-d768__20261129-2335 |
| vit_micro | N=128 D=128 H=256 | --tokens 128 --dim 128 | PASS | 0.999986 | 0.005257 | 0.008671 | matmul_6 (0.008479) | 39,334,635 | 3,405 | 1,219,162 | 4,624,384 / 1,605,632 | 19 / 2 / 7 | 14 | 32 | 151 | 1812b2f | vit_micro__n128-d128__20261129-2308 |
| vit_micro | N=128 D=256 H=512 | --tokens 128 --dim 256 | PASS | 0.999982 | 0.005962 | 0.008475 | add_9 (0.009803) | 156,089,243 | 3,405 | 4,189,834 | 16,400,384 / 5,570,560 | 19 / 2 / 7 | 17 | 120 | 386 | 4dcd6ab | vit_micro__n128-d256__20261129-2317 |
| vit_micro | N=128 D=256 H=512 | --tokens 128 --dim 256  ATALLA_PACKETIZER=compiler | PASS | 0.999982 | 0.005962 | 0.008475 | add_9 (0.009803) | 156,089,262 | 5,810 | 14,749,974 | 16,400,384 / 5,570,560 | 19 / 2 / 7 | 15 | 167 | 222 | 9d5b403 | vit_micro__n128-d256-legal__20261129-2337 |
| vit_micro | N=128 D=32 H=64 | --tokens 128 --dim 32 | PASS | 0.999995 | 0.003218 | 0.006329 | add_9 (0.006586) | 2,577,927 | 3,405 | 147,838 | 485,632 / 180,224 | 19 / 2 / 7 | 15 | 4 | 32 | 4dcd6ab | vit_micro__n128-d32__20261129-2324 |
| vit_micro | N=128 D=64 H=128 | --tokens 128 --dim 64 | PASS | 0.999989 | 0.004632 | 0.006494 | add_9 (0.007821) | 9,991,187 | 3,405 | 394,786 | 1,418,240 / 507,904 | 19 / 2 / 7 | 14 | 11 | 82 | 536da0d | vit_micro__n128-d64__20261129-2307 |
| vit_micro | N=32 D=128 H=256 | --tokens 32 --dim 128 | PASS | 0.999986 | 0.005282 | 0.009259 | matmul_6 (0.008291) | 9,834,066 | 3,405 | 305,530 | 1,156,096 / 401,408 | 19 / 2 / 7 | 14 | 8 | 68 | 615b2c9 | vit_micro__n32-d128__20261129-2304 |
| vit_micro | N=32 D=256 H=512 | --tokens 32 --dim 256 | PASS | 0.999982 | 0.005979 | 0.008772 | add_9 (0.00987) | 39,022,718 | 3,405 | 1,048,198 | 4,100,096 / 1,392,640 | 19 / 2 / 7 | 14 | 28 | 136 | 1812b2f | vit_micro__n32-d256__20261129-2311 |
| vit_micro | N=32 D=32 H=64 | --tokens 32 --dim 32 | PASS | 0.999995 | 0.003127 | 0.003289 | matmul_6 (0.006494) | 644,889 | 3,405 | 37,699 | 121,408 / 45,056 | 19 / 2 / 7 | 13 | 1 | 34 | 99f86fb | vit_micro__n32-d32__20261129-2301 |
| vit_micro | N=32 D=64 H=128 | --tokens 32 --dim 64 | PASS | 0.999988 | 0.004887 | 0.006536 | add_9 (0.008344) | 2,498,204 | 3,405 | 99,436 | 354,560 / 126,976 | 19 / 2 / 7 | 13 | 2 | 40 | 615b2c9 | vit_micro__n32-d64__20261129-2302 |
| vit_micro | N=64 D=128 H=256 | --tokens 64 --dim 128 | PASS | 0.999986 | 0.005229 | 0.006135 | matmul_6 (0.008335) | 19,667,589 | 3,405 | 610,074 | 2,312,192 / 802,816 | 19 / 2 / 7 | 14 | 16 | 88 | 536da0d | vit_micro__n64-d128__20261129-2306 |
| vit_micro | N=64 D=256 H=512 | --tokens 64 --dim 256 | PASS | 0.999981 | 0.006116 | 0.008929 | add_9 (0.009968) | 78,044,893 | 3,405 | 2,095,410 | 8,200,192 / 2,785,280 | 19 / 2 / 7 | 15 | 56 | 242 | 1812b2f | vit_micro__n64-d256__20261129-2313 |
| vit_micro | N=64 D=32 H=64 | --tokens 64 --dim 32 | PASS | 0.999995 | 0.003053 | 0.006579 | matmul_6 (0.006414) | 1,289,235 | 3,405 | 74,412 | 242,816 / 90,112 | 19 / 2 / 7 | 13 | 2 | 40 | 99f86fb (dirty) | vit_micro__n64-d32__20261129-2301 |
| vit_micro | N=64 D=64 H=128 | --tokens 64 --dim 64 | PASS | 0.999988 | 0.004934 | 0.009868 | add_9 (0.008) | 4,995,865 | 3,405 | 197,886 | 709,120 / 253,952 | 19 / 2 / 7 | 14 | 5 | 51 | 615b2c9 | vit_micro__n64-d64__20261129-2303 |

