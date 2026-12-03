/*
 * Minimal repro: a signed count-down loop that tests `i >= 0` never terminates
 * on the functional simulator (atalla-functional-sim main d3bff9d), although
 * the compiler (aihw-ppci-compiler atalla-arch a9f5d529) emits correct code.
 *
 * Expected: the loop runs 4 times (i = 3, 2, 1, 0), the program stores 4 at
 * address 0x100 and halts.
 * Observed: the simulator never reaches halt.  The loop test compiles to
 * `blt_s x10, x11, <exit>` (x11 = 0); after `subi_s x10, x10, 1` takes i from 0 to -1 the
 * register holds 0xFFFFFFFF, and the simulator's blt.s/bge.s compare the raw
 * unsigned register values (ScalarRegisterFile.write masks to 32 bits,
 * functional_sim.py compares sregs.read() results directly), so -1 < 0 is
 * false and the loop continues forever.
 *
 * Build and run: see signed_branch_countdown_repro.md next to this file.
 * Change `#if 1` to `#if 0` for the terminating control with the same body.
 */
int main() {
    int* out = (int*)256;
    int n = 0;
#if 1
    int i = 3;
    while (i >= 0) {        /* never exits on the functional simulator */
        n = n + 1;
        i = i - 1;
    }
#else
    int i = 4;
    while (i > 0) {         /* control: exits after 4 iterations */
        i = i - 1;
        n = n + 1;
    }
#endif
    *out = n;
    atalla_halt();
    return 0;
}
