#define CFG_BASE  0x3C
#define ROWS      7
#define WIDTH_M1  31
#define ALL_MASK  0xFFFFFFFF


int main() {
    int cfg = CFG_BASE;
    int IN_GMEM;
    int OUT_GMEM;
    // asm("lw_s %0, 0(%1)" : "=r"(IN_GMEM)  : "r"(cfg));
    // asm("lw_s %0, 4(%1)" : "=r"(OUT_GMEM) : "r"(cfg));
    IN_GMEM = *(volatile int *)(cfg + 0);
    OUT_GMEM = *(volatile int *)(cfg + 4);

    int sp = 0;
    int all_mask = ALL_MASK;
    int sdma_ctl;
    // asm("li_s %0, 242221063" : "=r"(sdma_ctl));
    sdma_ctl = 242221063; //rows ans columns = 7, scpd id = 0, cols in full = 7

    scpad_load(sp, IN_GMEM, sdma_ctl);

    int row = 0;
    while(row < ROWS) {
        vec v = vector_load(0, row, WIDTH_M1, 0);

        vec vsquare = vec_op_masked("*", v, v, all_mask);
        vec vcubed = vec_op_masked("*", vsquare, v, all_mask);
        vec v3term = vec_op_masked("*", vcubed, 0.44715f, all_mask);
        vec v3added = vec_op_masked("+", v3term, v, all_mask);
        vec tanhinside = vec_op_masked("*", v3added, 0.44921875, all_mask); //the actual value is sqrt2/pi = 0.4501581581, closest bf16 used

        //tanh calculation
        vec neg2 = vec_op_masked("*", tanhinside, -2.0f, all_mask);
        vec exp = vec_op_masked("EXP", neg2, 0, all_mask);
        vec added = vec_op_masked("+", exp, 1.0f, all_mask);
        vec sigmoid = vec_op_masked("/", added, 0, all_mask);
        vec sig2 = vec_op_masked("*", sigmoid, 2.0f, all_mask);
        vec tanh = vec_op_masked("-", sig2, 1.0f, all_mask);

        vec tanh_addone = vec_op_masked("+", tanh, 1.0f, all_mask);
        vec half_addone = vec_op_masked("*", tanh_addone, 0.5f, all_mask);
        vec result = vec_op_masked("*", half_addone, v, all_mask);

        vector_store(result, 0, row, WIDTH_M1, 0);
        row = row + 1;
    }

    scpad_store(sp, OUT_GMEM, sdma_ctl);

    // asm("halt");
    atalla_halt();
    return 0;
}