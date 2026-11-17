void fetch_weight_tile(int sp_s, int w_addr, int sdma_ctl_w) {
    scpad_load(sp_s, w_addr, sdma_ctl_w);
}

void push_weights(int sp_s, int tile_sz) {
    int wi = 0;
    while (wi < tile_sz) {
        vec w0 = vector_load(sp_s, wi, 31, 1);
        load_weights(w0);
        int wi1 = wi + 1;
        vec w1 = vector_load(sp_s, wi1, 31, 1);
        load_weights(w1);
        wi = wi + 2;
    }
}

int main() {
    int* cfg = (int*)60;
    int A_GMEM = *(cfg + 0);
    int W_GMEM = *(cfg + 1);
    int C_GMEM = *(cfg + 2);
    int gM = *(cfg + 3);
    int gN = *(cfg + 4);
    int gK = *(cfg + 5);
    int M_tiles = *(cfg + 6);
    int N_tiles = *(cfg + 7);
    int K_tiles = *(cfg + 8);
    int tile_sz = *(cfg + 9);

    int all_mask = -1;
    int sp_c = 0;
    int sp_w = 0;
    int sp_a = 0;
    int k_step = tile_sz * 2;
    int n_step = tile_sz * gK * 2;
    int total_steps = M_tiles * N_tiles * K_tiles;
    int sdma_ctl_a = 3220176959;
    int sdma_ctl_w = 2146435135;
    int sdma_ctl_c = 1072693311;

    int w_base = W_GMEM;
    int w_addr = W_GMEM;
    fetch_weight_tile(sp_w, w_addr, sdma_ctl_w);
    int step = 0;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int c_off = mi * tile_sz * gN + ni * tile_sz;
            int c_byte = c_off * 2;
            int c_addr = C_GMEM + c_byte;
            scpad_load(sp_c, c_addr, sdma_ctl_c);

            int a_off = mi * tile_sz * gK;
            int a_byte = a_off * 2;
            int a_addr = A_GMEM + a_byte;

            int ki = 0;
            while (ki < K_tiles) {
                scpad_load(sp_a, a_addr, sdma_ctl_a);
                push_weights(sp_w, tile_sz);
                step = step + 1;
                if (step < total_steps) {
                    int kn = ki + 1;
                    if (kn < K_tiles) {
                        w_addr = w_addr + k_step;
                    } else {
                        int nn = ni + 1;
                        if (nn < N_tiles) {
                            w_base = w_base + n_step;
                        } else {
                            w_base = W_GMEM;
                        }
                        w_addr = w_base;
                    }
                    fetch_weight_tile(sp_w, w_addr, sdma_ctl_w);
                }

                int ri = 0;
                while (ri < 32) {
                    vec a_row = vector_load(sp_a, ri, 31, 2);
                    vec c_row = vector_load(sp_c, ri, 31, 0);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 31, 0);
                    ri = ri + 1;
                }

                ki = ki + 1;
                a_addr = a_addr + k_step;
            }

            scpad_store(sp_c, c_addr, sdma_ctl_c);
            ni = ni + 1;
        }
        mi = mi + 1;
    }

    atalla_halt();
    return 0;
}
