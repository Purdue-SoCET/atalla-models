/* Generated AtallaC: device kernels connected in graph order.
 * Load dram.bin before entry at main(); see schedule.json for I/O. */

void schedule_copy_bf16(int src, int dst) {
    int ctl = 0;
    scpad_load(0, src, ctl);
    scpad_store(0, dst, ctl);
}
void schedule_bf16_to_f32(int src, int dst) {
    int aligned = src & -4;
    int word = *(int*)aligned;
    int bits = (word >> ((src & 2) * 8)) & 65535;
    *(int*)dst = bits << 16;
}
void schedule_f32_to_bf16(int src, int dst) {
    int bits = *(int*)src;
    int rounded = bits + 32767 + ((bits >> 16) & 1);
    int half = (rounded >> 16) & 65535;
    int aligned = dst & -4;
    int word = *(int*)aligned;
    int shift = (dst & 2) * 8;
    int mask = 65535 << shift;
    *(int*)aligned = (word & ~mask) | (half << shift);
}
void schedule_copy_f32(int src, int dst) {
    *(int*)dst = *(int*)src;
}
void schedule_max_bf16(int lhs, int rhs, int dst) {
    int ctl0 = 0;
    int ctl1;
    asm("li_s %0, 1073741824" : "=r"(ctl1));
    scpad_load(0, lhs, ctl0);
    scpad_load(0, rhs, ctl1);
    vec a = vector_load(0, 0, 0, 0);
    vec b = vector_load(0, 0, 0, 1);
    int greater = make_mask(">", b, a, 1);
    /* Only lane zero contains a scalar candidate; ignore other mask bits. */
    if ((greater & 1) != 0) {
        scpad_store(0, dst, ctl1);
    } else {
        scpad_store(0, dst, ctl0);
    }
}

void kernel_conv2d_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)10428;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 1;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 26, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 26, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_conv2d() {
    int* cfg = (int*)10428;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 1067450399;
    int sdma_ctl_w = 1101004831;
    int sdma_ctl_c = 2113929216;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_conv2d_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 32) {
                    vec a_row = vector_load(sp_a, ri, 26, 0);
                    vec c_row = vector_load(sp_c, ri, 0, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 0, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_relu() {
   int* cfg_ptr = (int*)96508;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 2048;
    int sdma_ctl = 1072693279;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 32) {
            vec v = vector_load(sp, row, 31, 0);

            int m_neg = make_mask("<", v, zero_vec, all_mask);
            vec result = vec_op_masked("*", v, 0.0, m_neg);

            vector_store(result, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, OUT_GMEM, sdma_ctl);
        IN_GMEM = IN_GMEM + tile_bytes;
        OUT_GMEM = OUT_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

int kernel_pool() {
    int* cfg = (int*)110844;
    int IN_BASE = *(cfg + 0);
    int OUT_BASE = *(cfg + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    int sdma_in = 1072693279;
    int sdma_out = 535822367;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int ch = 0;
    while (ch < 1) {
        int in_ptr = IN_BASE + (ch << 11);
        int out_ptr = OUT_BASE + ch * 1024;
        scpad_load(sp, in_ptr, sdma_in);

        int oh = 0;
        while (oh < 16) {
            int in_row = oh * 2;
            vec best = vector_load(sp, in_row, 31, 0);
            int r1 = in_row + 1;
            vec v1 = vector_load(sp, r1, 31, 0);
            int gt1 = make_mask(">", v1, best, all_mask);
            best = vec_op_masked("+", zero_vec, v1, gt1);
            vector_store(best, sp, oh, 31, 0);
            oh = oh + 1;
        }

        scpad_store(sp, out_ptr, sdma_out);
        ch = ch + 1;
    }

    
    return 0;
}

void kernel_conv2d_1_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)124796;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 1;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 8, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 8, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_conv2d_1() {
    int* cfg = (int*)124796;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 1048576031;
    int sdma_ctl_w = 1082130463;
    int sdma_ctl_c = 2113929216;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_conv2d_1_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 32) {
                    vec a_row = vector_load(sp_a, ri, 8, 0);
                    vec c_row = vector_load(sp_c, ri, 0, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 0, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_relu_1() {
   int* cfg_ptr = (int*)158652;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 512;
    int sdma_ctl = 267386911;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 8) {
            vec v = vector_load(sp, row, 31, 0);

            int m_neg = make_mask("<", v, zero_vec, all_mask);
            vec result = vec_op_masked("*", v, 0.0, m_neg);

            vector_store(result, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, OUT_GMEM, sdma_ctl);
        IN_GMEM = IN_GMEM + tile_bytes;
        OUT_GMEM = OUT_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

int kernel_pool_1() {
    int* cfg = (int*)171452;
    int IN_BASE = *(cfg + 0);
    int OUT_BASE = *(cfg + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    int sdma_in = 519045135;
    int sdma_out = 250609679;

    vec zero_vec = vector_load(sp, 0, 15, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int ch = 0;
    while (ch < 1) {
        int in_ptr = IN_BASE + ch * 512;
        int out_ptr = OUT_BASE + ch * 256;
        scpad_load(sp, in_ptr, sdma_in);

        int oh = 0;
        while (oh < 8) {
            int in_row = oh * 2;
            vec best = vector_load(sp, in_row, 15, 0);
            int r1 = in_row + 1;
            vec v1 = vector_load(sp, r1, 15, 0);
            int gt1 = make_mask(">", v1, best, all_mask);
            best = vec_op_masked("+", zero_vec, v1, gt1);
            vector_store(best, sp, oh, 15, 0);
            oh = oh + 1;
        }

        scpad_store(sp, out_ptr, sdma_out);
        ch = ch + 1;
    }

    
    return 0;
}

void kernel_conv2d_2_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)184252;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 3;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 8, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 8, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_conv2d_2() {
    int* cfg = (int*)184252;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 1048576031;
    int sdma_ctl_w = 1149239327;
    int sdma_ctl_c = 2116026370;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_conv2d_2_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 32) {
                    vec a_row = vector_load(sp_a, ri, 8, 0);
                    vec c_row = vector_load(sp_c, ri, 2, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 2, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_relu_2() {
   int* cfg_ptr = (int*)205564;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 384;
    int sdma_ctl = 200278047;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 6) {
            vec v = vector_load(sp, row, 31, 0);

            int m_neg = make_mask("<", v, zero_vec, all_mask);
            vec result = vec_op_masked("*", v, 0.0, m_neg);

            vector_store(result, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, OUT_GMEM, sdma_ctl);
        IN_GMEM = IN_GMEM + tile_bytes;
        OUT_GMEM = OUT_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

void kernel_conv2d_3_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)218428;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 2;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 26, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 26, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_conv2d_3() {
    int* cfg = (int*)218428;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 1067450399;
    int sdma_ctl_w = 1134559263;
    int sdma_ctl_c = 2114977793;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_conv2d_3_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 32) {
                    vec a_row = vector_load(sp_a, ri, 26, 0);
                    vec c_row = vector_load(sp_c, ri, 1, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 1, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_relu_3() {
   int* cfg_ptr = (int*)239484;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 256;
    int sdma_ctl = 133169183;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 4) {
            vec v = vector_load(sp, row, 31, 0);

            int m_neg = make_mask("<", v, zero_vec, all_mask);
            vec result = vec_op_masked("*", v, 0.0, m_neg);

            vector_store(result, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, OUT_GMEM, sdma_ctl);
        IN_GMEM = IN_GMEM + tile_bytes;
        OUT_GMEM = OUT_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

void kernel_conv2d_4_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)252220;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 2;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 17, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 17, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_conv2d_4() {
    int* cfg = (int*)252220;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 1058013215;
    int sdma_ctl_w = 1125122079;
    int sdma_ctl_c = 2114977793;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_conv2d_4_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 32) {
                    vec a_row = vector_load(sp_a, ri, 17, 0);
                    vec c_row = vector_load(sp_c, ri, 1, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 1, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_relu_4() {
   int* cfg_ptr = (int*)273276;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 256;
    int sdma_ctl = 133169183;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 4) {
            vec v = vector_load(sp, row, 31, 0);

            int m_neg = make_mask("<", v, zero_vec, all_mask);
            vec result = vec_op_masked("*", v, 0.0, m_neg);

            vector_store(result, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, OUT_GMEM, sdma_ctl);
        IN_GMEM = IN_GMEM + tile_bytes;
        OUT_GMEM = OUT_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

int kernel_pool_2() {
    int* cfg = (int*)285820;
    int IN_BASE = *(cfg + 0);
    int OUT_BASE = *(cfg + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    int sdma_in = 242221063;
    int sdma_out = 108003335;

    vec zero_vec = vector_load(sp, 0, 7, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int ch = 0;
    while (ch < 2) {
        int in_ptr = IN_BASE + ch * 128;
        int out_ptr = OUT_BASE + ch * 64;
        scpad_load(sp, in_ptr, sdma_in);

        int oh = 0;
        while (oh < 4) {
            int in_row = oh * 2;
            vec best = vector_load(sp, in_row, 7, 0);
            int r1 = in_row + 1;
            vec v1 = vector_load(sp, r1, 7, 0);
            int gt1 = make_mask(">", v1, best, all_mask);
            best = vec_op_masked("+", zero_vec, v1, gt1);
            vector_store(best, sp, oh, 7, 0);
            oh = oh + 1;
        }

        scpad_store(sp, out_ptr, sdma_out);
        ch = ch + 1;
    }

    
    return 0;
}

void kernel_matmul_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)303420;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 32;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 31, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 31, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_matmul() {
    int* cfg = (int*)303420;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 32505887;
    int sdma_ctl_w = 2146435103;
    int sdma_ctl_c = 1106247743;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_matmul_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 1) {
                    vec a_row = vector_load(sp_a, ri, 31, 0);
                    vec c_row = vector_load(sp_c, ri, 31, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 31, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_add() {
    int* cfg_ptr = (int*)312124;
    int A_GMEM = *(cfg_ptr + 0);
    int B_GMEM = *(cfg_ptr + 1);
    int C_GMEM = *(cfg_ptr + 2);

    int all_mask = -1;
    int ncols = 1;
    /* tile_bytes must be a register operand: the compiler selects
     * addi_s for `reg + const` when const < 4096, but the immediate is a
     * signed 12-bit field, so `+ 2048` wraps to -2048 (ptr walks backwards
     * and the 2nd tile store clobbers the scalar stack). A local int is
     * materialised with lui_s/addi_s and then added with add_s. */
    int tile_bytes = 128;
    int sdma_ctl_sp0 = 66060319;
    int sdma_ctl_sp1 = 1139802143;

    int tile = 0;
    while (tile < 1) {
        /* Scratchpad id 0 (matches validated add_4x32.c — variable ``sp`` confused regalloc in multi-tile). */
        scpad_load(0, A_GMEM, sdma_ctl_sp0);
        scpad_load(0, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 2) {
            vec a = vector_load(0, row, 31, 0);
            vec b = vector_load(0, row, 31, 1);
            vec c = vec_op_masked("+", a, b, all_mask);
            vector_store(c, 0, row, 31, 0);
            row = row + 1;
        }

        scpad_store(0, C_GMEM, sdma_ctl_sp0);
        A_GMEM = A_GMEM + tile_bytes;
        B_GMEM = B_GMEM + tile_bytes;
        C_GMEM = C_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

int kernel_relu_5() {
   int* cfg_ptr = (int*)332732;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 128;
    int sdma_ctl = 66060319;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 2) {
            vec v = vector_load(sp, row, 31, 0);

            int m_neg = make_mask("<", v, zero_vec, all_mask);
            vec result = vec_op_masked("*", v, 0.0, m_neg);

            vector_store(result, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, OUT_GMEM, sdma_ctl);
        IN_GMEM = IN_GMEM + tile_bytes;
        OUT_GMEM = OUT_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

void kernel_matmul_1_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)351548;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 32;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 31, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 31, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_matmul_1() {
    int* cfg = (int*)351548;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 32505919;
    int sdma_ctl_w = 2146435135;
    int sdma_ctl_c = 1106247743;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_matmul_1_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 1) {
                    vec a_row = vector_load(sp_a, ri, 31, 0);
                    vec c_row = vector_load(sp_c, ri, 31, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 31, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_add_1() {
    int* cfg_ptr = (int*)364412;
    int A_GMEM = *(cfg_ptr + 0);
    int B_GMEM = *(cfg_ptr + 1);
    int C_GMEM = *(cfg_ptr + 2);

    int all_mask = -1;
    int ncols = 1;
    /* tile_bytes must be a register operand: the compiler selects
     * addi_s for `reg + const` when const < 4096, but the immediate is a
     * signed 12-bit field, so `+ 2048` wraps to -2048 (ptr walks backwards
     * and the 2nd tile store clobbers the scalar stack). A local int is
     * materialised with lui_s/addi_s and then added with add_s. */
    int tile_bytes = 128;
    int sdma_ctl_sp0 = 66060319;
    int sdma_ctl_sp1 = 1139802143;

    int tile = 0;
    while (tile < 1) {
        /* Scratchpad id 0 (matches validated add_4x32.c — variable ``sp`` confused regalloc in multi-tile). */
        scpad_load(0, A_GMEM, sdma_ctl_sp0);
        scpad_load(0, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 2) {
            vec a = vector_load(0, row, 31, 0);
            vec b = vector_load(0, row, 31, 1);
            vec c = vec_op_masked("+", a, b, all_mask);
            vector_store(c, 0, row, 31, 0);
            row = row + 1;
        }

        scpad_store(0, C_GMEM, sdma_ctl_sp0);
        A_GMEM = A_GMEM + tile_bytes;
        B_GMEM = B_GMEM + tile_bytes;
        C_GMEM = C_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

int kernel_relu_6() {
   int* cfg_ptr = (int*)385020;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 128;
    int sdma_ctl = 66060319;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 2) {
            vec v = vector_load(sp, row, 31, 0);

            int m_neg = make_mask("<", v, zero_vec, all_mask);
            vec result = vec_op_masked("*", v, 0.0, m_neg);

            vector_store(result, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, OUT_GMEM, sdma_ctl);
        IN_GMEM = IN_GMEM + tile_bytes;
        OUT_GMEM = OUT_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

void kernel_matmul_2_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)399100;
    int z_addr = *(cfg_tbl + 10);
    int tile_sz = *(cfg_tbl + 9);
    int sdma_ctl_z = 32505887;
    scpad_load(0, z_addr, sdma_ctl_z);
    vec zrow = vector_load(0, 0, 31, 0);
    scpad_load(sp_w, w_addr, sdma_ctl_w);
    int wn = 10;
    while (wn < tile_sz) {
        vector_store(zrow, sp_w, wn, 31, 1);
        wn = wn + 1;
    }
    int wc = 0;
    while (wc < tile_sz) {
        int wi = tile_sz - 1 - wc;
        vec wvec = vector_load(sp_w, wi, 31, 1);
        load_weights(wvec);
        wc = wc + 1;
    }
}

int kernel_matmul_2() {
    int* cfg = (int*)399100;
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
    int sp_a = 0;
    int sp_w = 0;
    int sp_c = 0;
    int sdma_ctl_a = 32505919;
    int sdma_ctl_w = 1408237631;
    int sdma_ctl_c = 1083179017;

    int mi = 0;
    while (mi < M_tiles) {
        int ni = 0;
        while (ni < N_tiles) {
            int ki = 0;
            while (ki < K_tiles) {
                int a_off = mi * tile_sz * gK + ki * tile_sz;
                int a_byte = a_off * 2;
                int a_addr = A_GMEM + a_byte;

                int w_off = ni * tile_sz * gK + ki * tile_sz;
                int w_byte = w_off * 2;
                int w_addr = W_GMEM + w_byte;

                kernel_matmul_2_load_weight_tile(sp_w, w_addr, sdma_ctl_w);

                scpad_load(sp_a, a_addr, sdma_ctl_a);

                int c_off = mi * tile_sz * gN + ni * tile_sz;
                int c_byte = c_off * 2;
                int c_addr = C_GMEM + c_byte;
                scpad_load(sp_c, c_addr, sdma_ctl_c);

                int ri = 0;
                while (ri < 1) {
                    vec a_row = vector_load(sp_a, ri, 31, 0);
                    vec c_row = vector_load(sp_c, ri, 9, 1);

                    vec result = gemm(a_row, c_row, all_mask);

                    vector_store(result, sp_c, ri, 9, 1);
                    ri = ri + 1;
                }

                scpad_store(sp_c, c_addr, sdma_ctl_c);
                ki = ki + 1;
            }

            ni = ni + 1;
        }
        mi = mi + 1;
    }

    
    return 0;
}

int kernel_add_2() {
    int* cfg_ptr = (int*)404796;
    int A_GMEM = *(cfg_ptr + 0);
    int B_GMEM = *(cfg_ptr + 1);
    int C_GMEM = *(cfg_ptr + 2);

    int all_mask = -1;
    int ncols = 1;
    /* tile_bytes must be a register operand: the compiler selects
     * addi_s for `reg + const` when const < 4096, but the immediate is a
     * signed 12-bit field, so `+ 2048` wraps to -2048 (ptr walks backwards
     * and the 2nd tile store clobbers the scalar stack). A local int is
     * materialised with lui_s/addi_s and then added with add_s. */
    int tile_bytes = 20;
    int sdma_ctl_sp0 = 9437193;
    int sdma_ctl_sp1 = 1083179017;

    int tile = 0;
    while (tile < 1) {
        /* Scratchpad id 0 (matches validated add_4x32.c — variable ``sp`` confused regalloc in multi-tile). */
        scpad_load(0, A_GMEM, sdma_ctl_sp0);
        scpad_load(0, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 1) {
            vec a = vector_load(0, row, 9, 0);
            vec b = vector_load(0, row, 9, 1);
            vec c = vec_op_masked("+", a, b, all_mask);
            vector_store(c, 0, row, 9, 0);
            row = row + 1;
        }

        scpad_store(0, C_GMEM, sdma_ctl_sp0);
        A_GMEM = A_GMEM + tile_bytes;
        B_GMEM = B_GMEM + tile_bytes;
        C_GMEM = C_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

int main() {
    /* conv2d: conv, output (1, 1, 32, 32) */
    { int i = 0;
      while (i < 27648) {
        int patch = i / 27;
        int lane = i % 27;
        int ih = (patch / 32) * 1 + lane / 9 - 1;
        int iw = (patch % 32) * 1 + (lane / 3) % 3 - 1;
        if (ih >= 0 && ih < 32 && iw >= 0 && iw < 32) {
          schedule_copy_bf16(4096 + 2 * ((lane % 3) * 1024 + ih * 32 + iw), 14464 + 2 * (patch * 32 + lane));
        }
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 27) {
        schedule_copy_bf16(10240 + 2 * ((i / 27) * 27 + ((i % 27) % 3) * 9 + (i % 27) / 3), 84096 + 2 * ((i / 27) * 32 + i % 27));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(10304 + 2 * (i % 1), 92288 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_conv2d();
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(92288 + 2 * ((i % 1024) * 1 + i / 1024), 94400 + 2 * (i));
        i = i + 1;
      }
    }
    /* relu: relu, output (1, 1, 32, 32) */
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(94400 + 2 * (((i / 32) % 32) * 32 + ((i / 1) % 32) * 1), 100544 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu();
    /* pool: maxpool, output (1, 1, 16, 16) */
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(108736 + 2 * (i), 114880 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_pool();
    { int i = 0;
      while (i < 256) {
        schedule_copy_bf16(123072 + 2 * ((i / 16) * 32 + (i % 16) * 2), 124096 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 256) {
        schedule_max_bf16(124096 + 2 * i, 123072 + 2 * ((i / 16) * 32 + (i % 16) * 2 + 1), 124096 + 2 * i);
        i = i + 1;
      }
    }
    /* conv2d_1: conv, output (1, 1, 16, 16) */
    { int i = 0;
      while (i < 2304) {
        int patch = i / 9;
        int lane = i % 9;
        int ih = (patch / 16) * 1 + lane / 3 - 1;
        int iw = (patch % 16) * 1 + (lane / 1) % 3 - 1;
        if (ih >= 0 && ih < 16 && iw >= 0 && iw < 16) {
          schedule_copy_bf16(124096 + 2 * ((lane % 1) * 256 + ih * 16 + iw), 128832 + 2 * (patch * 32 + lane));
        }
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 9) {
        schedule_copy_bf16(124608 + 2 * ((i / 9) * 9 + ((i % 9) % 1) * 9 + (i % 9) / 1), 149312 + 2 * ((i / 9) * 32 + i % 9));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 256) {
        schedule_copy_bf16(124672 + 2 * (i % 1), 157504 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_conv2d_1();
    { int i = 0;
      while (i < 256) {
        schedule_copy_bf16(157504 + 2 * ((i % 256) * 1 + i / 256), 158080 + 2 * (i));
        i = i + 1;
      }
    }
    /* relu_1: relu, output (1, 1, 16, 16) */
    { int i = 0;
      while (i < 256) {
        schedule_copy_bf16(158080 + 2 * (((i / 16) % 16) * 16 + ((i / 1) % 16) * 1), 162688 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu_1();
    /* pool_1: maxpool, output (1, 1, 8, 8) */
    { int i = 0;
      while (i < 256) {
        schedule_copy_bf16(170880 + 2 * (i), 175488 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_pool_1();
    { int i = 0;
      while (i < 64) {
        schedule_copy_bf16(183680 + 2 * ((i / 8) * 16 + (i % 8) * 2), 183936 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 64) {
        schedule_max_bf16(183936 + 2 * i, 183680 + 2 * ((i / 8) * 16 + (i % 8) * 2 + 1), 183936 + 2 * i);
        i = i + 1;
      }
    }
    /* conv2d_2: conv, output (1, 3, 8, 8) */
    { int i = 0;
      while (i < 576) {
        int patch = i / 9;
        int lane = i % 9;
        int ih = (patch / 8) * 1 + lane / 3 - 1;
        int iw = (patch % 8) * 1 + (lane / 1) % 3 - 1;
        if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
          schedule_copy_bf16(183936 + 2 * ((lane % 1) * 64 + ih * 8 + iw), 188288 + 2 * (patch * 32 + lane));
        }
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 27) {
        schedule_copy_bf16(184064 + 2 * ((i / 9) * 9 + ((i % 9) % 1) * 9 + (i % 9) / 1), 196480 + 2 * ((i / 9) * 32 + i % 9));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 192) {
        schedule_copy_bf16(184128 + 2 * (i % 3), 204672 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_conv2d_2();
    { int i = 0;
      while (i < 192) {
        schedule_copy_bf16(204672 + 2 * ((i % 64) * 3 + i / 64), 205120 + 2 * (i));
        i = i + 1;
      }
    }
    /* relu_2: relu, output (1, 3, 8, 8) */
    { int i = 0;
      while (i < 192) {
        schedule_copy_bf16(205120 + 2 * (((i / 64) % 3) * 64 + ((i / 8) % 8) * 8 + ((i / 1) % 8) * 1), 209600 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu_2();
    /* conv2d_3: conv, output (1, 2, 8, 8) */
    { int i = 0;
      while (i < 1728) {
        int patch = i / 27;
        int lane = i % 27;
        int ih = (patch / 8) * 1 + lane / 9 - 1;
        int iw = (patch % 8) * 1 + (lane / 3) % 3 - 1;
        if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
          schedule_copy_bf16(217792 + 2 * ((lane % 3) * 64 + ih * 8 + iw), 222464 + 2 * (patch * 32 + lane));
        }
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 54) {
        schedule_copy_bf16(218176 + 2 * ((i / 27) * 27 + ((i % 27) % 3) * 9 + (i % 27) / 3), 230656 + 2 * ((i / 27) * 32 + i % 27));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 128) {
        schedule_copy_bf16(218304 + 2 * (i % 2), 238848 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_conv2d_3();
    { int i = 0;
      while (i < 128) {
        schedule_copy_bf16(238848 + 2 * ((i % 64) * 2 + i / 64), 239168 + 2 * (i));
        i = i + 1;
      }
    }
    /* relu_3: relu, output (1, 2, 8, 8) */
    { int i = 0;
      while (i < 128) {
        schedule_copy_bf16(239168 + 2 * (((i / 64) % 2) * 64 + ((i / 8) % 8) * 8 + ((i / 1) % 8) * 1), 243520 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu_3();
    /* conv2d_4: conv, output (1, 2, 8, 8) */
    { int i = 0;
      while (i < 1152) {
        int patch = i / 18;
        int lane = i % 18;
        int ih = (patch / 8) * 1 + lane / 6 - 1;
        int iw = (patch % 8) * 1 + (lane / 2) % 3 - 1;
        if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
          schedule_copy_bf16(251712 + 2 * ((lane % 2) * 64 + ih * 8 + iw), 256256 + 2 * (patch * 32 + lane));
        }
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 36) {
        schedule_copy_bf16(251968 + 2 * ((i / 18) * 18 + ((i % 18) % 2) * 9 + (i % 18) / 2), 264448 + 2 * ((i / 18) * 32 + i % 18));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 128) {
        schedule_copy_bf16(252096 + 2 * (i % 2), 272640 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_conv2d_4();
    { int i = 0;
      while (i < 128) {
        schedule_copy_bf16(272640 + 2 * ((i % 64) * 2 + i / 64), 272960 + 2 * (i));
        i = i + 1;
      }
    }
    /* relu_4: relu, output (1, 2, 8, 8) */
    { int i = 0;
      while (i < 128) {
        schedule_copy_bf16(272960 + 2 * (((i / 64) % 2) * 64 + ((i / 8) % 8) * 8 + ((i / 1) % 8) * 1), 277312 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu_4();
    /* pool_2: maxpool, output (1, 2, 4, 4) */
    { int i = 0;
      while (i < 128) {
        schedule_copy_bf16(285504 + 2 * (i), 289856 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_pool_2();
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(298048 + 2 * ((i / 4) * 8 + (i % 4) * 2), 298176 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 32) {
        schedule_max_bf16(298176 + 2 * i, 298048 + 2 * ((i / 4) * 8 + (i % 4) * 2 + 1), 298176 + 2 * i);
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 1280) {
        schedule_copy_bf16(298240 + 2 * (((i / 40) % 32) * 1 + ((i / 1) % 40) * 32), 300800 + 2 * (i));
        i = i + 1;
      }
    }
    /* matmul: matmul, output (1, 40) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(298176 + 2 * (i), 307456 + 2 * ((i / 32) * 32 + i % 32));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 1280) {
        schedule_copy_bf16(300800 + 2 * (i), 307520 + 2 * ((i % 40) * 32 + i / 40));
        i = i + 1;
      }
    }
    kernel_matmul();
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(311616 + 2 * ((i / 40) * 64 + i % 40), 311808 + 2 * (i));
        i = i + 1;
      }
    }
    /* add: add, output (1, 40) */
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(311808 + 2 * (((i / 1) % 40) * 1), 316160 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(311936 + 2 * (((i / 1) % 40) * 1), 324352 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_add();
    /* relu_5: relu, output (1, 40) */
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(332544 + 2 * (((i / 1) % 40) * 1), 336768 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu_5();
    { int i = 0;
      while (i < 1600) {
        schedule_copy_bf16(345088 + 2 * (((i / 40) % 40) * 1 + ((i / 1) % 40) * 40), 348288 + 2 * (i));
        i = i + 1;
      }
    }
    /* matmul_1: matmul, output (1, 40) */
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(344960 + 2 * (i), 355584 + 2 * ((i / 40) * 64 + i % 40));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 1600) {
        schedule_copy_bf16(348288 + 2 * (i), 355712 + 2 * ((i % 40) * 64 + i / 40));
        i = i + 1;
      }
    }
    kernel_matmul_1();
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(363904 + 2 * ((i / 40) * 64 + i % 40), 364096 + 2 * (i));
        i = i + 1;
      }
    }
    /* add_1: add, output (1, 40) */
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(364096 + 2 * (((i / 1) % 40) * 1), 368448 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(364224 + 2 * (((i / 1) % 40) * 1), 376640 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_add_1();
    /* relu_6: relu, output (1, 40) */
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(384832 + 2 * (((i / 1) % 40) * 1), 389056 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu_6();
    { int i = 0;
      while (i < 400) {
        schedule_copy_bf16(397376 + 2 * (((i / 10) % 40) * 1 + ((i / 1) % 10) * 40), 398208 + 2 * (i));
        i = i + 1;
      }
    }
    /* matmul_2: matmul, output (1, 10) */
    { int i = 0;
      while (i < 40) {
        schedule_copy_bf16(397248 + 2 * (i), 403136 + 2 * ((i / 40) * 64 + i % 40));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 400) {
        schedule_copy_bf16(398208 + 2 * (i), 403264 + 2 * ((i % 10) * 64 + i / 10));
        i = i + 1;
      }
    }
    kernel_matmul_2();
    /* add_2: add, output (1, 10) */
    { int i = 0;
      while (i < 10) {
        schedule_copy_bf16(404544 + 2 * (((i / 1) % 10) * 1), 408832 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 10) {
        schedule_copy_bf16(404672 + 2 * (((i / 1) % 10) * 1), 417024 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_add_2();
    asm("halt");
    return 0;
}
