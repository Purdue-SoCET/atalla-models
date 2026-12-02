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

void kernel_matmul_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)6332;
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
    int* cfg = (int*)6332;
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
    int sdma_ctl_c = 1106247711;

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
    int* cfg_ptr = (int*)12668;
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
    int tile_bytes = 64;
    int sdma_ctl_sp0 = 32505887;
    int sdma_ctl_sp1 = 1106247711;

    int tile = 0;
    while (tile < 1) {
        /* Scratchpad id 0 (matches validated add_4x32.c — variable ``sp`` confused regalloc in multi-tile). */
        scpad_load(0, A_GMEM, sdma_ctl_sp0);
        scpad_load(0, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 1) {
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

int kernel_relu() {
   int* cfg_ptr = (int*)33212;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 64;
    int sdma_ctl = 32505887;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 1) {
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
    int* cfg_tbl = (int*)47676;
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
    int* cfg = (int*)47676;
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
    int sdma_ctl_c = 1106247711;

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
    int* cfg_ptr = (int*)54012;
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
    int tile_bytes = 64;
    int sdma_ctl_sp0 = 32505887;
    int sdma_ctl_sp1 = 1106247711;

    int tile = 0;
    while (tile < 1) {
        /* Scratchpad id 0 (matches validated add_4x32.c — variable ``sp`` confused regalloc in multi-tile). */
        scpad_load(0, A_GMEM, sdma_ctl_sp0);
        scpad_load(0, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 1) {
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

int kernel_relu_1() {
   int* cfg_ptr = (int*)74556;
    int IN_GMEM = *(cfg_ptr + 0);
    int OUT_GMEM = *(cfg_ptr + 1);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* Register operand: `reg + 2048` would select addi_s whose signed
     * 12-bit immediate wraps to -2048 (see kernels/add.py). */
    int tile_bytes = 64;
    int sdma_ctl = 32505887;

    vec zero_vec = vector_load(sp, 0, 31, 0);
    zero_vec = vec_op_masked("*", zero_vec, 0.0, all_mask);

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, IN_GMEM, sdma_ctl);

        int row = 0;
        while (row < 1) {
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

int kernel_mul() {
    int* cfg = (int*)86908;
    int A_GMEM = *(cfg + 0);
    int B_GMEM = *(cfg + 1);
    int C_GMEM = *(cfg + 2);

    int sp = 0;
    int all_mask = -1;
    int ncols = 1;
    /* tile_bytes must be a register operand: the compiler selects
     * addi_s for `reg + const` when const < 4096, but the immediate is a
     * signed 12-bit field, so `+ 2048` wraps to -2048 (ptr walks backwards
     * and the 2nd tile store clobbers the scalar stack). A local int is
     * materialised with lui_s/addi_s and then added with add_s. */
    int tile_bytes = 64;
    int sdma_ctl_sp0 = 32505887;
    int sdma_ctl_sp1 = 1106247711;

    int tile = 0;
    while (tile < 1) {
        scpad_load(sp, A_GMEM, sdma_ctl_sp0);
        scpad_load(sp, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 1) {
            vec a = vector_load(sp, row, 31, 0);
            vec b = vector_load(sp, row, 31, 1);
            vec c = vec_op_masked("*", a, b, all_mask);
            vector_store(c, sp, row, 31, 0);
            row = row + 1;
        }

        scpad_store(sp, C_GMEM, sdma_ctl_sp0);
        A_GMEM = A_GMEM + tile_bytes;
        B_GMEM = B_GMEM + tile_bytes;
        C_GMEM = C_GMEM + tile_bytes;
        tile = tile + 1;
    }

    
    return 0;
}

int kernel_add_2() {
    int* cfg_ptr = (int*)107452;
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
    int tile_bytes = 64;
    int sdma_ctl_sp0 = 32505887;
    int sdma_ctl_sp1 = 1106247711;

    int tile = 0;
    while (tile < 1) {
        /* Scratchpad id 0 (matches validated add_4x32.c — variable ``sp`` confused regalloc in multi-tile). */
        scpad_load(0, A_GMEM, sdma_ctl_sp0);
        scpad_load(0, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 1) {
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

void kernel_matmul_2_load_weight_tile(int sp_w, int w_addr, int sdma_ctl_w) {
    int* cfg_tbl = (int*)132092;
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

int kernel_matmul_2() {
    int* cfg = (int*)132092;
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
    int sdma_ctl_c = 1106247711;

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

int kernel_add_3() {
    int* cfg_ptr = (int*)138492;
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
    int tile_bytes = 64;
    int sdma_ctl_sp0 = 32505887;
    int sdma_ctl_sp1 = 1106247711;

    int tile = 0;
    while (tile < 1) {
        /* Scratchpad id 0 (matches validated add_4x32.c — variable ``sp`` confused regalloc in multi-tile). */
        scpad_load(0, A_GMEM, sdma_ctl_sp0);
        scpad_load(0, B_GMEM, sdma_ctl_sp1);

        int row = 0;
        while (row < 1) {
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

int main() {
    /* matmul: matmul, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(4096 + 2 * (i), 10368 + 2 * ((i / 32) * 32 + i % 32));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(4160 + 2 * (i), 10432 + 2 * ((i % 32) * 32 + i / 32));
        i = i + 1;
      }
    }
    kernel_matmul();
    /* add: add, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(12480 + 2 * (((i / 1) % 32) * 1), 16704 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(6208 + 2 * (((i / 1) % 32) * 1), 24896 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_add();
    /* relu: relu, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(33088 + 2 * (((i / 1) % 32) * 1), 37248 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu();
    /* matmul_1: matmul, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(45440 + 2 * (i), 51712 + 2 * ((i / 32) * 32 + i % 32));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(45504 + 2 * (i), 51776 + 2 * ((i % 32) * 32 + i / 32));
        i = i + 1;
      }
    }
    kernel_matmul_1();
    /* add_1: add, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(53824 + 2 * (((i / 1) % 32) * 1), 58048 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(47552 + 2 * (((i / 1) % 32) * 1), 66240 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_add_1();
    /* relu_1: relu, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(74432 + 2 * (((i / 1) % 32) * 1), 78592 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_relu_1();
    /* mul: mul, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(45440 + 2 * (((i / 1) % 32) * 1), 99136 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_mul();
    /* add_2: add, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(86784 + 2 * (((i / 1) % 32) * 1), 111488 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(107328 + 2 * (((i / 1) % 32) * 1), 119680 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_add_2();
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(127936 + 2 * (((i / 32) % 32) * 1 + ((i / 1) % 32) * 32), 129984 + 2 * (i));
        i = i + 1;
      }
    }
    /* matmul_2: matmul, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(127872 + 2 * (i), 136128 + 2 * ((i / 32) * 32 + i % 32));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 1024) {
        schedule_copy_bf16(129984 + 2 * (i), 136192 + 2 * ((i % 32) * 32 + i / 32));
        i = i + 1;
      }
    }
    kernel_matmul_2();
    /* add_3: add, output (1, 32) */
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(138240 + 2 * (((i / 1) % 32) * 1), 142528 + 2 * (i));
        i = i + 1;
      }
    }
    { int i = 0;
      while (i < 32) {
        schedule_copy_bf16(138368 + 2 * (((i / 1) % 32) * 1), 150720 + 2 * (i));
        i = i + 1;
      }
    }
    kernel_add_3();
    asm("halt");
    return 0;
}
