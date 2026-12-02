       .section data
       .section data
       .section code
       global main
       type main func
       ; packetization: {"instructions_before_packetization": 141, "nop_packets": 129, "packets": 255}
       .align 5
 main:
       addi_s x2, x2, -16
       nop
       nop
       nop
       sw_s x1, 4(x2)
       lui_s x32, 15625
       nop
       nop
       sw_s x8, 0(x2)
       addi_s x32, x32, 0
       nop
       nop
       addi_s x8, x2, 8
       nop
       nop
       nop
       addi_s x33, x32, 0
       nop
       nop
       nop
       addi_s x2, x2, -16
       nop
       nop
       nop
 main_block0:
       addi_s x9, x0, 60
       nop
       nop
       nop
       lw_s x12, 0(x9)
       lui_s x10, 1040384
       nop
       nop
       addi_s x10, x10, 31
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_ld x9, x12, x10
       addi_s x13, x0, 15
       nop
       nop
       vreg_ld v1, x0, x0, 31, 0
       addi_s x9, x0, 1
       mv_stm m1, x13
       nop
       vreg_ld v7, x0, x9, 31, 0
       addi_s x13, x0, 15
       nop
       nop
       addi_s x9, x0, 2
       nop
       nop
       nop
       vreg_ld v6, x0, x9, 31, 0
       nop
       nop
       nop
       addi_s x9, x0, 3
       nop
       nop
       nop
       vreg_ld v4, x0, x9, 31, 0
       nop
       nop
       nop
       addi_s x9, x0, 24
       nop
       nop
       nop
       lw_s x11, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 24
       nop
       nop
       nop
       lw_s x10, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 20
       nop
       nop
       nop
       lw_s x9, 0(x9)
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       rsum_vi v5, v1, 64, m1
       nop
       nop
       nop
       mv_stm m1, x13
       nop
       nop
       nop
       rsum_vi v2, v7, 64, m1
       addi_s x13, x0, 15
       nop
       nop
       mv_stm m1, x13
       nop
       nop
       nop
       addi_s x13, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v5, v5, v2, m1
       nop
       nop
       nop
       mv_stm m1, x13
       nop
       nop
       nop
       rsum_vi v2, v6, 64, m1
       addi_s x13, x0, 15
       nop
       nop
       mv_stm m1, x13
       nop
       nop
       nop
       rsum_vi v3, v4, 64, m1
       addi_s x13, x0, 15
       nop
       nop
       mv_stm m1, x13
       nop
       nop
       nop
       addi_s x13, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v2, v2, v3, m1
       nop
       nop
       nop
       mv_stm m1, x13
       nop
       nop
       nop
       addi_s x13, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v5, v5, v2, m1
       nop
       nop
       nop
       mv_stm m1, x13
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vs v5, v5, x11, m1
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       sub_vv v1, v1, v5, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v2, v1, v0, m0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vv v2, v1, v1, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       rsum_vi v2, v2, 64, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       sub_vv v7, v7, v5, m1
       addi_s x11, x0, 15
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v3, v7, v0, m0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vv v3, v7, v7, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       rsum_vi v3, v3, 64, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v2, v2, v3, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       sub_vv v6, v6, v5, m1
       addi_s x11, x0, 15
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v3, v6, v0, m0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vv v3, v6, v6, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       rsum_vi v3, v3, 64, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       sub_vv v4, v4, v5, m1
       addi_s x11, x0, 15
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v5, v4, v0, m0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vv v5, v4, v4, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       rsum_vi v5, v5, 64, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v3, v3, v5, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v2, v2, v3, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       lui_s x11, 127
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vs v2, v2, x10, m1
       nop
       nop
       nop
       addi_s x10, x0, 15
       nop
       nop
       nop
       mv_stm m1, x10
       nop
       nop
       nop
       addi_s x10, x0, 15
       nop
       nop
       nop
       add_vs v2, v2, x9, m1
       nop
       nop
       nop
       mv_stm m1, x10
       nop
       nop
       nop
       addi_s x10, x0, 15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vmov_vts x9, v2, 0
       nop
       nop
       nop
       sqrt_bf x9, x9, x0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       rcp_bf x9, x9, x0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_bf x9, x9, x11
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vs v1, v1, x9, m1
       nop
       nop
       nop
       mv_stm m1, x10
       nop
       nop
       nop
       addi_s x10, x0, 1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_st v1, x0, x0, 31, 0
       nop
       nop
       nop
       mul_vs v1, v7, x9, m1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_st v1, x0, x10, 31, 0
       nop
       nop
       nop
       addi_s x10, x0, 15
       nop
       nop
       nop
       mv_stm m1, x10
       nop
       nop
       nop
       mul_vs v1, v6, x9, m1
       addi_s x10, x0, 2
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_st v1, x0, x10, 31, 0
       nop
       nop
       nop
       addi_s x10, x0, 15
       nop
       nop
       nop
       mv_stm m1, x10
       nop
       nop
       nop
       mul_vs v1, v4, x9, m1
       lui_s x10, 1040384
       nop
       nop
       addi_s x9, x0, 3
       nop
       nop
       nop
       addi_s x10, x10, 31
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_st v1, x0, x9, 31, 0
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_st x9, x12, x10
       nop
       nop
       nop
       halt
       nop
       nop
       nop
       addi_s x10, x0, 0
       nop
       nop
       nop
 main_epilog:
       addi_s x2, x2, 16
       nop
       nop
       nop
       lw_s x1, 4(x2)
       nop
       nop
       nop
       lw_s x8, 0(x2)
       nop
       nop
       nop
       addi_s x2, x2, 16
       nop
       nop
       nop
       jalr x0,x1, 0
       nop
       nop
       nop
       .section data
       .section code
