       .section data
       .section data
       .section code
       global main
       type main func
       ; packetization: {"instructions_before_packetization": 88, "nop_packets": 83, "packets": 158}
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
       lw_s x14, 0(x9)
       addi_s x10, x0, 255
       nop
       nop
       addi_s x9, x0, 64
       mv_stm m1, x10
       nop
       nop
       lw_s x13, 0(x9)
       nop
       nop
       nop
       vreg_ld v2, x0, x0, 7, 0
       addi_s x9, x0, 0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vs v2, v2, x0, m1
       nop
       nop
       nop
 main_block2:
       addi_s x10, x0, 1
       nop
       nop
       nop
       bge_s x9, x10, main_block4
       nop
       nop
       nop
 main_block3:
       muli_s x10, x9, 128
       lui_s x11, 1892352
       nop
       nop
       addi_s x11, x11, 7
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x12, x14, x10
       nop
       nop
       nop
       addi_s x10, x0, 0
       nop
       nop
       nop
       scpad_ld x10, x12, x11
       nop
       nop
       nop
       muli_s x11, x9, 32
       addi_s x10, x0, 0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x12, x13, x11
       nop
       nop
       nop
       jal x0, main_block5
       nop
       nop
       nop
 main_block4:
       halt
       nop
       nop
       nop
       addi_s x10, x0, 0
       nop
       nop
       nop
       jal x0, main_epilog
       nop
       nop
       nop
 main_block5:
       addi_s x11, x0, 4
       nop
       nop
       nop
       bge_s x10, x11, main_block7
       nop
       nop
       nop
 main_block6:
       muli_s x11, x10, 2
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_ld v1, x0, x11, 7, 0
       nop
       nop
       nop
       addi_s x11, x11, 1
       nop
       nop
       nop
       vreg_ld v3, x0, x11, 7, 0
       nop
       nop
       nop
       addi_s x11, x0, 255
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mgt_mvv m1, v3, v1, m1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v1, v2, v3, m1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_st v1, x0, x10, 7, 0
       nop
       nop
       nop
       addi_s x10, x10, 1
       nop
       nop
       nop
       jal x0, main_block5
       nop
       nop
       nop
 main_block7:
       addi_s x10, x0, 0
       nop
       nop
       nop
 main_block8:
       addi_s x11, x0, 4
       nop
       nop
       nop
       bge_s x10, x11, main_block10
       nop
       nop
       nop
 main_block9:
       vreg_ld v1, x0, x10, 7, 0
       addi_s x11, x0, 192
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 8
       nop
       nop
       nop
       mv_stm m4, x11
       nop
       nop
       nop
       addi_s x11, x0, 48
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       rmax_vi v6, v1, 64, m1
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 4
       rmax_vi v5, v1, 64, m1
       nop
       nop
       mv_stm m3, x11
       nop
       nop
       nop
       addi_s x11, x0, 12
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       addi_s x11, x0, 2
       rmax_vi v4, v1, 64, m1
       nop
       nop
       mv_stm m2, x11
       nop
       nop
       nop
       addi_s x11, x0, 3
       nop
       nop
       nop
       mv_stm m1, x11
       nop
       nop
       nop
       rmax_vi v3, v1, 64, m1
       addi_s x11, x0, 1
       nop
       nop
       add_vv v1, v2, v0, m0
       mv_stm m1, x11
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v1, v2, v3, m1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v1, v2, v4, m2
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v1, v2, v5, m3
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v1, v2, v6, m4
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_st v1, x0, x10, 3, 0
       nop
       nop
       nop
       addi_s x10, x10, 1
       nop
       nop
       nop
       jal x0, main_block8
       nop
       nop
       nop
 main_block10:
       lui_s x11, 811008
       nop
       nop
       nop
       addi_s x11, x11, 3
       nop
       nop
       nop
       addi_s x10, x0, 0
       nop
       nop
       nop
       scpad_st x10, x12, x11
       addi_s x9, x9, 1
       nop
       nop
       jal x0, main_block2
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
