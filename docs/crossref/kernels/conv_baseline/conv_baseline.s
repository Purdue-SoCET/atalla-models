       .section data
       .section data
       .section code
       global main
       type main func
       ; packetization: {"instructions_before_packetization": 58, "nop_packets": 74, "packets": 125}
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
       addi_s x10, x0, 72
       nop
       nop
       addi_s x9, x0, 64
       nop
       nop
       nop
       lw_s x13, 0(x9)
       lui_s x15, 999424
       nop
       nop
       addi_s x9, x0, 68
       nop
       nop
       nop
       lw_s x9, 0(x9)
       addi_s x15, x15, 26
       nop
       nop
       lw_s x12, 0(x10)
       nop
       nop
       nop
       addi_s x10, x0, 76
       nop
       nop
       nop
       lw_s x11, 0(x10)
       nop
       nop
       nop
       addi_s x10, x0, 80
       nop
       nop
       nop
       lw_s x10, 0(x10)
       nop
       nop
       nop
       scpad_ld x13, x14, x15
       nop
       nop
       nop
       lui_s x14, 15228928
       nop
       nop
       nop
       addi_s x14, x14, 3
       nop
       nop
       nop
       scpad_ld x12, x9, x14
       nop
       nop
       nop
       addi_s x9, x0, 4
       nop
       nop
       nop
 main_block2:
       ble_s x9, x0, main_block4
       nop
       nop
       nop
 main_block3:
       subi_s x9, x9, 1
       nop
       nop
       nop
       vreg_ld v1, x12, x9, 26, 1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       lw_vi v0, v1, 0, m0
       nop
       nop
       nop
       jal x0, main_block2
       nop
       nop
       nop
 main_block4:
       lui_s x9, 9199616
       nop
       nop
       nop
       addi_s x9, x9, 3
       nop
       nop
       nop
       scpad_ld x10, x11, x9
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
 main_block5:
       addi_s x12, x0, 4
       nop
       nop
       nop
       bge_s x9, x12, main_block7
       nop
       nop
       nop
 main_block6:
       vreg_ld v2, x13, x9, 26, 0
       lui_s x12, 8191
       nop
       nop
       addi_s x12, x12, 127
       vreg_ld v1, x10, x9, 3, 1
       nop
       nop
       mv_stm m1, x12
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       gemm_vv v2, v2, v0, m1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_vv v1, v2, v1, m1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       vreg_st v1, x10, x9, 3, 1
       nop
       nop
       nop
       addi_s x9, x9, 1
       nop
       nop
       nop
       jal x0, main_block5
       nop
       nop
       nop
 main_block7:
       lui_s x9, 9199616
       nop
       nop
       nop
       addi_s x9, x9, 3
       nop
       nop
       nop
       scpad_st x10, x11, x9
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
