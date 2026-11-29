       .section data
       .section data
       .section code
       global main
       type main func
       ; packetization: {"instructions_before_packetization": 114, "nop_packets": 96, "packets": 198}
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
       lw_s x23, 0(x9)
       addi_s x13, x0, 1
       nop
       nop
       addi_s x9, x0, 64
       nop
       nop
       nop
       lw_s x22, 0(x9)
       addi_s x14, x0, 0
       nop
       nop
       addi_s x9, x0, 68
       nop
       nop
       nop
       lw_s x21, 0(x9)
       sub_s x13, x0, x13
       nop
       nop
       addi_s x9, x0, 76
       nop
       nop
       nop
       lw_s x20, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 80
       nop
       nop
       nop
       lw_s x19, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 84
       nop
       nop
       nop
       lw_s x18, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 88
       nop
       nop
       nop
       lw_s x17, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 92
       nop
       nop
       nop
       lw_s x16, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 96
       nop
       nop
       nop
       lw_s x15, 0(x9)
       nop
       nop
       nop
 main_block2:
       bge_s x14, x18, main_block4
       nop
       nop
       nop
 main_block3:
       addi_s x12, x0, 0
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
       bge_s x12, x17, main_block7
       nop
       nop
       nop
 main_block6:
       mul_s x10, x14, x15
       lui_s x24, 9199616
       nop
       nop
       mul_s x9, x12, x15
       addi_s x24, x24, 7
       nop
       nop
       nop
       nop
       nop
       nop
       mul_s x10, x10, x20
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x10, x10, x9
       nop
       nop
       nop
       muli_s x10, x10, 2
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x11, x21, x10
       nop
       nop
       nop
       addi_s x10, x0, 0
       nop
       nop
       nop
       scpad_ld x10, x11, x24
       nop
       nop
       nop
       muli_s x10, x15, 0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_s x10, x10, x20
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x9, x10, x9
       nop
       nop
       nop
       muli_s x9, x9, 2
       lui_s x10, 811008
       nop
       nop
       addi_s x10, x10, 7
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x24, x22, x9
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_ld x9, x24, x10
       nop
       nop
       nop
       addi_s x10, x0, 0
       nop
       nop
       nop
       jal x0, main_block8
       nop
       nop
       nop
 main_block7:
       addi_s x14, x14, 1
       nop
       nop
       nop
       jal x0, main_block2
       nop
       nop
       nop
 main_block8:
       bge_s x10, x16, main_block10
       nop
       nop
       nop
 main_block9:
       mul_s x24, x14, x15
       addi_s x9, x0, 4
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_s x25, x24, x19
       nop
       nop
       nop
       mul_s x24, x10, x15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x24, x25, x24
       nop
       nop
       nop
       muli_s x24, x24, 2
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x24, x23, x24
       nop
       nop
       nop
       jal x0, main_block11
       nop
       nop
       nop
 main_block10:
       lui_s x10, 9199616
       nop
       nop
       nop
       addi_s x10, x10, 7
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_st x9, x11, x10
       addi_s x12, x12, 1
       nop
       nop
       jal x0, main_block5
       nop
       nop
       nop
 main_block11:
       ble_s x9, x0, main_block13
       nop
       nop
       nop
 main_block12:
       subi_s x9, x9, 1
       nop
       nop
       nop
       vreg_ld v1, x0, x9, 3, 0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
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
       jal x0, main_block11
       nop
       nop
       nop
 main_block13:
       lui_s x25, 811008
       nop
       nop
       nop
       addi_s x25, x25, 7
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_ld x9, x24, x25
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
 main_block14:
       addi_s x24, x0, 4
       nop
       nop
       nop
       bge_s x9, x24, main_block16
       nop
       nop
       nop
 main_block15:
       vreg_ld v2, x0, x9, 3, 0
       mv_stm m1, x13
       nop
       nop
       vreg_ld v1, x0, x9, 3, 1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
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
       vreg_st v1, x0, x9, 3, 1
       nop
       nop
       nop
       addi_s x9, x9, 1
       nop
       nop
       nop
       jal x0, main_block14
       nop
       nop
       nop
 main_block16:
       addi_s x9, x10, 1
       nop
       nop
       nop
       addi_s x10, x9, 0
       nop
       nop
       nop
       bge_s x9, x16, main_block8
       nop
       nop
       nop
 main_block18:
       mul_s x10, x9, x15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_s x24, x10, x20
       nop
       nop
       nop
       mul_s x10, x12, x15
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x10, x24, x10
       nop
       nop
       nop
       muli_s x10, x10, 2
       lui_s x24, 811008
       nop
       nop
       addi_s x24, x24, 7
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x25, x22, x10
       nop
       nop
       nop
       addi_s x10, x0, 0
       nop
       nop
       nop
       scpad_ld x10, x25, x24
       nop
       nop
       nop
       addi_s x10, x9, 0
       nop
       nop
       nop
       jal x0, main_block8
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
