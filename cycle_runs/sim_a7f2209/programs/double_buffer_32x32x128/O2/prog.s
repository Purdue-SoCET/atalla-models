       .section data
       .section data
       .section code
       global fetch_weight_tile
       type fetch_weight_tile func
       ; packetization: {"instructions_before_packetization": 11, "nop_packets": 0, "packets": 11}
       .align 5
 fetch_weight_tile:
       addi_s x2, x2, -16
       nop
       nop
       nop
       sw_s x1, 4(x2)
       nop
       nop
       nop
       sw_s x8, 0(x2)
       nop
       nop
       nop
       addi_s x8, x2, 8
       nop
       nop
       nop
       addi_s x2, x2, -16
       nop
       nop
       nop
 fetch_weight_tile_block0:
       scpad_ld x12, x13, x14
       nop
       nop
       nop
 fetch_weight_tile_epilog:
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
       global push_weights
       type push_weights func
       ; packetization: {"instructions_before_packetization": 21, "nop_packets": 28, "packets": 48}
       .align 5
 push_weights:
       addi_s x2, x2, -16
       nop
       nop
       nop
       sw_s x1, 4(x2)
       nop
       nop
       nop
       sw_s x8, 0(x2)
       nop
       nop
       nop
       addi_s x8, x2, 8
       nop
       nop
       nop
       addi_s x2, x2, -16
       nop
       nop
       nop
 push_weights_block0:
       addi_s x9, x0, 0
       nop
       nop
       nop
 push_weights_block2:
       bge_s x9, x13, push_weights_block4
       nop
       nop
       nop
 push_weights_block3:
       subi_s x10, x13, 2
       nop
       nop
       nop
       sub_s x10, x10, x9
       nop
       nop
       nop
       addi_s x11, x10, 1
       nop
       nop
       nop
       vreg_ld v1, x12, x11, 31, 1
       addi_s x9, x9, 2
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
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
       vreg_ld v1, x12, x10, 31, 1
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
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
       jal x0, push_weights_block2
       nop
       nop
       nop
 push_weights_block4:
 push_weights_epilog:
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
       global main
       type main func
       ; packetization: {"instructions_before_packetization": 134, "nop_packets": 69, "packets": 193}
       .align 5
 main:
       addi_s x2, x2, -48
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
       lw_s x9, 0(x9)
       addi_s x24, x0, 0
       nop
       nop
       sw_s x9, 8(x8)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 4
       nop
       nop
       nop
       lw_s x9, 0(x9)
       nop
       nop
       nop
       sw_s x9, 12(x8)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 8
       nop
       nop
       nop
       lw_s x9, 0(x9)
       nop
       nop
       nop
       sw_s x9, 16(x8)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 16
       nop
       nop
       nop
       lw_s x9, 0(x9)
       nop
       nop
       nop
       sw_s x9, 20(x8)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 20
       nop
       nop
       nop
       lw_s x9, 0(x9)
       nop
       nop
       nop
       sw_s x9, 36(x8)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 24
       nop
       nop
       nop
       lw_s x9, 0(x9)
       nop
       nop
       nop
       sw_s x9, 24(x8)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 28
       nop
       nop
       nop
       lw_s x9, 0(x9)
       nop
       nop
       nop
       sw_s x9, 28(x8)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 32
       nop
       nop
       nop
       lw_s x27, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 60
       nop
       nop
       nop
       addi_s x9, x9, 36
       nop
       nop
       nop
       lw_s x25, 0(x9)
       nop
       nop
       nop
       addi_s x9, x0, 1
       muli_s x26, x25, 2
       nop
       nop
       sub_s x9, x0, x9
       nop
       nop
       nop
       sw_s x9, 32(x8)
       nop
       nop
       nop
 main_block2:
       lw_s x9, 24(x8)
       nop
       nop
       nop
       bge_s x24, x9, main_block4
       nop
       nop
       nop
 main_block3:
       addi_s x23, x0, 0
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
       lw_s x9, 28(x8)
       nop
       nop
       nop
       bge_s x23, x9, main_block7
       nop
       nop
       nop
 main_block6:
       mul_s x11, x24, x25
       lw_s x9, 20(x8)
       lui_s x14, 16769024
       nop
       mul_s x10, x23, x25
       addi_s x14, x14, 127
       nop
       nop
       nop
       nop
       nop
       nop
       mul_s x9, x11, x9
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x9, x9, x10
       nop
       nop
       nop
       muli_s x12, x9, 2
       nop
       nop
       nop
       lw_s x9, 16(x8)
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x22, x9, x12
       nop
       nop
       nop
       lui_s x12, 8380416
       nop
       nop
       nop
       addi_s x12, x12, 31
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_ld x9, x22, x12
       nop
       nop
       nop
       lw_s x9, 36(x8)
       addi_s x12, x0, 0
       nop
       nop
       mul_s x9, x10, x9
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       muli_s x10, x9, 2
       nop
       nop
       nop
       lw_s x9, 12(x8)
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x20, x9, x10
       nop
       nop
       nop
       addi_s x13, x20, 0
       nop
       nop
       nop
       jal x1, fetch_weight_tile
       nop
       nop
       nop
       lw_s x9, 36(x8)
       addi_s x21, x0, 0
       nop
       nop
       mul_s x9, x11, x9
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       muli_s x10, x9, 2
       nop
       nop
       nop
       lw_s x9, 8(x8)
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       add_s x19, x9, x10
       nop
       nop
       nop
       jal x0, main_block8
       nop
       nop
       nop
 main_block7:
       addi_s x24, x24, 1
       nop
       nop
       nop
       jal x0, main_block2
       nop
       nop
       nop
 main_block8:
       bge_s x21, x27, main_block10
       nop
       nop
       nop
 main_block9:
       addi_s x12, x0, 0
       nop
       nop
       nop
       addi_s x13, x25, 0
       nop
       nop
       nop
       jal x1, push_weights
       nop
       nop
       nop
       lui_s x10, 16769024
       nop
       nop
       nop
       addi_s x10, x10, 127
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_ld x9, x19, x10
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       jal x0, main_block11
       nop
       nop
       nop
 main_block10:
       lui_s x10, 8380416
       nop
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
       scpad_st x9, x22, x10
       addi_s x23, x23, 1
       nop
       nop
       jal x0, main_block5
       nop
       nop
       nop
 main_block11:
       addi_s x10, x0, 32
       nop
       nop
       nop
       bge_s x9, x10, main_block13
       nop
       nop
       nop
 main_block12:
       vreg_ld v2, x0, x9, 31, 1
       nop
       nop
       nop
       vreg_ld v1, x0, x9, 31, 0
       nop
       nop
       nop
       lw_s x10, 32(x8)
       nop
       nop
       nop
       mv_stm m1, x10
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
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
       vreg_st v1, x0, x9, 31, 0
       nop
       nop
       nop
       addi_s x9, x9, 1
       nop
       nop
       nop
       jal x0, main_block11
       nop
       nop
       nop
 main_block13:
       addi_s x18, x21, 1
       nop
       nop
       nop
       add_s x11, x20, x26
       nop
       nop
       nop
       add_s x9, x19, x26
       nop
       nop
       nop
       addi_s x21, x18, 0
       nop
       nop
       nop
       addi_s x20, x11, 0
       nop
       nop
       nop
       addi_s x19, x9, 0
       nop
       nop
       nop
       bge_s x18, x27, main_block8
       nop
       nop
       nop
 main_block15:
       lui_s x14, 16769024
       nop
       nop
       nop
       addi_s x12, x0, 0
       nop
       nop
       nop
       addi_s x13, x11, 0
       nop
       nop
       nop
       addi_s x14, x14, 127
       nop
       nop
       nop
       jal x1, fetch_weight_tile
       nop
       nop
       nop
       addi_s x21, x18, 0
       nop
       nop
       nop
       addi_s x20, x11, 0
       nop
       nop
       nop
       addi_s x19, x9, 0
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
       addi_s x2, x2, 48
       nop
       nop
       nop
       jalr x0,x1, 0
       nop
       nop
       nop
       .section data
       .section code
