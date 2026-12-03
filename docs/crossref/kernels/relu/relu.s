       .section data
       .section data
       .section code
       global main
       type main func
       ; packetization: {"instructions_before_packetization": 38, "nop_packets": 35, "packets": 68}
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
       lw_s x9, 0(x9)
       addi_s x10, x0, 64
       nop
       nop
       lui_s x12, 1040384
       lw_s x10, 0(x10)
       nop
       nop
       addi_s x12, x12, 31
       nop
       nop
       nop
       addi_s x11, x0, 0
       nop
       nop
       nop
       scpad_ld x11, x9, x12
       nop
       nop
       nop
       vreg_ld v1, x0, x0, 31, 0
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
       mul_vs v2, v1, x0, m0
       nop
       nop
       nop
 main_block2:
       addi_s x11, x0, 4
       nop
       nop
       nop
       bge_s x9, x11, main_block4
       nop
       nop
       nop
 main_block3:
       vreg_ld v1, x0, x9, 31, 0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mlt_mvv m1, v1, v2, m0
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       nop
       mul_vs v1, v1, x0, m1
       nop
       nop
       nop
       nop
       nop
       nop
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
       jal x0, main_block2
       nop
       nop
       nop
 main_block4:
       lui_s x11, 1040384
       nop
       nop
       nop
       addi_s x11, x11, 31
       nop
       nop
       nop
       addi_s x9, x0, 0
       nop
       nop
       nop
       scpad_st x9, x10, x11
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
