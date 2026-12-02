import sys
ADDI,SW,NOP,HALT,ADD,BEQ=22,42,49,50,1,None
def addi(rd,rs1,imm): return ADDI|(rd<<7)|(rs1<<15)|((imm&0xfff)<<23)
def add(rd,rs1,rs2): return ADD|(rd<<7)|(rs1<<15)|(rs2<<23)
def sw(rs2,rs1,imm): return SW|(rs2<<7)|(rs1<<15)|((imm&0xfff)<<23)
N=NOP
def img(packets,name):
    mem=bytearray(0x800)
    for p,pk in enumerate(packets):
        pk=list(pk)+[N]*(4-len(pk))
        for s,w in enumerate(pk):
            a=p*20+s*5
            mem[a:a+5]=w.to_bytes(5,'little')
    with open(name+'.hex','w') as f:
        for a in range(0,len(mem),8): f.write(' '.join('%02x'%b for b in mem[a:a+8])+'\n')
H=[HALT]
progs={
 # control: the two addi in separate packets
 't0_serial':[[addi(5,0,7)],[addi(6,0,9)],[sw(5,0,1024)],[sw(6,0,1028)],H],
 # two Unit-1 ops in one packet, both results stored later
 't1_two_ex1':[[addi(5,0,7),addi(6,0,9)],[sw(5,0,1024)],[sw(6,0,1028)],H],
 # two Unit-1 ops in one packet, slot-1 result never read again
 't2_two_ex1_unread':[[addi(5,0,7),addi(6,0,9)],[sw(5,0,1024)],H],
 # two Unit-1 ops in one packet with the same rd
 't3_two_ex1_same_rd':[[addi(5,0,7),addi(5,0,9)],[sw(5,0,1024)],H],
 # two Unit-1 ops in slots 2,3 behind other units (reg-reg add), store both
 't4_add_add':[[addi(5,0,3)],[addi(6,0,4)],[add(7,5,6),add(8,6,6)],[sw(7,0,1024)],[sw(8,0,1028)],H],
}
for k,v in progs.items(): img(v,k)
print(' '.join(progs))
