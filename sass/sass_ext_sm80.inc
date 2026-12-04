; Extended Ampere SM86 (GA102) SASS macros and constants for Qwen3.5 kernels.
; Supplements ../07-gpu-sass/sass_sm86.inc. Every 128-bit encoding verified
; against nvdisasm -b SM86.

; Legacy 8-byte parameter slot helpers (used by fallback kernels)
%define ARG(n) (0x160 + 8*(n))
%define ALU CTRL_ALU(6)
%define READY CTRL_WAIT(1,6)
%define WRITE0 CTRL_WR(0,2)
%define STORE CTRL_RD(0,2)

; FP32 & Magic-Float IEEE-754 constants (zero-I2FP dequantization)
%define F32_ZERO                0x00000000
%define F32_ONE                 0x3f800000
%define F32_LOG2E               0x3fb8aa3b  ; +1.44269504f
%define F32_NEG_LOG2E           0xbfb8aa3b  ; -1.44269504f
%define F32_LN2                 0x3f317218  ;  0.69314718f
%define F32_INV_SQRT128         0x3db504f3  ;  1 / sqrt(128)
%define F32_NEG_80              0xc2a00000  ; -80.0f
%define F32_POS_80              0x42a00000  ; +80.0f
%define F32_NEG_INF             0xff800000
%define F32_NEG_BIG             0xf1800000  ; -1.267e30f

%define F32_MAGIC_B0            0x4b000000  ; 2^23 (bits 7:0)
%define F32_NEG_MAGIC_B0        0xcb000000
%define F32_MAGIC_B0H           0x49000000  ; 2^19 (bits 7:4)
%define F32_NEG_MAGIC_B0H       0xc9000000
%define F32_MAGIC_B1            0x47000000  ; 2^15 (bits 15:8)
%define F32_NEG_MAGIC_B1        0xc7000000
%define F32_MAGIC_B1H           0x45000000  ; 2^11 (bits 15:12)
%define F32_NEG_MAGIC_B1H       0xc5000000
%define F32_NEG_MAGIC_B0_M32    0xcb000020  ; -(2^23 + 32)
%define F32_NEG_MAGIC_B1_M32    0xc7002000  ; -(2^15 + 32)
%define F32_NEG_MAGIC_B0_M128   0xcb000080  ; -(2^23 + 128)
%define F32_NEG_MAGIC_B1_M128   0xc7008000  ; -(2^15 + 128)
%define I32_MAGIC_S8_BIAS       0x4b000080
%define F32_NEG_MAGIC_S8_BIAS   0xcb000080

%define Q8_0_BLOCK_BYTES        34
%define Q4K_BLOCK_BYTES         144
%define Q5K_BLOCK_BYTES         176
%define Q6K_BLOCK_BYTES         210

; Additional LOP3 truth table constants (A=0xf0, B=0xcc, C=0xaa)
%define LOP3_AB_OR_C    0xea    ; (A & B) | C
%define LOP3_A_OR_BC    0xf8    ; A | (B & C)
%define LOP3_AND_NOT_B  0x30    ; A & ~B

; S_LOP3_3I Rd, Ra, imm32, Rc, lut8, ctrl [, pred]
%macro S_LOP3_3I 6-7 PRED_PT
    dq (0x0812 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffffff) << 32))
    dq (0x00000000078e0000 | (((%5) & 255) << 8) | ((%4) & 255) | (%6))
%endmacro

; S_LOP3_3R Rd, Ra, Rb, Rc, lut8, ctrl [, pred]
%macro S_LOP3_3R 6-7 PRED_PT
    dq (0x0212 | (((%7) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000078e0000 | (((%5) & 255) << 8) | ((%4) & 255) | (%6))
%endmacro

; S_SHF_R_U32_2R Rd, Ra_lo, shift_imm, Rb_hi, ctrl [, pred]
%macro S_SHF_R_U32_2R 5-6 PRED_PT
    dq (0x0819 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 31) << 32))
    dq (0x0000000000001600 | ((%4) & 255) | (%5))
%endmacro

; S_SHF_L_U32_R Rd, Ra_lo, Rb_shift, Rc_hi, ctrl [, pred]  (SHF.L.U32 Rd, Ra, Rb, Rc)
%macro S_SHF_L_U32_R 5-6 PRED_PT
    dq (0x0219 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000600 | ((%4) & 255) | (%5))
%endmacro

; S_VOTE_ANY Rd, Pd, Psrc, ctrl [, pred]  (VOTE.ANY Rd, Pd, Psrc: Rd=ballot(Psrc), Pd=any(Psrc))
%macro S_VOTE_ANY 4-5 PRED_PT
    dq (0x0806 | (((%5) & 15) << 12) | (((%1) & 255) << 16))
    dq (0x0000000000000100 | (((%2) & 7) << 17) | (((%3) & 7) << 23) | (%4))
%endmacro

; S_POPC Rd, Rb, ctrl [, pred]  (POPC Rd, Rb -> variable-latency XU, set wr_bar!)
%macro S_POPC 3-4 PRED_PT
    dq (0x0309 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (%3)
%endmacro

; S_IMIN_U32_R Rd, Ra, Rb, ctrl [, pred]  (IMNMX.U32 Rd, Ra, Rb, PT; verified via ptxas sm_86)
%macro S_IMIN_U32_R 4-5 PRED_PT
    dq (0x0217 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000003800000 | (%4))
%endmacro

; S_FFMA_NEGA_R Rd, Ra, Rb, Rc, ctrl [, pred]  (Rd = -Ra * Rb + Rc)
%macro S_FFMA_NEGA_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000100 | ((%4) & 255) | (%5))
%endmacro

; S_FFMA_NEGC_R Rd, Ra, Rb, Rc, ctrl [, pred]  (Rd = Ra * Rb - Rc)
%macro S_FFMA_NEGC_R 5-6 PRED_PT
    dq (0x0223 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000800 | ((%4) & 255) | (%5))
%endmacro

; S_HADD2_R Rd, Ra, Rb, ctrl [, pred]
%macro S_HADD2_R 4-5 PRED_PT
    dq (0x0230 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

; S_HFMA2_R Rd, Ra, Rb, Rc, ctrl [, pred]
%macro S_HFMA2_R 5-6 PRED_PT
    dq (0x0231 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (((%4) & 255) | (%5))
%endmacro

; S_HFMA2_NEGC_R Rd, Ra, Rb, Rc, ctrl [, pred]
%macro S_HFMA2_NEGC_R 5-6 PRED_PT
    dq (0x0231 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000100000 | ((%4) & 255) | (%5))
%endmacro

; S_HMUL2_R Rd, Ra, Rb, ctrl [, pred]
%macro S_HMUL2_R 4-5 PRED_PT
    dq (0x0232 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (%4)
%endmacro

; S_LDG_E_U8 Rd, Ra64, imm24, ctrl [, pred]
%macro S_LDG_E_U8 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (0x3f << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1100 | (%4))
%endmacro

; S_LDS_64 Rd2, Ra, imm24, ctrl [, pred]
%macro S_LDS_64 4-5 PRED_PT
    dq (0x0984 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 0xffffff) << 40))
    dq (0x0000000000000a00 | (%4))
%endmacro

; S_STS_64 Ra, imm24, Rb2, ctrl [, pred]
%macro S_STS_64 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000a00 | (%4))
%endmacro

; Legacy helper macros (kept for fallback kernels)
%macro ARG32 2
    S_MOV_C0 %1,ARG(%2),ALU
%endmacro
%macro PTR 2
    S_MOV_C0 %1,ARG(%2),ALU
    S_MOV_C0 (%1+1),ARG(%2)+4,ALU
%endmacro
%macro SPECIAL 2
    S_S2R %1,%2,WRITE0
    S_NOP READY
%endmacro
%macro LOAD 3-4 S_LDG_E
    %4 %1,%2,%3,WRITE0
    S_NOP READY
%endmacro
%macro PUT 3
    S_STG_E %1,%2,%3,STORE
    S_NOP READY
%endmacro
%macro XU 3
    S_MUFU %1,%2,%3,WRITE0
    S_NOP READY
%endmacro
%macro TOFLOAT 2
    S_I2F_S32 %1,%2,WRITE0
    S_NOP READY
%endmacro
%macro HALF 2
    S_F16_TO_F32_H0 %1,%2,ALU
%endmacro
%macro ADDR 4
    S_IMAD_WIDE_U32_I %1,%3,%4,%2,ALU
%endmacro
%macro REDUCE 3
    %assign qwen_distance 16
    %rep 5
        S_SHFL_BFLY %2,%1,qwen_distance,WRITE0
        %3 %1,%1,%2,READY
        %assign qwen_distance qwen_distance/2
    %endrep
%endmacro
%macro SIGMOID 2
    S_FMUL_I %2,%1,0xbfb8aa3b,ALU
    XU MUFU_EX2,%2,%2
    S_FADD_I %2,%2,0x3f800000,ALU
    XU MUFU_RCP,%2,%2
%endmacro
%macro KERNEL 1
    %if ($-$$) % 256
        %rep (256-(($-$$) % 256))/16
            S_NOP CTRL_YLD(0)
        %endrep
    %endif
    global %1
    %1:
%endmacro
%macro FINISH 0
    S_EXIT PRED_PT,CTRL_ALU(5)
    S_END_KERNEL
%endmacro

; S_WARPSYNC_ALL [ctrl] - SM70+ Independent Thread Scheduling full-warp reconvergence (WARPSYNC 0xffffffff)
; Verified via nvcc -arch=sm_80 / nvdisasm -hex: lo=0xffffffff00007948, hi=0x0000000003800000 | ctrl
%macro S_WARPSYNC_ALL 0-1 CTRL_ALU(5)
    dq 0xffffffff00007948
    dq (0x0000000003800000 | (%1))
%endmacro
