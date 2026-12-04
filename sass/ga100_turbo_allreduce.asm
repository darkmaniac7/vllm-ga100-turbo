; ============================================================================
; ga100_turbo_allreduce.asm - Hand-Assembled SM80 SASS Collectives for vLLM
;
; Kernels (native BF16 input/output, FP32 accumulation, exact RNE BF16 pack):
;   1. ga100_ar_1shot_sysmem_bf16  : B=1..16 Auto-NUMA Dual-Socket 1-Shot AllReduce
;                                    + optional Fused Residual Add + RMSNorm (Std & Gemma +1)
;   2. ga100_ar_1shot_p2p_bf16     : B=1..16 Push-Only BAR1 P2P Mesh 1-Shot AllReduce
;                                    + optional Fused Residual Add + RMSNorm (Std & Gemma +1)
;   3. ga100_ar_prefill_hier_bf16  : 64-CTA 2-Level Dual-NUMA Hierarchical Prefill AllReduce
;   4. ga100_ar_prefill_p2p_bf16   : 64-CTA Push-Only BAR1 P2P Mesh Prefill AllReduce
;
; All kernels use GPU-resident monotonic sequence counters (`ar_seq_va`), making
; them 100% CUDA-Graph capturable and replayable with zero CPU intervention.
; Every LDG/STG/LDS/SHFL/MUFU setting a barrier uses st>=4 (st=6) for GA100 SM80.
; ============================================================================

%define ARCH_SM80 1
%include "sass_sm80.inc"
%include "sass_ext_sm80.inc"

%define DEC_SLOT0_OFF      0x00040000
%define DEC_SLOT1_OFF      0x00240000
%define DEC_CTA_STRIDE     0x00020000
%define DEC_RANK_STRIDE    0x00004000

%define PRE_UP0_OFF        0x00800000
%define PRE_UP1_OFF        0x02000000
%define PRE_FIN0_OFF       0x03800000
%define PRE_FIN1_OFF       0x03A00000
%define PRE_OUT0_OFF       0x03C00000
%define PRE_OUT1_OFF       0x03E00000

; BAR1 P2P mailbox offsets (32 MiB per GPU)
%define P2P_UP0_OFF        0x00440000
%define P2P_UP1_OFF        0x01040000
%define P2P_FIN0_OFF       0x01C40000
%define P2P_FIN1_OFF       0x01DC0000

; Multi-CTA (8-CTA) cooperative fused AR+RMSNorm offsets (zero overlap with 1-shot/prefill)
%define MCTA_FLAG_OFF      0x00020000
%define MCTA_SYS_SLOT0_OFF 0x04000000
%define MCTA_SYS_SLOT1_OFF 0x04200000
%define MCTA_P2P_SLOT0_OFF 0x02000000
%define MCTA_P2P_SLOT1_OFF 0x02200000

; Helper: Emit kernel symbol + end symbol for pack_sm80_cubin.py
%macro TURBO_KERNEL 1
    align 256, db 0
    global %1
%1:
%endmacro

%macro TURBO_KERNEL_END 1
    S_EXIT PRED_PT, CTRL_ALU(5)
    global %1_end
%1_end:
%endmacro

; Helper: Exact Round-to-Nearest-Even FP32[8] (f0..f7) -> BF16x2[4] (d0..d3)
; Clobbers t0, t1 (and modifies f0..f7 in place with rounding bias).
%macro PACK_BF16_RNE_8 14
    ; %1..%8 = f0..f7, %9..%12 = d0..d3, %13 = t0, %14 = t1
    S_SHF_R_U32_I %13, %1, 16, CTRL_ALU(6)
    S_SHF_R_U32_I %14, %2, 16, CTRL_ALU(6)
    S_LOP3_I      %13, %13, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I      %14, %14, 1, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I     %1,  %1,  0x7fff, %13, CTRL_ALU(6)
    S_IADD3_I     %2,  %2,  0x7fff, %14, CTRL_ALU(6)
    S_PRMT_I      %9,  %1,  0x7632, %2,  CTRL_ALU(6)

    S_SHF_R_U32_I %13, %3, 16, CTRL_ALU(6)
    S_SHF_R_U32_I %14, %4, 16, CTRL_ALU(6)
    S_LOP3_I      %13, %13, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I      %14, %14, 1, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I     %3,  %3,  0x7fff, %13, CTRL_ALU(6)
    S_IADD3_I     %4,  %4,  0x7fff, %14, CTRL_ALU(6)
    S_PRMT_I      %10, %3,  0x7632, %4,  CTRL_ALU(6)

    S_SHF_R_U32_I %13, %5, 16, CTRL_ALU(6)
    S_SHF_R_U32_I %14, %6, 16, CTRL_ALU(6)
    S_LOP3_I      %13, %13, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I      %14, %14, 1, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I     %5,  %5,  0x7fff, %13, CTRL_ALU(6)
    S_IADD3_I     %6,  %6,  0x7fff, %14, CTRL_ALU(6)
    S_PRMT_I      %11, %5,  0x7632, %6,  CTRL_ALU(6)

    S_SHF_R_U32_I %13, %7, 16, CTRL_ALU(6)
    S_SHF_R_U32_I %14, %8, 16, CTRL_ALU(6)
    S_LOP3_I      %13, %13, 1, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I      %14, %14, 1, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I     %7,  %7,  0x7fff, %13, CTRL_ALU(6)
    S_IADD3_I     %8,  %8,  0x7fff, %14, CTRL_ALU(6)
    S_PRMT_I      %12, %7,  0x7632, %8,  CTRL_ALU(6)
%endmacro

; Helper: Unpack BF16x2[4] (p0..p3) -> FP32[8] (f0..f7)
%macro UNPACK_BF16_8 12
    ; %1..%4 = packed u32[4], %5..%12 = f0..f7
    S_PRMT_I %5,  %1, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I %6,  %1, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I %7,  %2, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I %8,  %2, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I %9,  %3, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I %10, %3, 0x3244, RZ, CTRL_ALU(1)
    S_PRMT_I %11, %4, 0x1044, RZ, CTRL_ALU(1)
    S_PRMT_I %12, %4, 0x3244, RZ, CTRL_ALU(6)
%endmacro

; Helper: Unpack BF16x2[4] (p0..p3) into temp f0..f7 and FADD into acc0..acc7
%macro UNPACK_ADD_BF16_8 20
    ; %1..%4 = packed, %5..%12 = tmp f32, %13..%20 = acc f32
    UNPACK_BF16_8 %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12
    S_FADD_R %13, %13, %5,  CTRL_ALU(1)
    S_FADD_R %14, %14, %6,  CTRL_ALU(1)
    S_FADD_R %15, %15, %7,  CTRL_ALU(1)
    S_FADD_R %16, %16, %8,  CTRL_ALU(1)
    S_FADD_R %17, %17, %9,  CTRL_ALU(1)
    S_FADD_R %18, %18, %10, CTRL_ALU(1)
    S_FADD_R %19, %19, %11, CTRL_ALU(1)
    S_FADD_R %20, %20, %12, CTRL_ALU(6)
%endmacro

section .text

; ============================================================================
; 1. ga100_ar_1shot_sysmem_bf16
;    grid = (num_tokens, 1, 1) [1..16], block = (256, 1, 1), regs = 64, smem = 1024
;    flags: bit0=add_res, bit1=do_rms, bit2=gemma_plus1, bit3=write_ar_to_res
; ============================================================================
TURBO_KERNEL ga100_ar_1shot_sysmem_bf16
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 6)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 6)
    S_MOV_I             R1,  1,          CTRL_ALU(6)
    S_MOV_I             R63, DEC_RANK_STRIDE, CTRL_ALU(6)

    ; Load scalar params
    S_MOV_C0            R13, 0x198, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(1)         ; tp
    S_MOV_C0            R14, 0x1a4, CTRL_ALU(1)         ; flags
    S_MOV_C0            R56, 0x1a8, CTRL_ALU(1)         ; numa_mask
    S_MOV_C0            R57, 0x1b4, CTRL_ALU(6)         ; my_numa

    ; Load pointers
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; res_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)         ; gamma_va
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R52, 0x180, CTRL_ALU(1)         ; ar_s0_va
    S_MOV_C0            R53, 0x184, CTRL_ALU(1)
    S_MOV_C0            R54, 0x188, CTRL_ALU(1)         ; ar_s1_va
    S_MOV_C0            R55, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x190, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x194, CTRL_ALU(6)

    ; Wait tid (bar0) and cta (bar1)
    S_NOP               CTRL_WAIT(3, 1)
    S_SHL_I             R62, R0,  4, CTRL_ALU(6)        ; tid16 = tid * 16 bytes (8 BF16)

    ; ar_seq_ptr = ar_seq_va + cta * 4; load seq and seq += 1
    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(2, 6)

    ; row_off_bytes = cta * dim * 2
    S_SHL_I             R58, R13, 1, CTRL_ALU(6)        ; dim_bytes = dim * 2
    S_IMAD_WIDE_U32_R   R2,  R15, R58, R2, CTRL_ALU(6)  ; src_row_va
    S_IMAD_WIDE_U32_R   R4,  R15, R58, R4, CTRL_ALU(6)  ; dst_row_va
    S_IMAD_WIDE_U32_R   R6,  R15, R58, R6, CTRL_ALU(6)  ; res_row_va

    ; Wait seq (bar2)
    S_IADD3_I           R10, R10, 1, RZ, CTRL_WAIT(4, 6) ; seq = old_seq + 1
    S_LOP3_I            R58, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R58, 0, CTRL_YLD(13)
    S_MOV_I             R58, DEC_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R58, DEC_SLOT1_OFF, CTRL_ALU(6), PRED_P0

    ; cta_slot_off = slot_off + cta * DEC_CTA_STRIDE
    S_IMAD_I            R58, R15, DEC_CTA_STRIDE, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R24, R1,  R58, R52, CTRL_ALU(6) ; ar_s0_cta_slot
    S_IMAD_WIDE_U32_R   R26, R1,  R58, R54, CTRL_ALU(6) ; ar_s1_cta_slot

    ; ar_s0_flag_base = ar_s0_va + cta * 2048; ar_s1_flag_base = ar_s1_va + cta * 2048
    S_IMAD_WIDE_U32_I   R52, R15, 2048, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R54, R15, 2048, R54, CTRL_ALU(6)

    ; P6 = (my_numa != 0)
    S_ISETP_U32_I       CMP_NE, P6, R57, 0, CTRL_YLD(13)

    ; --- Phase 1: Upload src_row -> NUMA-local slot ---
    ; my_slot_base = (my_numa ? ar_s1_cta_slot : ar_s0_cta_slot) + rank * 16384
    S_SEL_R             R46, R26, R24, P6, CTRL_ALU(1)
    S_SEL_R             R47, R27, R25, P6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R11, R63, R46, CTRL_ALU(6) ; my_slot_base

    S_MOV_I             R30, 0, CTRL_ALU(6)             ; off = 0
.s1_up_lp:
    S_SHL_I             R58, R0,  3, CTRL_ALU(6)        ; tid * 8
    S_IADD3_R           R58, R30, R58, RZ, CTRL_ALU(6)  ; elem = off + tid*8
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .s1_up_next, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R31, R58, 1, CTRL_ALU(6)        ; elem_bytes = elem * 2
    S_IMAD_WIDE_U32_R   R36, R1,  R31, R2,  CTRL_ALU(6) ; src_ptr
    S_IMAD_WIDE_U32_R   R38, R1,  R31, R46, CTRL_ALU(6) ; dst_slot_ptr
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_STG_E_128_STRONG_SYS R38, 0, R32, CTRL_RD(1, 6)
    ; Cache off == 0 in R48..R51 so dim <= 2048 avoids local reload!
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_MOV_R             R48, R32, CTRL_ALU(1), PRED_P1
    S_MOV_R             R49, R33, CTRL_ALU(1), PRED_P1
    S_MOV_R             R50, R34, CTRL_ALU(1), PRED_P1
    S_MOV_R             R51, R35, CTRL_ALU(6), PRED_P1
    S_NOP               CTRL_WAIT(2, 1)                 ; wait STG rd bar 1 before reusing R32..R35

.s1_up_next:
    S_IADD3_I           R30, R30, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R13, CTRL_YLD(13)
    S_BRA               .s1_up_lp, PRED_P0, CTRL_ALU(5)

    ; --- Phase 2: System-scope release + Per-CTA monotonic flag barrier ---
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .s1_sync_done, PRED_P0, CTRL_ALU(5)

    ; Thread 0 writes NUMA-local flag: (my_numa ? ar_s1_flag_base : ar_s0_flag_base) + rank * 64
    S_SEL_R             R46, R54, R52, P6, CTRL_ALU(1)
    S_SEL_R             R47, R55, R53, P6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R11, 64, R46, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

    ; Poll all ranks p = 0..tp-1 using numa_mask
    S_MOV_I             R44, 0, CTRL_ALU(1)
    S_MOV_R             R45, R56, CTRL_ALU(6)
.s1_poll_rank:
    S_LOP3_I            R58, R45, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R58, 0, CTRL_YLD(13)
    S_SEL_R             R46, R54, R52, P2, CTRL_ALU(1)
    S_SEL_R             R47, R55, R53, P2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R44, 64, R46, CTRL_ALU(6)
.s1_poll_spin:
    S_LDG_E_STRONG_SYS  R58, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R58, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .s1_poll_spin, PRED_P1, CTRL_ALU(5)

    S_SHF_R_U32_I       R45, R45, 1, CTRL_ALU(1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .s1_poll_rank, PRED_P1, CTRL_ALU(5)

    ; Save updated seq back to ar_seq_ptr
    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.s1_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 3: Deterministic FP32 reduction + optional Residual + sum_sq ---
    S_MOV_I             R60, 0, CTRL_ALU(1)             ; sum_sq = 0.0f
    S_MOV_I             R30, 0, CTRL_ALU(6)             ; off = 0

.s1_red_lp:
    S_SHL_I             R58, R0,  3, CTRL_ALU(6)
    S_IADD3_R           R58, R30, R58, RZ, CTRL_ALU(6)  ; elem = off + tid*8
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .s1_red_next, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R31, R58, 1, CTRL_ALU(6)        ; elem_bytes = elem * 2

    ; Zero accumulators R16..R23
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)

    S_MOV_I             R44, 0,   CTRL_ALU(1)           ; p = 0
    S_MOV_R             R45, R56, CTRL_ALU(6)           ; mask_cur = numa_mask
.s1_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .s1_peer_local, PRED_P2, CTRL_ALU(5)

    ; Remote peer p: load from (numa_p ? ar_s1_cta_slot : ar_s0_cta_slot) + p*16384 + elem_bytes
    S_LOP3_I            R58, R45, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R58, 0, CTRL_YLD(13)
    S_SEL_R             R46, R26, R24, P3, CTRL_ALU(1)
    S_SEL_R             R47, R27, R25, P3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R44, R63, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R31, R46, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .s1_peer_acc, PRED_PT, CTRL_ALU(5)

.s1_peer_local:
    S_ISETP_U32_I       CMP_EQ, P3, R30, 0, CTRL_YLD(13)
    S_BRA               .s1_peer_use_cache, PRED_P3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R46, R1,  R31, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .s1_peer_acc, PRED_PT, CTRL_ALU(5)

.s1_peer_use_cache:
    S_MOV_R             R32, R48, CTRL_ALU(1)
    S_MOV_R             R33, R49, CTRL_ALU(1)
    S_MOV_R             R34, R50, CTRL_ALU(1)
    S_MOV_R             R35, R51, CTRL_ALU(6)

.s1_peer_acc:
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_SHF_R_U32_I       R45, R45, 1, CTRL_ALU(1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .s1_peer_lp, PRED_P1, CTRL_ALU(5)

    ; Optional: flags & 1 (add residual in-place: res = res + sum)
    S_LOP3_I            R58, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .s1_chk_wr_res, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)   ; res_ptr
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    ; Pack a COPY in R36..R43 -> R32..R35 so R16..R23 stay untouched FP32 for RMSNorm!
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    ; Re-unpack rounded BF16 into R16..R23 so RMSNorm matches vllm fused_add_rms_norm bit-for-bit!
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23
    S_BRA               .s1_chk_rms, PRED_PT, CTRL_ALU(5)

.s1_chk_wr_res:
    ; Optional: flags & 8 (write allreduce_output to res_va for non-residual AR+RMSNorm)
    S_LOP3_I            R58, R14, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .s1_chk_rms, PRED_P1, CTRL_ALU(5)
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23

.s1_chk_rms:
    ; Check flags & 2 (do_rms)
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .s1_acc_ssq, PRED_P1, CTRL_ALU(5)

    ; Pure AllReduce: pack R16..R23 -> BF16 RNE and store to dst_va
    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .s1_red_next, PRED_PT, CTRL_ALU(5)

.s1_acc_ssq:
    ; Accumulate sum of squares in FP32
    S_FFMA_R            R60, R16, R16, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R17, R17, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R18, R18, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R19, R19, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R20, R20, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R21, R21, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R22, R22, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R23, R23, R60, CTRL_ALU(6)

    ; If dim > 2048 and neither add_res nor write_ar_to_res wrote to res_va, save BF16 to dst_va as L1 scratch
    S_ISETP_U32_I       CMP_LE, P1, R13, 2048, CTRL_YLD(13)
    S_BRA               .s1_red_next, PRED_P1, CTRL_ALU(5)
    S_LOP3_I            R58, R14, 9, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .s1_red_next, PRED_P1, CTRL_ALU(5)
    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.s1_red_next:
    S_IADD3_I           R30, R30, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R13, CTRL_YLD(13)
    S_BRA               .s1_red_lp, PRED_P0, CTRL_ALU(5)

    ; --- Phase 4: Optional Fused RMSNorm (Standard or Gemma +1) ---
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R58, 0, CTRL_YLD(13)
    S_BRA               .s1_done, PRED_P0, CTRL_ALU(5)

    ; Warp butterfly reduction of R60
    S_SHFL_BFLY         R58, R60, 16, CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 8,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 4,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 2,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 1,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)

    ; Warp lane 0 stores partial sum to smem[warp_id * 4]
    S_LOP3_I            R58, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R59, R0, 5, CTRL_ALU(6)
    S_SHL_I             R59, R59, 2, CTRL_ALU(6)
    S_STS               R59, 0, R60, CTRL_RD(1, 6), PRED_P1
    S_NOP               CTRL_WAIT(2, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; All threads sum 8 warp partials from smem[0..28]
    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_LDS               R36, R59, 0,  CTRL_WR(0, 6)
    S_LDS               R37, R59, 4,  CTRL_WR(1, 6)
    S_LDS               R38, R59, 8,  CTRL_WR(2, 6)
    S_LDS               R39, R59, 12, CTRL_WR(3, 6)
    S_LDS               R40, R59, 16, CTRL_WR(4, 6)
    S_LDS               R41, R59, 20, CTRL_WR(5, 6)
    S_NOP               CTRL_WAIT(0x3f, 1)
    S_FADD_R            R60, R36, R37, CTRL_ALU(6)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R40, R40, R41, CTRL_ALU(6)
    S_LDS               R42, R59, 24, CTRL_WR(0, 6)
    S_LDS               R43, R59, 28, CTRL_WR(1, 6)
    S_FADD_R            R60, R60, R38, CTRL_ALU(6)
    S_FADD_R            R60, R60, R40, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(6)
    S_FADD_R            R60, R60, R42, CTRL_ALU(6)

    ; inv_rms = rsqrt(total_ssq * inv_dim + eps)
    S_MOV_C0            R58, 0x1b0, CTRL_ALU(1)         ; inv_dim
    S_MOV_C0            R59, 0x1ac, CTRL_ALU(6)         ; eps
    S_FFMA_R            R60, R60, R58, R59, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R61, R60, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)

    ; P4 = (flags & 4) != 0 (gemma_plus1)
    S_LOP3_I            R58, R14, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R58, 0, CTRL_YLD(13)

    ; Fast path: dim <= 2048 -> R16..R23 are STILL LIVE in registers!
    S_ISETP_U32_I       CMP_GT, P0, R13, 2048, CTRL_YLD(13)
    S_BRA               .s1_rms_wide, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R58, R0, 3, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .s1_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R46, R1, R62, R28, CTRL_ALU(6)  ; gamma_ptr = gamma_va + tid*16
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43
    S_FADD_I            R36, R36, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R37, R37, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R38, R38, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R39, R39, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R40, R40, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R41, R41, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R42, R42, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R43, R43, 0x3f800000, CTRL_ALU(6), PRED_P4

    S_FMUL_R            R16, R16, R61, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R61, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R61, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R61, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R61, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R61, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R61, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R61, CTRL_ALU(6)

    S_FMUL_R            R16, R16, R36, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R37, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R38, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R39, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R40, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R41, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R42, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R43, CTRL_ALU(6)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R62, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .s1_done, PRED_PT, CTRL_ALU(5)

.s1_rms_wide:
    ; Wide path (dim > 2048, e.g. 4096): reload reduced BF16 from res_va (if flags&9) else dst_va (L1 hit!)
    S_LOP3_I            R58, R14, 9, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R58, 0, CTRL_YLD(13)
    S_SEL_R             R24, R6, R4, P5, CTRL_ALU(1)    ; src_x_va = res_row_va or dst_row_va
    S_SEL_R             R25, R7, R5, P5, CTRL_ALU(6)
    S_MOV_I             R30, 0, CTRL_ALU(6)
.s1_rms_wlp:
    S_SHL_I             R58, R0, 3, CTRL_ALU(6)
    S_IADD3_R           R58, R30, R58, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .s1_rms_wnext, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R31, R58, 1, CTRL_ALU(6)

    S_IMAD_WIDE_U32_R   R36, R1, R31, R24, CTRL_ALU(6)
    S_LDG_E_128         R48, R36, 0, CTRL_WR(0, 6)
    S_IMAD_WIDE_U32_R   R46, R1, R31, R28, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(1, 6)
    S_NOP               CTRL_WAIT(3, 1)

    UNPACK_BF16_8       R48, R49, R50, R51, R16, R17, R18, R19, R20, R21, R22, R23
    UNPACK_BF16_8       R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43
    S_FADD_I            R36, R36, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R37, R37, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R38, R38, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R39, R39, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R40, R40, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R41, R41, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R42, R42, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R43, R43, 0x3f800000, CTRL_ALU(6), PRED_P4

    S_FMUL_R            R16, R16, R61, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R61, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R61, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R61, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R61, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R61, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R61, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R61, CTRL_ALU(6)

    S_FMUL_R            R16, R16, R36, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R37, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R38, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R39, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R40, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R41, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R42, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R43, CTRL_ALU(6)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.s1_rms_wnext:
    S_IADD3_I           R30, R30, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R13, CTRL_YLD(13)
    S_BRA               .s1_rms_wlp, PRED_P0, CTRL_ALU(5)

.s1_done:
TURBO_KERNEL_END ga100_ar_1shot_sysmem_bf16


; ============================================================================
; 2. ga100_ar_1shot_p2p_bf16
;    Push-Only Full BAR1 P2P Mesh 1-Shot AllReduce + optional Fused Residual + RMSNorm
;    ZERO PCIe reads: every rank pushes data + seq into peers' BAR1 HBM2e mailboxes
;    (via peer_table_va[p]), then polls & reduces 100% locally from my_mb_va!
; ============================================================================
TURBO_KERNEL ga100_ar_1shot_p2p_bf16
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 6)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 6)
    S_MOV_I             R1,  1,          CTRL_ALU(6)
    S_MOV_I             R63, DEC_RANK_STRIDE, CTRL_ALU(6)

    S_MOV_C0            R13, 0x198, CTRL_ALU(1)         ; dim
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x1a0, CTRL_ALU(1)         ; tp
    S_MOV_C0            R14, 0x1a4, CTRL_ALU(6)         ; flags

    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; res_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)         ; gamma_va
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)         ; peer_table_va
    S_MOV_C0            R25, 0x184, CTRL_ALU(1)
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)         ; my_mb_va
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x190, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x194, CTRL_ALU(6)

    S_NOP               CTRL_WAIT(3, 1)
    S_SHL_I             R62, R0,  4, CTRL_ALU(6)        ; tid16

    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(2, 6)

    S_SHL_I             R58, R13, 1, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R2,  R15, R58, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R4,  R15, R58, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R6,  R15, R58, R6, CTRL_ALU(6)

    S_IADD3_I           R10, R10, 1, RZ, CTRL_WAIT(4, 6)
    S_LOP3_I            R58, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R58, 0, CTRL_YLD(13)
    S_MOV_I             R52, DEC_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R52, DEC_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_IMAD_I            R52, R15, DEC_CTA_STRIDE, R52, CTRL_ALU(6) ; cta_slot_off (32-bit)
    S_IMAD_I            R53, R15, 2048, RZ, CTRL_ALU(6)            ; cta_flag_off (32-bit)
    ; my_rank_slot_off = cta_slot_off + rank * 16384
    S_IMAD_R            R56, R11, R63, R52, CTRL_ALU(6)

    ; --- Phase 1: Push src_row into every peer's BAR1 mailbox (p != rank) ---
    S_MOV_I             R30, 0, CTRL_ALU(6)
.p1_up_lp:
    S_SHL_I             R58, R0,  3, CTRL_ALU(6)
    S_IADD3_R           R58, R30, R58, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .p1_up_next, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R31, R58, 1, CTRL_ALU(6)        ; elem_bytes
    S_IMAD_WIDE_U32_R   R36, R1,  R31, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    ; Cache off == 0 in R48..R51
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_MOV_R             R48, R32, CTRL_ALU(1), PRED_P1
    S_MOV_R             R49, R33, CTRL_ALU(1), PRED_P1
    S_MOV_R             R50, R34, CTRL_ALU(1), PRED_P1
    S_MOV_R             R51, R35, CTRL_ALU(6), PRED_P1

    S_IADD3_R           R57, R56, R31, RZ, CTRL_ALU(6)  ; my_rank_slot_off + elem_bytes
    S_MOV_I             R44, 0, CTRL_ALU(6)
.p1_push_peer:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p1_push_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 8, R24, CTRL_ALU(6)
    S_LDG_E_64          R38, R46, 0, CTRL_WR(2, 6)      ; peer_mb[p] -> R38:R39
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R38, R1, R57, R38, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R38, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.p1_push_skip:
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .p1_push_peer, PRED_P1, CTRL_ALU(5)

.p1_up_next:
    S_IADD3_I           R30, R30, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R13, CTRL_YLD(13)
    S_BRA               .p1_up_lp, PRED_P0, CTRL_ALU(5)

    ; --- Phase 2: Push flag to peers over BAR1, poll ONLY local HBM2e ---
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .p1_sync_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R57, R11, 64, R53, CTRL_ALU(6)  ; cta_flag_off + rank*64
    S_MOV_I             R44, 0, CTRL_ALU(6)
.p1_push_flag:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p1_pflag_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 8, R24, CTRL_ALU(6)
    S_LDG_E_64          R38, R46, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R38, R1, R57, R38, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R38, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.p1_pflag_skip:
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .p1_push_flag, PRED_P1, CTRL_ALU(5)

    ; Poll LOCAL my_mb_va + cta_flag_off + p*64 for all p != rank (ZERO PCIe reads!)
    S_IMAD_WIDE_U32_R   R54, R1, R53, R26, CTRL_ALU(6)  ; my_local_flag_base
    S_MOV_I             R44, 0, CTRL_ALU(6)
.p1_poll_local:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p1_poll_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 64, R54, CTRL_ALU(6)
.p1_poll_spin:
    S_LDG_E_STRONG_SYS  R58, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R58, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .p1_poll_spin, PRED_P1, CTRL_ALU(5)
.p1_poll_skip:
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .p1_poll_local, PRED_P1, CTRL_ALU(5)

    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.p1_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 3: Reduce 100% locally from my_mb_va + own src_va ---
    S_IMAD_WIDE_U32_R   R54, R1, R52, R26, CTRL_ALU(6)  ; my_local_cta_slot
    S_MOV_I             R60, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(6)

.p1_red_lp:
    S_SHL_I             R58, R0, 3, CTRL_ALU(6)
    S_IADD3_R           R58, R30, R58, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .p1_red_next, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R31, R58, 1, CTRL_ALU(6)

    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)

    S_MOV_I             R44, 0, CTRL_ALU(6)
.p1_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .p1_peer_local, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R46, R44, R63, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R31, R46, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .p1_peer_acc, PRED_PT, CTRL_ALU(5)

.p1_peer_local:
    S_ISETP_U32_I       CMP_EQ, P3, R30, 0, CTRL_YLD(13)
    S_BRA               .p1_peer_cache, PRED_P3, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R46, R1, R31, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .p1_peer_acc, PRED_PT, CTRL_ALU(5)
.p1_peer_cache:
    S_MOV_R             R32, R48, CTRL_ALU(1)
    S_MOV_R             R33, R49, CTRL_ALU(1)
    S_MOV_R             R34, R50, CTRL_ALU(1)
    S_MOV_R             R35, R51, CTRL_ALU(6)

.p1_peer_acc:
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .p1_peer_lp, PRED_P1, CTRL_ALU(5)

    ; Optional Residual Add (flags & 1)
    S_LOP3_I            R58, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .p1_chk_wr_res, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23
    S_BRA               .p1_chk_rms, PRED_PT, CTRL_ALU(5)

.p1_chk_wr_res:
    S_LOP3_I            R58, R14, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .p1_chk_rms, PRED_P1, CTRL_ALU(5)
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23

.p1_chk_rms:
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .p1_acc_ssq, PRED_P1, CTRL_ALU(5)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .p1_red_next, PRED_PT, CTRL_ALU(5)

.p1_acc_ssq:
    S_FFMA_R            R60, R16, R16, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R17, R17, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R18, R18, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R19, R19, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R20, R20, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R21, R21, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R22, R22, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R23, R23, R60, CTRL_ALU(6)

    S_ISETP_U32_I       CMP_LE, P1, R13, 2048, CTRL_YLD(13)
    S_BRA               .p1_red_next, PRED_P1, CTRL_ALU(5)
    S_LOP3_I            R58, R14, 9, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .p1_red_next, PRED_P1, CTRL_ALU(5)
    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.p1_red_next:
    S_IADD3_I           R30, R30, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R13, CTRL_YLD(13)
    S_BRA               .p1_red_lp, PRED_P0, CTRL_ALU(5)

    ; --- Phase 4: Optional Fused RMSNorm ---
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R58, 0, CTRL_YLD(13)
    S_BRA               .p1_done, PRED_P0, CTRL_ALU(5)

    S_SHFL_BFLY         R58, R60, 16, CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 8,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 4,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 2,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 1,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)

    S_LOP3_I            R58, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R59, R0, 5, CTRL_ALU(6)
    S_SHL_I             R59, R59, 2, CTRL_ALU(6)
    S_STS               R59, 0, R60, CTRL_RD(1, 6), PRED_P1
    S_NOP               CTRL_WAIT(2, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_LDS               R36, R59, 0,  CTRL_WR(0, 6)
    S_LDS               R37, R59, 4,  CTRL_WR(1, 6)
    S_LDS               R38, R59, 8,  CTRL_WR(2, 6)
    S_LDS               R39, R59, 12, CTRL_WR(3, 6)
    S_LDS               R40, R59, 16, CTRL_WR(4, 6)
    S_LDS               R41, R59, 20, CTRL_WR(5, 6)
    S_NOP               CTRL_WAIT(0x3f, 1)
    S_FADD_R            R60, R36, R37, CTRL_ALU(6)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R40, R40, R41, CTRL_ALU(6)
    S_LDS               R42, R59, 24, CTRL_WR(0, 6)
    S_LDS               R43, R59, 28, CTRL_WR(1, 6)
    S_FADD_R            R60, R60, R38, CTRL_ALU(6)
    S_FADD_R            R60, R60, R40, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(3, 1)
    S_FADD_R            R42, R42, R43, CTRL_ALU(6)
    S_FADD_R            R60, R60, R42, CTRL_ALU(6)

    S_MOV_C0            R58, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R59, 0x1ac, CTRL_ALU(6)
    S_FFMA_R            R60, R60, R58, R59, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R61, R60, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)

    S_LOP3_I            R58, R14, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R58, 0, CTRL_YLD(13)

    S_ISETP_U32_I       CMP_GT, P0, R13, 2048, CTRL_YLD(13)
    S_BRA               .p1_rms_wide, PRED_P0, CTRL_ALU(5)

    S_SHL_I             R58, R0, 3, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .p1_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R46, R1, R62, R28, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43
    S_FADD_I            R36, R36, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R37, R37, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R38, R38, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R39, R39, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R40, R40, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R41, R41, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R42, R42, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R43, R43, 0x3f800000, CTRL_ALU(6), PRED_P4

    S_FMUL_R            R16, R16, R61, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R61, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R61, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R61, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R61, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R61, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R61, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R61, CTRL_ALU(6)

    S_FMUL_R            R16, R16, R36, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R37, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R38, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R39, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R40, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R41, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R42, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R43, CTRL_ALU(6)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R62, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .p1_done, PRED_PT, CTRL_ALU(5)

.p1_rms_wide:
    S_LOP3_I            R58, R14, 9, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R58, 0, CTRL_YLD(13)
    S_SEL_R             R24, R6, R4, P5, CTRL_ALU(1)
    S_SEL_R             R25, R7, R5, P5, CTRL_ALU(6)
    S_MOV_I             R30, 0, CTRL_ALU(6)
.p1_rms_wlp:
    S_SHL_I             R58, R0, 3, CTRL_ALU(6)
    S_IADD3_R           R58, R30, R58, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R58, R13, CTRL_YLD(13)
    S_BRA               .p1_rms_wnext, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R31, R58, 1, CTRL_ALU(6)

    S_IMAD_WIDE_U32_R   R36, R1, R31, R24, CTRL_ALU(6)
    S_LDG_E_128         R48, R36, 0, CTRL_WR(0, 6)
    S_IMAD_WIDE_U32_R   R46, R1, R31, R28, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(1, 6)
    S_NOP               CTRL_WAIT(3, 1)

    UNPACK_BF16_8       R48, R49, R50, R51, R16, R17, R18, R19, R20, R21, R22, R23
    UNPACK_BF16_8       R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43
    S_FADD_I            R36, R36, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R37, R37, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R38, R38, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R39, R39, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R40, R40, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R41, R41, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R42, R42, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R43, R43, 0x3f800000, CTRL_ALU(6), PRED_P4

    S_FMUL_R            R16, R16, R61, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R61, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R61, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R61, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R61, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R61, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R61, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R61, CTRL_ALU(6)

    S_FMUL_R            R16, R16, R36, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R37, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R38, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R39, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R40, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R41, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R42, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R43, CTRL_ALU(6)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.p1_rms_wnext:
    S_IADD3_I           R30, R30, 2048, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R13, CTRL_YLD(13)
    S_BRA               .p1_rms_wlp, PRED_P0, CTRL_ALU(5)

.p1_done:
TURBO_KERNEL_END ga100_ar_1shot_p2p_bf16


; ============================================================================
; 3. ga100_ar_prefill_hier_bf16
;    64-CTA 2-Level Dual-NUMA Hierarchical BF16 Prefill AllReduce
;    - tp == 2 : direct 64-CTA Dual-NUMA upload -> barrier -> FP32 sum -> BF16 store
;    - tp == 4 : local-NUMA Owner-CTA (owner = cta & 3) Reduce-Scatter + AllGather
;    - tp == 8 : 2-Level Dual-NUMA Hierarchical Owner-CTA (ranks 0..3 on ar_s0,
;                ranks 4..7 on ar_s1; ONLY socket owners merge 2-way across xGMI ->
;                32x less cross-NUMA traffic!, then broadcast 100% NUMA-locally!)
;    c0[0x160] src_va, [0x168] dst_va, [0x170] ar_s0_va, [0x178] ar_s1_va,
;    [0x180] ar_seq_va, [0x188] total_vecs, [0x18c] q_vecs, [0x190] r_vecs,
;    [0x194] chunk_vecs (<= 2048 -> 32 KiB), [0x198] rank, [0x19c] tp,
;    [0x1a0] numa_mask, [0x1a4] my_numa
; ============================================================================
TURBO_KERNEL ga100_ar_prefill_hier_bf16
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 6)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 6)
    S_MOV_I             R1,  1,          CTRL_ALU(6)

    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; ar_s0_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)         ; ar_s1_va
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)

    S_MOV_C0            R26, 0x18c, CTRL_ALU(1)         ; q_vecs
    S_MOV_C0            R27, 0x190, CTRL_ALU(1)         ; r_vecs
    S_MOV_C0            R28, 0x194, CTRL_ALU(1)         ; chunk_vecs
    S_MOV_C0            R11, 0x198, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x19c, CTRL_ALU(1)         ; tp
    S_MOV_C0            R56, 0x1a0, CTRL_ALU(1)         ; numa_mask
    S_MOV_C0            R57, 0x1a4, CTRL_ALU(6)         ; my_numa

    S_NOP               CTRL_WAIT(3, 1)

    ; Compute this CTA's slice: [cta_base_vec, cta_base_vec + cta_vecs)
    S_ISETP_U32_R       CMP_LT, P0, R15, R27, CTRL_YLD(13) ; cta < r_vecs
    S_IADD3_I           R29, R26, 1, RZ, CTRL_ALU(6)
    S_SEL_R             R29, R29, R26, P0, CTRL_ALU(6)  ; cta_vecs
    S_ISETP_U32_I       CMP_EQ, P1, R29, 0, CTRL_YLD(13)
    S_BRA               .ph_done, PRED_P1, CTRL_ALU(5)

    S_SEL_R             R58, R15, R27, P0, CTRL_ALU(6)  ; min(cta, r_vecs)
    S_IMAD_R            R58, R15, R26, R58, CTRL_ALU(6) ; cta_base_vec
    S_SHL_I             R59, R58, 4, CTRL_ALU(6)        ; cta_base_bytes (NOTE: fits 32-bit for <256M BF16)
    ; Use 64-bit wide multiply for safety on huge prefills:
    S_IMAD_WIDE_U32_I   R2,  R58, 16, R2, CTRL_ALU(6)   ; src_va += cta_base_vec * 16
    S_IMAD_WIDE_U32_I   R4,  R58, 16, R4, CTRL_ALU(6)   ; dst_va += cta_base_vec * 16

    ; ar_seq_ptr = ar_seq_va + cta * 4
    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(2, 6)

    ; chunk_bytes = chunk_vecs * 16 (R63)
    S_SHL_I             R63, R28, 4, CTRL_ALU(6)

    ; Determine my_ar (R52:R53) and other_ar (R54:R55) based on my_numa
    S_ISETP_U32_I       CMP_NE, P6, R57, 0, CTRL_YLD(13)
    S_SEL_R             R52, R24, R6,  P6, CTRL_ALU(1)  ; my_ar
    S_SEL_R             R53, R25, R7,  P6, CTRL_ALU(1)
    S_SEL_R             R54, R6,  R24, P6, CTRL_ALU(1)  ; other_ar
    S_SEL_R             R55, R7,  R25, P6, CTRL_ALU(6)

    ; lrank = rank & 3 (R61), local_tp = (tp == 8 ? 4 : tp) (R62)
    S_LOP3_I            R61, R11, 3, LOP3_AND, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R12, 8, CTRL_YLD(13)
    S_MOV_I             R62, 4, CTRL_ALU(6)
    S_SEL_R             R62, R62, R12, P5, CTRL_ALU(6)  ; local_tp (2 for TP2, 4 for TP4/TP8)

    ; cta_up_stride = local_tp * chunk_bytes (R60)
    S_IMAD_R            R60, R62, R63, RZ, CTRL_ALU(6)

    ; Wait seq (bar2)
    S_NOP               CTRL_WAIT(4, 1)
    S_MOV_I             R30, 0, CTRL_ALU(6)             ; off_vec = 0

.ph_chunk_lp:
    ; cnt = min(cta_vecs - off_vec, chunk_vecs) -> R31
    S_ISUB_R            R58, R29, R30, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R58, R28, CTRL_YLD(13)
    S_SEL_R             R31, R28, R58, P0, CTRL_ALU(6)  ; cnt_vecs

    ; seq += 1; select double-buffered slot0 / slot1
    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R58, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R58, 0, CTRL_YLD(13)
    S_MOV_I             R48, PRE_UP0_OFF,  CTRL_ALU(1)
    S_MOV_I             R48, PRE_UP1_OFF,  CTRL_ALU(1), PRED_P0
    S_MOV_I             R49, PRE_FIN0_OFF, CTRL_ALU(1)
    S_MOV_I             R49, PRE_FIN1_OFF, CTRL_ALU(1), PRED_P0
    S_MOV_I             R50, PRE_OUT0_OFF, CTRL_ALU(1)
    S_MOV_I             R50, PRE_OUT1_OFF, CTRL_ALU(6), PRED_P0

    ; my_up_cta = my_ar + up_off + cta * cta_up_stride
    S_IMAD_R            R58, R15, R60, R48, CTRL_ALU(6) ; up_cta_off
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; my_up_cta
    S_IMAD_WIDE_U32_R   R46, R61, R63, R46, CTRL_ALU(6) ; my_up_slot = my_up_cta + lrank*chunk_bytes

    ; --- Step 1: 2x-Pipelined Upload src[off_vec .. off_vec+cnt) -> my_up_slot ---
    S_MOV_R             R44, R0, CTRL_ALU(6)            ; v = tid
.ph_up_lp2:
    S_IADD3_I           R45, R44, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R45, R31, CTRL_YLD(13)
    S_BRA               .ph_up_tail, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IADD3_R           R59, R30, R45, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R2, CTRL_WAIT(0x04, 6) ; wait B2 before overwriting R36 & R32..R35
    S_IMAD_WIDE_U32_I   R38, R59, 16, R2, CTRL_WAIT(0x08, 6) ; wait B3 before overwriting R38 & R40..R43
    S_LDG_E_128         R32, R36, 0, CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_LDG_E_128         R40, R38, 0, CTRL_WR_RD_WAIT(1, 5, 0, 6)
    S_IMAD_WIDE_U32_I   R36, R44, 16, R46, CTRL_WAIT(0x10, 6) ; wait LDG0 addr rd bar4
    S_IMAD_WIDE_U32_I   R38, R45, 16, R46, CTRL_WAIT(0x20, 6) ; wait LDG1 addr rd bar5
    S_STG_E_128_STRONG_SYS R36, 0, R32, CTRL_RD_WAIT(2, 0x01, 6)
    S_STG_E_128_STRONG_SYS R38, 0, R40, CTRL_RD_WAIT(3, 0x02, 6)
    S_IADD3_I           R44, R44, 512, RZ, CTRL_ALU(6)
    S_BRA               .ph_up_lp2, PRED_PT, CTRL_ALU(5)
.ph_up_tail:
    S_NOP               CTRL_WAIT(0x0c, 1)
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .ph_up_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_IMAD_WIDE_U32_I   R38, R44, 16, R46, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_STG_E_128_STRONG_SYS R38, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.ph_up_done:
    S_MEMBAR_ALL_SYS    CTRL_WAIT(0x0c, 5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Thread 0 writes my_ar + cta*2048 + lrank*64 = seq
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_flag_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R58, R61, 64, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1, R58, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.ph_flag_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Branch: tp == 2 direct path vs tp >= 4 Owner-CTA hierarchical path
    S_ISETP_U32_I       CMP_EQ, P0, R12, 2, CTRL_YLD(13)
    S_BRA               .ph_tp2_direct, PRED_P0, CTRL_ALU(5)

    ; === TP4 & TP8 Hierarchical Owner-CTA Path ===
    ; socket_owner = cta & 3; am I socket owner? (lrank == (cta & 3))
    S_LOP3_I            R58, R15, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_EQ, P2, R61, R58, CTRL_YLD(13)
    S_BRA               .ph_owner_path, PRED_P2, CTRL_ALU(5)

    ; --- Non-Owner: Poll my_ar flag_fin (line 8 = +512), copy my_ar out_slot -> dst_va ---
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_non_wait_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 512, RZ, CTRL_ALU(6)  ; line 8 = flag_fin
    S_IMAD_WIDE_U32_R   R46, R1, R58, R52, CTRL_ALU(6)
.ph_non_poll:
    S_LDG_E_STRONG_SYS  R59, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .ph_non_poll, PRED_P1, CTRL_ALU(5)
.ph_non_wait_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Copy my_ar + out_off + cta*chunk_bytes -> dst_va + (off_vec + v)*16
    S_IMAD_R            R58, R15, R63, R50, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; my_out_slot
    S_MOV_R             R44, R0, CTRL_ALU(6)
.ph_non_cp2:
    S_IADD3_I           R45, R44, 256, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GE, P0, R45, R31, CTRL_YLD(13)
    S_BRA               .ph_non_cp_tail, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R44, 16, R46, CTRL_WAIT(0x04, 6)
    S_IMAD_WIDE_U32_I   R38, R45, 16, R46, CTRL_WAIT(0x08, 6)
    S_LDG_E_128_STRONG_SYS R32, R36, 0, CTRL_WR_RD_WAIT(0, 4, 0, 6)
    S_LDG_E_128_STRONG_SYS R40, R38, 0, CTRL_WR_RD_WAIT(1, 5, 0, 6)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IADD3_R           R59, R30, R45, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R4, CTRL_WAIT(0x10, 6)
    S_IMAD_WIDE_U32_I   R38, R59, 16, R4, CTRL_WAIT(0x20, 6)
    S_STG_E_128         R36, 0, R32, CTRL_RD_WAIT(2, 0x01, 6)
    S_STG_E_128         R38, 0, R40, CTRL_RD_WAIT(3, 0x02, 6)
    S_IADD3_I           R44, R44, 512, RZ, CTRL_ALU(6)
    S_BRA               .ph_non_cp2, PRED_PT, CTRL_ALU(5)
.ph_non_cp_tail:
    S_NOP               CTRL_WAIT(0x0c, 1)
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .ph_chunk_next, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R44, 16, R46, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R36, 0, CTRL_WR(0, 6)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R58, 16, R4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_STG_E_128         R38, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .ph_chunk_next, PRED_PT, CTRL_ALU(5)

.ph_owner_path:
    ; --- Socket Owner: Poll 4 local ranks' flags in my_ar ---
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_own_poll_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; my_flag_cta
    S_MOV_I             R44, 0, CTRL_ALU(6)
.ph_own_poll_r:
    S_IMAD_WIDE_U32_I   R36, R44, 64, R46, CTRL_ALU(6)
.ph_own_spin_r:
    S_LDG_E_STRONG_SYS  R59, R36, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .ph_own_spin_r, PRED_P1, CTRL_ALU(5)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R44, 4, CTRL_YLD(13)
    S_BRA               .ph_own_poll_r, PRED_P1, CTRL_ALU(5)
.ph_own_poll_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Reduce 4 local ranks in my_ar + up_off + cta*cta_up_stride
    ; For TP4: write directly to dst_va AND my_ar + out_off + cta*chunk_bytes!
    ; For TP8: write socket partial to my_ar + fin_off + cta*chunk_bytes!
    S_IMAD_R            R58, R15, R60, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; my_up_cta
    S_ISETP_U32_I       CMP_EQ, P5, R12, 8, CTRL_YLD(13)
    S_SEL_R             R58, R49, R50, P5, CTRL_ALU(6)  ; TP8->fin_off, TP4->out_off
    S_IMAD_R            R58, R15, R63, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R58, R1,  R58, R52, CTRL_ALU(6) ; wait: R58:R59 = out_or_fin_ptr!
    ; Use R44 = v loop, keep out_or_fin_ptr in R36:R37? No, R36..R43 used by unpack!
    ; Store out_or_fin_ptr in smem[64..68] or recompute cheaply (2 cycles)! Recompute is 2 cycles!
    S_MOV_R             R44, R0, CTRL_ALU(6)            ; v = tid
.ph_own_red_lp:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .ph_own_red_done, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(6)             ; lr = 0..3
.ph_own_lr_lp:
    S_IMAD_WIDE_U32_R   R36, R45, R63, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R44, 16,  R36, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R36, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_IADD3_I           R45, R45, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R45, 4, CTRL_YLD(13)
    S_BRA               .ph_own_lr_lp, PRED_P1, CTRL_ALU(5)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    ; Write to my_ar + (TP8 ? fin_off : out_off) + cta*chunk_bytes + v*16
    S_ISETP_U32_I       CMP_EQ, P5, R12, 8, CTRL_YLD(13)
    S_SEL_R             R58, R49, R50, P5, CTRL_ALU(6)
    S_IMAD_R            R58, R15, R63, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R36, R1,  R58, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R44, 16,  R36, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R36, 0, R32, CTRL_RD(1, 6)
    ; If TP4 (!P5), ALSO write straight to local dst_va!
    S_BRA               .ph_own_skip_dst, PRED_P5, CTRL_ALU(5)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R58, 16, R4, CTRL_ALU(6)
    S_STG_E_128         R38, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
.ph_own_skip_dst:
    S_NOP               CTRL_WAIT(2, 1)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .ph_own_red_lp, PRED_PT, CTRL_ALU(5)

.ph_own_red_done:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; If TP4 (!P5): signal my_ar flag_fin (+512) and finish chunk!
    S_ISETP_U32_I       CMP_EQ, P5, R12, 8, CTRL_YLD(13)
    S_BRA               .ph_tp8_xnuma, PRED_P5, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_own_bcast_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.ph_own_bcast_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .ph_chunk_next, PRED_PT, CTRL_ALU(5)

.ph_tp8_xnuma:
    ; --- TP8 Step 2: 2-Way Cross-NUMA Socket Owner Merge (ONLY 1 remote read!) ---
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_xnuma_wait_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 576, RZ, CTRL_ALU(6)  ; line 9 = flag_xnuma
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; my_ar flag_xnuma
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R54, CTRL_ALU(6) ; other_ar flag_xnuma
.ph_xnuma_spin:
    S_LDG_E_STRONG_SYS  R59, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .ph_xnuma_spin, PRED_P1, CTRL_ALU(5)
.ph_xnuma_wait_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Merge my_ar.fin + other_ar.fin -> dst_va AND my_ar.out (broadcast to 3 local peers!)
    S_IMAD_R            R58, R15, R63, R49, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; my_fin
    S_MOV_R             R44, R0, CTRL_ALU(6)
.ph_xnuma_lp:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .ph_xnuma_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_WIDE_U32_I   R36, R44, 16, R46, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R36, 0, CTRL_WR(0, 6)
    S_IMAD_R            R58, R15, R63, R49, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R38, R1,  R58, R54, CTRL_ALU(6) ; other_fin
    S_IMAD_WIDE_U32_I   R38, R44, 16,  R38, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23
    S_LDG_E_128_STRONG_SYS R32, R38, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59

    ; Write to my_ar.out (NUMA-local) AND local dst_va
    S_IMAD_R            R58, R15, R63, R50, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R36, R1,  R58, R52, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R44, 16,  R36, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R36, 0, R32, CTRL_RD(1, 6)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R58, 16, R4, CTRL_ALU(6)
    S_STG_E_128         R38, 0, R32, CTRL_RD(2, 6)
    S_NOP               CTRL_WAIT(6, 1)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .ph_xnuma_lp, PRED_PT, CTRL_ALU(5)

.ph_xnuma_done:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_xnuma_sig_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 512, RZ, CTRL_ALU(6)  ; line 8 = flag_fin
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.ph_xnuma_sig_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .ph_chunk_next, PRED_PT, CTRL_ALU(5)

.ph_tp2_direct:
    ; === TP2 Direct Path ===
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_tp2_poll_done, PRED_P0, CTRL_ALU(5)
    ; Poll peer rank (1 - rank) using numa_mask
    S_LOP3_I            R45, R11, 1, LOP3_XOR, CTRL_ALU(6) ; peer_rank
    S_ISETP_U32_I       CMP_EQ, P2, R45, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R58, R56, 1, CTRL_ALU(6)
    S_SEL_R             R58, R56, R58, P2, CTRL_ALU(6)
    S_LOP3_I            R58, R58, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R58, 0, CTRL_YLD(13)
    S_SEL_R             R46, R24, R6, P3, CTRL_ALU(1)
    S_SEL_R             R47, R25, R7, P3, CTRL_ALU(6)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R58, R45, 64, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R46, CTRL_ALU(6)
.ph_tp2_spin:
    S_LDG_E_STRONG_SYS  R59, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .ph_tp2_spin, PRED_P1, CTRL_ALU(5)
.ph_tp2_poll_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Sum own src + peer slot
    S_LOP3_I            R45, R11, 1, LOP3_XOR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R45, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R58, R56, 1, CTRL_ALU(6)
    S_SEL_R             R58, R56, R58, P2, CTRL_ALU(6)
    S_LOP3_I            R58, R58, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R58, 0, CTRL_YLD(13)
    S_SEL_R             R46, R24, R6, P3, CTRL_ALU(1)
    S_SEL_R             R47, R25, R7, P3, CTRL_ALU(6)
    S_IMAD_R            R58, R15, R60, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R45, R63, R46, CTRL_ALU(6) ; peer_slot

    S_MOV_R             R44, R0, CTRL_ALU(6)
.ph_tp2_lp:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .ph_chunk_next, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_IMAD_WIDE_U32_I   R38, R44, 16, R46, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23
    S_LDG_E_128_STRONG_SYS R32, R38, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R4, CTRL_ALU(6)
    S_STG_E_128         R36, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .ph_tp2_lp, PRED_PT, CTRL_ALU(5)

.ph_chunk_next:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_R           R30, R30, R31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R29, CTRL_YLD(13)
    S_BRA               .ph_chunk_lp, PRED_P0, CTRL_ALU(5)

    ; Save final seq back to ar_seq_ptr (thread 0)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ph_done, PRED_P0, CTRL_ALU(5)
    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.ph_done:
TURBO_KERNEL_END ga100_ar_prefill_hier_bf16


; ============================================================================
; 4. ga100_ar_prefill_p2p_bf16
;    64-CTA Push-Only BAR1 P2P Mesh BF16 Prefill AllReduce (ZERO PCIe reads!)
;    - tp == 2 : full-duplex push to peer's BAR1 HBM2e + 100% local sum
;    - tp >= 4 : Owner-CTA (owner = cta & (tp-1)) Push-Only Reduce-Scatter
;                + Owner Push-Only AllGather into peers' local HBM2e!
; ============================================================================
TURBO_KERNEL ga100_ar_prefill_p2p_bf16
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 6)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 6)
    S_MOV_I             R1,  1,          CTRL_ALU(6)

    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; peer_table_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)         ; my_mb_va
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)

    S_MOV_C0            R26, 0x18c, CTRL_ALU(1)         ; q_vecs
    S_MOV_C0            R27, 0x190, CTRL_ALU(1)         ; r_vecs
    S_MOV_C0            R28, 0x194, CTRL_ALU(1)         ; chunk_vecs (<= 1024 -> 16 KiB)
    S_MOV_C0            R11, 0x198, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x19c, CTRL_ALU(6)         ; tp

    S_NOP               CTRL_WAIT(3, 1)

    S_ISETP_U32_R       CMP_LT, P0, R15, R27, CTRL_YLD(13)
    S_IADD3_I           R29, R26, 1, RZ, CTRL_ALU(6)
    S_SEL_R             R29, R29, R26, P0, CTRL_ALU(6)  ; cta_vecs
    S_ISETP_U32_I       CMP_EQ, P1, R29, 0, CTRL_YLD(13)
    S_BRA               .pp_done, PRED_P1, CTRL_ALU(5)

    S_SEL_R             R58, R15, R27, P0, CTRL_ALU(6)
    S_IMAD_R            R58, R15, R26, R58, CTRL_ALU(6) ; cta_base_vec
    S_IMAD_WIDE_U32_I   R2,  R58, 16, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4,  R58, 16, R4, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R8,  R15, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(2, 6)

    S_SHL_I             R63, R28, 4, CTRL_ALU(6)        ; chunk_bytes
    S_IMAD_R            R60, R12, R63, RZ, CTRL_ALU(6)  ; cta_up_stride = tp * chunk_bytes

    ; owner = cta & (tp - 1) -> R61
    S_IADD3_I           R58, R12, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R61, R15, R58, LOP3_AND, CTRL_ALU(6)

    ; Preload owner_mb (R52:R53) for TP4+, or peer_mb (1^rank) for TP2!
    S_ISETP_U32_I       CMP_EQ, P5, R12, 2, CTRL_YLD(13)
    S_LOP3_I            R58, R11, 1, LOP3_XOR, CTRL_ALU(6)
    S_SEL_R             R58, R58, R61, P5, CTRL_ALU(6)  ; target_rank (peer for TP2, owner for TP4+)
    S_IMAD_WIDE_U32_I   R46, R58, 8, R6, CTRL_ALU(6)
    S_LDG_E_64          R52, R46, 0, CTRL_WR(3, 6)      ; target_mb -> R52:R53

    S_NOP               CTRL_WAIT(0x0c, 1)              ; wait seq (bar2) + target_mb (bar3)
    S_MOV_I             R30, 0, CTRL_ALU(6)             ; off_vec = 0

.pp_chunk_lp:
    S_ISUB_R            R58, R29, R30, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P0, R58, R28, CTRL_YLD(13)
    S_SEL_R             R31, R28, R58, P0, CTRL_ALU(6)

    S_IADD3_I           R10, R10, 1, RZ, CTRL_ALU(6)
    S_LOP3_I            R58, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R58, 0, CTRL_YLD(13)
    S_MOV_I             R48, P2P_UP0_OFF,  CTRL_ALU(1)
    S_MOV_I             R48, P2P_UP1_OFF,  CTRL_ALU(1), PRED_P0
    S_MOV_I             R49, P2P_FIN0_OFF, CTRL_ALU(1)
    S_MOV_I             R49, P2P_FIN1_OFF, CTRL_ALU(6), PRED_P0

    S_ISETP_U32_I       CMP_EQ, P5, R12, 2, CTRL_YLD(13)
    S_BRA               .pp_tp2, PRED_P5, CTRL_ALU(5)

    ; === TP >= 4 Owner-CTA Push-Only RS + AG ===
    S_ISETP_U32_R       CMP_EQ, P2, R11, R61, CTRL_YLD(13)
    S_BRA               .pp_owner, PRED_P2, CTRL_ALU(5)

    ; --- Non-Owner: Push src -> owner_mb + up_off + cta*cta_up_stride + rank*chunk_bytes ---
    S_IMAD_R            R58, R15, R60, R48, CTRL_ALU(6)
    S_IMAD_R            R58, R11, R63, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; owner_up_slot
    S_MOV_R             R44, R0, CTRL_ALU(6)
.pp_non_up:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .pp_non_up_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_IMAD_WIDE_U32_I   R38, R44, 16, R46, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_STG_E_128_STRONG_SYS R38, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .pp_non_up, PRED_PT, CTRL_ALU(5)

.pp_non_up_done:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .pp_non_wait_done, PRED_P0, CTRL_ALU(5)
    ; Push flag_up to owner_mb + cta*2048 + rank*64
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R59, R11, 64, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R59, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    ; Poll LOCAL my_mb_va + cta*2048 + 512 (flag_fin)
    S_IADD3_I           R59, R58, 512, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R59, R24, CTRL_ALU(6)
.pp_non_spin:
    S_LDG_E_STRONG_SYS  R59, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .pp_non_spin, PRED_P1, CTRL_ALU(5)
.pp_non_wait_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Copy LOCAL my_mb_va + fin_off + cta*chunk_bytes -> dst_va
    S_IMAD_R            R58, R15, R63, R49, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R24, CTRL_ALU(6)
    S_MOV_R             R44, R0, CTRL_ALU(6)
.pp_non_cp:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .pp_chunk_next, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R44, 16, R46, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R36, 0, CTRL_WR(0, 6)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R58, 16, R4, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_STG_E_128         R38, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .pp_non_cp, PRED_PT, CTRL_ALU(5)

.pp_owner:
    ; --- Owner: Poll LOCAL my_mb flags for all p != rank ---
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .pp_own_poll_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R24, CTRL_ALU(6)
    S_MOV_I             R44, 0, CTRL_ALU(6)
.pp_own_poll_r:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .pp_own_poll_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R44, 64, R46, CTRL_ALU(6)
.pp_own_spin:
    S_LDG_E_STRONG_SYS  R59, R36, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .pp_own_spin, PRED_P1, CTRL_ALU(5)
.pp_own_poll_skip:
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .pp_own_poll_r, PRED_P1, CTRL_ALU(5)
.pp_own_poll_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Reduce 100% locally from my_mb_va + up_off + cta*cta_up_stride + own src_va,
    ; store to local dst_va AND push to every peer's fin_slot!
    S_IMAD_R            R58, R15, R60, R48, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R24, CTRL_ALU(6) ; my_up_cta
    S_IMAD_R            R57, R15, R63, R49, CTRL_ALU(6) ; fin_cta_off
    S_MOV_R             R44, R0, CTRL_ALU(6)
.pp_own_red_lp:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .pp_own_red_done, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(6)
.pp_own_p_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R45, R11, CTRL_YLD(13)
    S_BRA               .pp_own_p_self, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R36, R45, R63, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R44, 16,  R36, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R36, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .pp_own_p_acc, PRED_PT, CTRL_ALU(5)
.pp_own_p_self:
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
.pp_own_p_acc:
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_IADD3_I           R45, R45, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R45, R12, CTRL_YLD(13)
    S_BRA               .pp_own_p_lp, PRED_P1, CTRL_ALU(5)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    ; Write own dst_va
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R4, CTRL_ALU(6)
    S_STG_E_128         R36, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    ; Push to every peer's fin_slot
    S_MOV_I             R45, 0, CTRL_ALU(6)
.pp_own_push_fin:
    S_ISETP_U32_R       CMP_EQ, P2, R45, R11, CTRL_YLD(13)
    S_BRA               .pp_own_pf_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R45, 8, R6, CTRL_ALU(6)
    S_LDG_E_64          R38, R36, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R38, R1,  R57, R38, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R38, R44, 16,  R38, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R38, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.pp_own_pf_skip:
    S_IADD3_I           R45, R45, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R45, R12, CTRL_YLD(13)
    S_BRA               .pp_own_push_fin, PRED_P1, CTRL_ALU(5)

    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .pp_own_red_lp, PRED_PT, CTRL_ALU(5)

.pp_own_red_done:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .pp_own_sig_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IADD3_I           R58, R58, 512, RZ, CTRL_ALU(6)
    S_MOV_I             R45, 0, CTRL_ALU(6)
.pp_own_sig_p:
    S_ISETP_U32_R       CMP_EQ, P2, R45, R11, CTRL_YLD(13)
    S_BRA               .pp_own_sp_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R36, R45, 8, R6, CTRL_ALU(6)
    S_LDG_E_64          R38, R36, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R38, R1, R58, R38, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R38, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.pp_own_sp_skip:
    S_IADD3_I           R45, R45, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R45, R12, CTRL_YLD(13)
    S_BRA               .pp_own_sig_p, PRED_P1, CTRL_ALU(5)
.pp_own_sig_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .pp_chunk_next, PRED_PT, CTRL_ALU(5)

.pp_tp2:
    ; === TP2 Full-Duplex Push-Only BAR1 ===
    ; Push own chunk -> peer_mb (R52:R53) + up_off + cta*cta_up_stride + rank*chunk_bytes
    S_IMAD_R            R58, R15, R60, R48, CTRL_ALU(6)
    S_IMAD_R            R58, R11, R63, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R52, CTRL_ALU(6) ; peer_slot_for_me
    S_MOV_R             R44, R0, CTRL_ALU(6)
.pp_tp2_up:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .pp_tp2_up_done, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_IMAD_WIDE_U32_I   R38, R44, 16, R46, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    S_STG_E_128_STRONG_SYS R38, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .pp_tp2_up, PRED_PT, CTRL_ALU(5)

.pp_tp2_up_done:
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .pp_tp2_sync_done, PRED_P0, CTRL_ALU(5)
    ; Push flag to peer_mb + cta*2048 + rank*64
    S_IMAD_I            R58, R15, 2048, RZ, CTRL_ALU(6)
    S_IMAD_I            R59, R11, 64, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R59, R52, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    ; Poll LOCAL my_mb_va + cta*2048 + (1^rank)*64
    S_LOP3_I            R45, R11, 1, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_I            R59, R45, 64, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R59, R24, CTRL_ALU(6)
.pp_tp2_spin:
    S_LDG_E_STRONG_SYS  R59, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .pp_tp2_spin, PRED_P1, CTRL_ALU(5)
.pp_tp2_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Sum own src_va + LOCAL my_mb_va[1^rank] -> dst_va
    S_LOP3_I            R45, R11, 1, LOP3_XOR, CTRL_ALU(6)
    S_IMAD_R            R58, R15, R60, R48, CTRL_ALU(6)
    S_IMAD_R            R58, R45, R63, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R58, R24, CTRL_ALU(6) ; my_local_peer_slot
    S_MOV_R             R44, R0, CTRL_ALU(6)
.pp_tp2_red:
    S_ISETP_U32_R       CMP_GE, P0, R44, R31, CTRL_YLD(13)
    S_BRA               .pp_chunk_next, PRED_P0, CTRL_ALU(5)
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R2, CTRL_ALU(6)
    S_LDG_E_128         R32, R36, 0, CTRL_WR(0, 6)
    S_IMAD_WIDE_U32_I   R38, R44, 16, R46, CTRL_ALU(6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23
    S_LDG_E_128_STRONG_SYS R32, R38, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IADD3_R           R58, R30, R44, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R36, R58, 16, R4, CTRL_ALU(6)
    S_STG_E_128         R36, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_IADD3_I           R44, R44, 256, RZ, CTRL_ALU(6)
    S_BRA               .pp_tp2_red, PRED_PT, CTRL_ALU(5)

.pp_chunk_next:
    S_BAR_SYNC          CTRL_ALU(6)
    S_IADD3_R           R30, R30, R31, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R30, R29, CTRL_YLD(13)
    S_BRA               .pp_chunk_lp, PRED_P0, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .pp_done, PRED_P0, CTRL_ALU(5)
    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.pp_done:
TURBO_KERNEL_END ga100_ar_prefill_p2p_bf16


; ============================================================================
; 5. ga100_ar_mcta_sysmem_bf16
;    8-CTA Cooperative Auto-NUMA Dual-Socket Fused AllReduce + Residual + RMSNorm
;    grid = (8, num_tokens, 1) [num_tokens=1..16], block = (128, 1, 1), regs = 72, smem = 1024
;    Supports ALL dim <= 8192 (dim % 8 == 0) in 1 register-resident pass (zero res reload!).
;    flags: bit0=add_res, bit1=do_rms, bit2=gemma_plus1, bit3=write_ar_to_res
; ============================================================================
TURBO_KERNEL ga100_ar_mcta_sysmem_bf16
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 6)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 6)
    S_S2R               R30, SR_CTAID_Y, CTRL_WR(2, 6)
    S_MOV_I             R1,  1,          CTRL_ALU(1)
    S_MOV_I             R64, DEC_RANK_STRIDE, CTRL_ALU(6)

    ; Load scalar params
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x1b0, CTRL_ALU(1)         ; tp
    S_MOV_C0            R14, 0x1b4, CTRL_ALU(1)         ; flags
    S_MOV_C0            R56, 0x1b8, CTRL_ALU(1)         ; numa_mask
    S_MOV_C0            R57, 0x1c4, CTRL_ALU(6)         ; my_numa

    ; Load pointers
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; res_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)         ; gamma_va
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R52, 0x180, CTRL_ALU(1)         ; ar_s0_va
    S_MOV_C0            R53, 0x184, CTRL_ALU(1)
    S_MOV_C0            R54, 0x188, CTRL_ALU(1)         ; ar_s1_va
    S_MOV_C0            R55, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x190, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x194, CTRL_ALU(1)
    S_MOV_C0            R62, 0x198, CTRL_ALU(1)         ; ar_mcta_va
    S_MOV_C0            R63, 0x19c, CTRL_ALU(6)

    ; Wait tid (bar0), cta_g (bar1), tok (bar2)
    S_NOP               CTRL_WAIT(7, 1)

    ; lin_cta (R65) = tok * 8 + cta_g
    S_SHL_I             R65, R30, 3, CTRL_ALU(6)
    S_IADD3_R           R65, R65, R15, RZ, CTRL_ALU(6)

    ; Load seq = ar_seq_va[lin_cta]
    S_IMAD_WIDE_U32_I   R8,  R65, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(2, 6)

    ; Compute slice [my_start, my_start + my_count) for cta_g in 0..7
    S_MOV_C0            R58, 0x1a4, CTRL_ALU(1)         ; q_vecs
    S_MOV_C0            R59, 0x1a8, CTRL_ALU(6)         ; r_vecs
    S_ISETP_U32_R       CMP_LT, P0, R15, R59, CTRL_YLD(13)
    S_IADD3_I           R13, R58, 1, RZ, CTRL_ALU(6)
    S_SEL_R             R13, R13, R58, P0, CTRL_ALU(6)  ; my_count
    S_SEL_R             R59, RZ,  R59, P0, CTRL_ALU(6)  ; addend = (cta_g < r_vecs) ? 0 : r_vecs
    S_IMAD_R            R58, R15, R13, R59, CTRL_ALU(6) ; my_start
    S_ISETP_U32_R       CMP_LT, P5, R0, R13, CTRL_YLD(13) ; P5 = valid_thread (tid < my_count)
    S_IADD3_R           R31, R58, R0, RZ, CTRL_ALU(6)   ; vec_idx = my_start + tid
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)        ; elem_bytes = vec_idx * 16

    ; Row pointers = base + tok * (dim * 2)
    S_MOV_C0            R58, 0x1a0, CTRL_ALU(6)         ; dim
    S_SHL_I             R58, R58, 1, CTRL_ALU(6)        ; dim_bytes
    S_IMAD_WIDE_U32_R   R2,  R30, R58, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R4,  R30, R58, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R6,  R30, R58, R6, CTRL_ALU(6)

    ; Wait seq (bar2) and seq += 1
    S_IADD3_I           R10, R10, 1, RZ, CTRL_WAIT(4, 6)
    S_LOP3_I            R59, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R59, 0, CTRL_YLD(13)

    ; mcta_tok_slot_va (R62:R63) = ar_mcta_va + ((tok * 2) + (seq & 1)) * 512
    S_SHL_I             R58, R30, 1, CTRL_ALU(6)
    S_IADD3_R           R58, R58, R59, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R62, R58, 512, R62, CTRL_ALU(6)

    ; Cross-GPU data slot = (slot ? MCTA_SYS_SLOT1_OFF : MCTA_SYS_SLOT0_OFF) + tok * DEC_CTA_STRIDE
    S_MOV_I             R58, MCTA_SYS_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R58, MCTA_SYS_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_IMAD_I            R58, R30, DEC_CTA_STRIDE, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R24, R1,  R58, R52, CTRL_ALU(6) ; ar_s0_tok_slot
    S_IMAD_WIDE_U32_R   R26, R1,  R58, R54, CTRL_ALU(6) ; ar_s1_tok_slot

    ; Cross-GPU flag base = ar_s*_va + MCTA_FLAG_OFF + lin_cta * 512
    S_MOV_I             R58, MCTA_FLAG_OFF, CTRL_ALU(6)
    S_IMAD_I            R58, R65, 512, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R52, R1,  R58, R52, CTRL_ALU(6) ; ar_s0_flag_base
    S_IMAD_WIDE_U32_R   R54, R1,  R58, R54, CTRL_ALU(6) ; ar_s1_flag_base

    ; P6 = (my_numa != 0)
    S_ISETP_U32_I       CMP_NE, P6, R57, 0, CTRL_YLD(13)

    ; --- Phase 1: Upload own slice -> NUMA-local slot (single pass, cached in R48..R51!) ---
    S_BRA               .ms_up_done, PRED_NP5, CTRL_ALU(5)
    S_SEL_R             R46, R26, R24, P6, CTRL_ALU(1)
    S_SEL_R             R47, R27, R25, P6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R11, R64, R46, CTRL_ALU(6) ; my_slot_base
    S_IMAD_WIDE_U32_R   R36, R1,  R31, R2,  CTRL_ALU(6) ; src_ptr
    S_IMAD_WIDE_U32_R   R38, R1,  R31, R46, CTRL_ALU(6) ; dst_slot_ptr
    S_LDG_E_128         R48, R36, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_STG_E_128_STRONG_SYS R38, 0, R48, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.ms_up_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 2: Per-(tok, cta_g) cross-GPU monotonic flag barrier ---
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ms_sync_done, PRED_P0, CTRL_ALU(5)

    S_SEL_R             R46, R54, R52, P6, CTRL_ALU(1)
    S_SEL_R             R47, R55, R53, P6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R11, 64, R46, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

    S_MOV_I             R44, 0,   CTRL_ALU(1)
    S_MOV_R             R45, R56, CTRL_ALU(6)
.ms_poll_rank:
    S_LOP3_I            R58, R45, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R58, 0, CTRL_YLD(13)
    S_SEL_R             R46, R54, R52, P2, CTRL_ALU(1)
    S_SEL_R             R47, R55, R53, P2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R46, R44, 64, R46, CTRL_ALU(6)
.ms_poll_spin:
    S_LDG_E_STRONG_SYS  R58, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R58, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .ms_poll_spin, PRED_P1, CTRL_ALU(5)

    S_SHF_R_U32_I       R45, R45, 1, CTRL_ALU(1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .ms_poll_rank, PRED_P1, CTRL_ALU(5)

    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.ms_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 3: Deterministic FP32 reduction + optional Residual + partial sum_sq ---
    S_MOV_I             R60, 0, CTRL_ALU(6)             ; sum_sq = 0.0f
    S_BRA               .ms_phase4, PRED_NP5, CTRL_ALU(5)

    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)

    S_MOV_I             R44, 0,   CTRL_ALU(1)
    S_MOV_R             R45, R56, CTRL_ALU(6)
.ms_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .ms_peer_local, PRED_P2, CTRL_ALU(5)

    S_LOP3_I            R58, R45, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P3, R58, 0, CTRL_YLD(13)
    S_SEL_R             R46, R26, R24, P3, CTRL_ALU(1)
    S_SEL_R             R47, R27, R25, P3, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R44, R64, R46, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R31, R46, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .ms_peer_acc, PRED_PT, CTRL_ALU(5)

.ms_peer_local:
    S_MOV_R             R32, R48, CTRL_ALU(1)
    S_MOV_R             R33, R49, CTRL_ALU(1)
    S_MOV_R             R34, R50, CTRL_ALU(1)
    S_MOV_R             R35, R51, CTRL_ALU(6)

.ms_peer_acc:
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_SHF_R_U32_I       R45, R45, 1, CTRL_ALU(1)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .ms_peer_lp, PRED_P1, CTRL_ALU(5)

    ; Optional: flags & 1 (add residual in-place: res = res + sum)
    S_LOP3_I            R58, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .ms_chk_wr_res, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23
    S_BRA               .ms_chk_rms, PRED_PT, CTRL_ALU(5)

.ms_chk_wr_res:
    S_LOP3_I            R58, R14, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .ms_chk_rms, PRED_P1, CTRL_ALU(5)
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23

.ms_chk_rms:
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .ms_acc_ssq, PRED_P1, CTRL_ALU(5)

    ; Pure AllReduce: pack and store to dst_row_va + elem_bytes
    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .ms_done, PRED_PT, CTRL_ALU(5)

.ms_acc_ssq:
    S_FFMA_R            R60, R16, R16, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R17, R17, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R18, R18, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R19, R19, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R20, R20, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R21, R21, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R22, R22, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R23, R23, R60, CTRL_ALU(6)

.ms_phase4:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R58, 0, CTRL_YLD(13)
    S_BRA               .ms_done, PRED_P0, CTRL_ALU(5)

    ; Warp butterfly reduction of R60
    S_SHFL_BFLY         R58, R60, 16, CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 8,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 4,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 2,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 1,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)

    ; 4 warps store partials to smem[warp_id * 4]
    S_LOP3_I            R58, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R59, R0, 5, CTRL_ALU(6)
    S_SHL_I             R59, R59, 2, CTRL_ALU(6)
    S_STS               R59, 0, R60, CTRL_RD(1, 6), PRED_P1
    S_NOP               CTRL_WAIT(2, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Thread 0: reduce 4 warps -> publish ss_cta + seq -> ordered 8-CTA L2 reduce -> inv_rms -> smem[0]
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .ms_rms_bcast, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_LDS               R36, R59, 0,  CTRL_WR(0, 6)
    S_LDS               R37, R59, 4,  CTRL_WR(1, 6)
    S_LDS               R38, R59, 8,  CTRL_WR(2, 6)
    S_LDS               R39, R59, 12, CTRL_WR(3, 6)
    S_NOP               CTRL_WAIT(0x0f, 1)
    S_FADD_R            R60, R36, R37, CTRL_ALU(6)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R60, R60, R38, CTRL_ALU(6)      ; R60 = ss_cta

    ; Publish [ss_cta, seq] to mcta_tok_slot_va + cta_g * 64
    S_IMAD_WIDE_U32_I   R46, R15, 64, R62, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R60, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_STG_E_STRONG_SYS  R46, 4, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

    ; Ordered reduction k = 0..7 in local L2
    S_MOV_I             R36, 0, CTRL_ALU(1)             ; total_ss = 0.0f
    S_MOV_I             R44, 0, CTRL_ALU(6)             ; k = 0
.ms_cta_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R15, CTRL_YLD(13)
    S_BRA               .ms_cta_self, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 64, R62, CTRL_ALU(6)
.ms_cta_spin:
    S_LDG_E_STRONG_SYS  R59, R46, 4, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .ms_cta_spin, PRED_P1, CTRL_ALU(5)
    S_LDG_E_STRONG_SYS  R58, R46, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_BRA               .ms_cta_add, PRED_PT, CTRL_ALU(5)
.ms_cta_self:
    S_MOV_R             R58, R60, CTRL_ALU(6)
.ms_cta_add:
    S_FADD_R            R36, R36, R58, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R44, 8, CTRL_YLD(13)
    S_BRA               .ms_cta_lp, PRED_P1, CTRL_ALU(5)

    ; inv_rms = rsqrt(total_ss * inv_dim + eps)
    S_MOV_C0            R58, 0x1c0, CTRL_ALU(1)         ; inv_dim
    S_MOV_C0            R59, 0x1bc, CTRL_ALU(6)         ; eps
    S_FFMA_R            R36, R36, R58, R59, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R61, R36, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_STS               R59, 0, R61, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.ms_rms_bcast:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .ms_done, PRED_NP5, CTRL_ALU(5)

    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_LDS               R61, R59, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)

    ; P4 = (flags & 4) != 0 (gemma_plus1)
    S_LOP3_I            R58, R14, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R58, 0, CTRL_YLD(13)

    ; R16..R23 STILL LIVE in registers for ALL dim <= 8192!
    S_IMAD_WIDE_U32_R   R46, R1, R31, R28, CTRL_ALU(6)  ; gamma_ptr = gamma_va + elem_bytes
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43
    S_FADD_I            R36, R36, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R37, R37, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R38, R38, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R39, R39, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R40, R40, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R41, R41, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R42, R42, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R43, R43, 0x3f800000, CTRL_ALU(6), PRED_P4

    S_FMUL_R            R16, R16, R61, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R61, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R61, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R61, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R61, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R61, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R61, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R61, CTRL_ALU(6)

    S_FMUL_R            R16, R16, R36, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R37, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R38, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R39, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R40, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R41, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R42, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R43, CTRL_ALU(6)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.ms_done:
TURBO_KERNEL_END ga100_ar_mcta_sysmem_bf16


; ============================================================================
; 6. ga100_ar_mcta_p2p_bf16
;    8-CTA Cooperative Push-Only BAR1 P2P Mesh Fused AllReduce + Residual + RMSNorm
;    grid = (8, num_tokens, 1) [num_tokens=1..16], block = (128, 1, 1), regs = 72, smem = 1024
;    8 SMs push disjoint slices in parallel over BAR1 P2P, reduce 100% locally,
;    and complete RMSNorm (Std & Gemma +1) with all elements live in registers.
; ============================================================================
TURBO_KERNEL ga100_ar_mcta_p2p_bf16
    S_S2R               R0,  SR_TID_X,   CTRL_WR(0, 6)
    S_S2R               R15, SR_CTAID_X, CTRL_WR(1, 6)
    S_S2R               R30, SR_CTAID_Y, CTRL_WR(2, 6)
    S_MOV_I             R1,  1,          CTRL_ALU(1)
    S_MOV_I             R64, DEC_RANK_STRIDE, CTRL_ALU(6)

    ; Load scalar params
    S_MOV_C0            R11, 0x1ac, CTRL_ALU(1)         ; rank
    S_MOV_C0            R12, 0x1b0, CTRL_ALU(1)         ; tp
    S_MOV_C0            R14, 0x1b4, CTRL_ALU(6)         ; flags

    ; Load pointers
    S_MOV_C0            R2,  0x160, CTRL_ALU(1)         ; src_va
    S_MOV_C0            R3,  0x164, CTRL_ALU(1)
    S_MOV_C0            R4,  0x168, CTRL_ALU(1)         ; dst_va
    S_MOV_C0            R5,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; res_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)         ; gamma_va
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x180, CTRL_ALU(1)         ; peer_table_va
    S_MOV_C0            R25, 0x184, CTRL_ALU(1)
    S_MOV_C0            R26, 0x188, CTRL_ALU(1)         ; my_mb_va
    S_MOV_C0            R27, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x190, CTRL_ALU(1)         ; ar_seq_va
    S_MOV_C0            R9,  0x194, CTRL_ALU(1)
    S_MOV_C0            R62, 0x198, CTRL_ALU(1)         ; ar_mcta_va
    S_MOV_C0            R63, 0x19c, CTRL_ALU(6)

    ; Wait tid (bar0), cta_g (bar1), tok (bar2)
    S_NOP               CTRL_WAIT(7, 1)

    ; lin_cta (R65) = tok * 8 + cta_g
    S_SHL_I             R65, R30, 3, CTRL_ALU(6)
    S_IADD3_R           R65, R65, R15, RZ, CTRL_ALU(6)

    ; Load seq = ar_seq_va[lin_cta]
    S_IMAD_WIDE_U32_I   R8,  R65, 4, R8, CTRL_ALU(6)
    S_LDG_E             R10, R8,  0, CTRL_WR(2, 6)

    ; Compute slice [my_start, my_start + my_count)
    S_MOV_C0            R58, 0x1a4, CTRL_ALU(1)         ; q_vecs
    S_MOV_C0            R59, 0x1a8, CTRL_ALU(6)         ; r_vecs
    S_ISETP_U32_R       CMP_LT, P0, R15, R59, CTRL_YLD(13)
    S_IADD3_I           R13, R58, 1, RZ, CTRL_ALU(6)
    S_SEL_R             R13, R13, R58, P0, CTRL_ALU(6)  ; my_count
    S_SEL_R             R59, RZ,  R59, P0, CTRL_ALU(6)
    S_IMAD_R            R58, R15, R13, R59, CTRL_ALU(6) ; my_start
    S_ISETP_U32_R       CMP_LT, P5, R0, R13, CTRL_YLD(13) ; P5 = valid_thread
    S_IADD3_R           R31, R58, R0, RZ, CTRL_ALU(6)
    S_SHL_I             R31, R31, 4, CTRL_ALU(6)        ; elem_bytes

    ; Row pointers
    S_MOV_C0            R58, 0x1a0, CTRL_ALU(6)         ; dim
    S_SHL_I             R58, R58, 1, CTRL_ALU(6)        ; dim_bytes
    S_IMAD_WIDE_U32_R   R2,  R30, R58, R2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R4,  R30, R58, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R6,  R30, R58, R6, CTRL_ALU(6)

    ; Wait seq (bar2) and seq += 1
    S_IADD3_I           R10, R10, 1, RZ, CTRL_WAIT(4, 6)
    S_LOP3_I            R59, R10, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R59, 0, CTRL_YLD(13)

    ; mcta_tok_slot_va (R62:R63) = ar_mcta_va + ((tok * 2) + (seq & 1)) * 512
    S_SHL_I             R58, R30, 1, CTRL_ALU(6)
    S_IADD3_R           R58, R58, R59, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R62, R58, 512, R62, CTRL_ALU(6)

    ; BAR1 P2P slot & flag offsets
    S_MOV_I             R52, MCTA_P2P_SLOT0_OFF, CTRL_ALU(6)
    S_MOV_I             R52, MCTA_P2P_SLOT1_OFF, CTRL_ALU(6), PRED_P0
    S_IMAD_I            R52, R30, DEC_CTA_STRIDE, R52, CTRL_ALU(6) ; tok_slot_off
    S_MOV_I             R53, MCTA_FLAG_OFF, CTRL_ALU(6)
    S_IMAD_I            R53, R65, 512, R53, CTRL_ALU(6)            ; mcta_flag_off
    S_IMAD_R            R56, R11, R64, R52, CTRL_ALU(6)            ; my_rank_slot_off

    ; --- Phase 1: Push own slice into every peer BAR1 mailbox (p != rank) ---
    S_BRA               .mp_up_done, PRED_NP5, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R36, R1,  R31, R2, CTRL_ALU(6)
    S_LDG_E_128         R48, R36, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_IADD3_R           R57, R56, R31, RZ, CTRL_ALU(6)  ; my_rank_slot_off + elem_bytes
    S_MOV_I             R44, 0, CTRL_ALU(6)
.mp_push_peer:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .mp_push_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 8, R24, CTRL_ALU(6)
    S_LDG_E_64          R38, R46, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R38, R1, R57, R38, CTRL_ALU(6)
    S_STG_E_128_STRONG_SYS R38, 0, R48, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.mp_push_skip:
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .mp_push_peer, PRED_P1, CTRL_ALU(5)

.mp_up_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 2: Push flag to peers over BAR1, poll ONLY local HBM2e ---
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .mp_sync_done, PRED_P0, CTRL_ALU(5)

    S_IMAD_I            R57, R11, 64, R53, CTRL_ALU(6)  ; mcta_flag_off + rank*64
    S_MOV_I             R44, 0, CTRL_ALU(6)
.mp_push_flag:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .mp_pflag_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 8, R24, CTRL_ALU(6)
    S_LDG_E_64          R38, R46, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_R   R38, R1, R57, R38, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R38, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
.mp_pflag_skip:
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .mp_push_flag, PRED_P1, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R54, R1, R53, R26, CTRL_ALU(6)  ; my_local_flag_base
    S_MOV_I             R44, 0, CTRL_ALU(6)
.mp_poll_local:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .mp_poll_skip, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 64, R54, CTRL_ALU(6)
.mp_poll_spin:
    S_LDG_E_STRONG_SYS  R58, R46, 0, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R58, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .mp_poll_spin, PRED_P1, CTRL_ALU(5)
.mp_poll_skip:
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .mp_poll_local, PRED_P1, CTRL_ALU(5)

    S_STG_E             R8, 0, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.mp_sync_done:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)

    ; --- Phase 3: Reduce 100% locally from my_mb_va + cached R48..R51 ---
    S_MOV_I             R60, 0, CTRL_ALU(6)
    S_BRA               .mp_phase4, PRED_NP5, CTRL_ALU(5)

    S_IMAD_WIDE_U32_R   R54, R1, R52, R26, CTRL_ALU(6)  ; my_local_tok_slot
    S_MOV_I             R16, 0, CTRL_ALU(1)
    S_MOV_I             R17, 0, CTRL_ALU(1)
    S_MOV_I             R18, 0, CTRL_ALU(1)
    S_MOV_I             R19, 0, CTRL_ALU(1)
    S_MOV_I             R20, 0, CTRL_ALU(1)
    S_MOV_I             R21, 0, CTRL_ALU(1)
    S_MOV_I             R22, 0, CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(1)

    S_MOV_I             R44, 0, CTRL_ALU(6)
.mp_peer_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R11, CTRL_YLD(13)
    S_BRA               .mp_peer_local, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R46, R44, R64, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R46, R1,  R31, R46, CTRL_ALU(6)
    S_LDG_E_128_STRONG_SYS R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_BRA               .mp_peer_acc, PRED_PT, CTRL_ALU(5)

.mp_peer_local:
    S_MOV_R             R32, R48, CTRL_ALU(1)
    S_MOV_R             R33, R49, CTRL_ALU(1)
    S_MOV_R             R34, R50, CTRL_ALU(1)
    S_MOV_R             R35, R51, CTRL_ALU(6)

.mp_peer_acc:
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R44, R12, CTRL_YLD(13)
    S_BRA               .mp_peer_lp, PRED_P1, CTRL_ALU(5)

    ; Optional Residual Add (flags & 1)
    S_LOP3_I            R58, R14, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .mp_chk_wr_res, PRED_P1, CTRL_ALU(5)
    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_ADD_BF16_8   R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43, R16, R17, R18, R19, R20, R21, R22, R23
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23
    S_BRA               .mp_chk_rms, PRED_PT, CTRL_ALU(5)

.mp_chk_wr_res:
    S_LOP3_I            R58, R14, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .mp_chk_rms, PRED_P1, CTRL_ALU(5)
    S_MOV_R             R36, R16, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R18, CTRL_ALU(1)
    S_MOV_R             R39, R19, CTRL_ALU(1)
    S_MOV_R             R40, R20, CTRL_ALU(1)
    S_MOV_R             R41, R21, CTRL_ALU(1)
    S_MOV_R             R42, R22, CTRL_ALU(1)
    S_MOV_R             R43, R23, CTRL_ALU(6)
    PACK_BF16_RNE_8     R36, R37, R38, R39, R40, R41, R42, R43, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R6, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R16, R17, R18, R19, R20, R21, R22, R23

.mp_chk_rms:
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R58, 0, CTRL_YLD(13)
    S_BRA               .mp_acc_ssq, PRED_P1, CTRL_ALU(5)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_BRA               .mp_done, PRED_PT, CTRL_ALU(5)

.mp_acc_ssq:
    S_FFMA_R            R60, R16, R16, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R17, R17, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R18, R18, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R19, R19, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R20, R20, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R21, R21, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R22, R22, R60, CTRL_ALU(6)
    S_FFMA_R            R60, R23, R23, R60, CTRL_ALU(6)

.mp_phase4:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_LOP3_I            R58, R14, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R58, 0, CTRL_YLD(13)
    S_BRA               .mp_done, PRED_P0, CTRL_ALU(5)

    ; Warp butterfly reduction of R60
    S_SHFL_BFLY         R58, R60, 16, CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 8,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 4,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 2,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R58, R60, 1,  CTRL_WR(0, 6)
    S_FADD_R            R60, R60, R58, CTRL_WAIT(1, 6)

    ; 4 warps store partials to smem[warp_id * 4]
    S_LOP3_I            R58, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R58, 0, CTRL_YLD(13)
    S_SHF_R_U32_I       R59, R0, 5, CTRL_ALU(6)
    S_SHL_I             R59, R59, 2, CTRL_ALU(6)
    S_STS               R59, 0, R60, CTRL_RD(1, 6), PRED_P1
    S_NOP               CTRL_WAIT(2, 1)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Thread 0: 4-warp sum -> publish ss_cta + seq -> ordered 8-CTA L2 reduce -> inv_rms -> smem[0]
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_BRA               .mp_rms_bcast, PRED_P0, CTRL_ALU(5)

    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_LDS               R36, R59, 0,  CTRL_WR(0, 6)
    S_LDS               R37, R59, 4,  CTRL_WR(1, 6)
    S_LDS               R38, R59, 8,  CTRL_WR(2, 6)
    S_LDS               R39, R59, 12, CTRL_WR(3, 6)
    S_NOP               CTRL_WAIT(0x0f, 1)
    S_FADD_R            R60, R36, R37, CTRL_ALU(6)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    S_FADD_R            R60, R60, R38, CTRL_ALU(6)

    S_IMAD_WIDE_U32_I   R46, R15, 64, R62, CTRL_ALU(6)
    S_STG_E_STRONG_SYS  R46, 0, R60, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)
    S_MEMBAR_ALL_SYS    CTRL_ALU(5)
    S_STG_E_STRONG_SYS  R46, 4, R10, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

    S_MOV_I             R36, 0, CTRL_ALU(1)
    S_MOV_I             R44, 0, CTRL_ALU(6)
.mp_cta_lp:
    S_ISETP_U32_R       CMP_EQ, P2, R44, R15, CTRL_YLD(13)
    S_BRA               .mp_cta_self, PRED_P2, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R44, 64, R62, CTRL_ALU(6)
.mp_cta_spin:
    S_LDG_E_STRONG_SYS  R59, R46, 4, CTRL_WR(2, 6)
    S_ISETP_U32_R       CMP_LT, P1, R59, R10, CTRL_WAIT_YLD(4, 13)
    S_BRA               .mp_cta_spin, PRED_P1, CTRL_ALU(5)
    S_LDG_E_STRONG_SYS  R58, R46, 0, CTRL_WR(2, 6)
    S_NOP               CTRL_WAIT(4, 1)
    S_BRA               .mp_cta_add, PRED_PT, CTRL_ALU(5)
.mp_cta_self:
    S_MOV_R             R58, R60, CTRL_ALU(6)
.mp_cta_add:
    S_FADD_R            R36, R36, R58, CTRL_ALU(6)
    S_IADD3_I           R44, R44, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R44, 8, CTRL_YLD(13)
    S_BRA               .mp_cta_lp, PRED_P1, CTRL_ALU(5)

    S_MOV_C0            R58, 0x1bc, CTRL_ALU(1)         ; inv_dim
    S_MOV_C0            R59, 0x1b8, CTRL_ALU(6)         ; eps
    S_FFMA_R            R36, R36, R58, R59, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R61, R36, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_STS               R59, 0, R61, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.mp_rms_bcast:
    S_WARPSYNC_ALL      CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               .mp_done, PRED_NP5, CTRL_ALU(5)

    S_MOV_I             R59, 0, CTRL_ALU(6)
    S_LDS               R61, R59, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)

    S_LOP3_I            R58, R14, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R58, 0, CTRL_YLD(13)

    S_IMAD_WIDE_U32_R   R46, R1, R31, R28, CTRL_ALU(6)
    S_LDG_E_128         R32, R46, 0, CTRL_WR(0, 6)
    S_NOP               CTRL_WAIT(1, 1)
    UNPACK_BF16_8       R32, R33, R34, R35, R36, R37, R38, R39, R40, R41, R42, R43
    S_FADD_I            R36, R36, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R37, R37, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R38, R38, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R39, R39, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R40, R40, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R41, R41, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R42, R42, 0x3f800000, CTRL_ALU(1), PRED_P4
    S_FADD_I            R43, R43, 0x3f800000, CTRL_ALU(6), PRED_P4

    S_FMUL_R            R16, R16, R61, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R61, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R61, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R61, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R61, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R61, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R61, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R61, CTRL_ALU(6)

    S_FMUL_R            R16, R16, R36, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R37, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R38, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R39, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R40, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R41, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R42, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R43, CTRL_ALU(6)

    PACK_BF16_RNE_8     R16, R17, R18, R19, R20, R21, R22, R23, R32, R33, R34, R35, R58, R59
    S_IMAD_WIDE_U32_R   R46, R1, R31, R4, CTRL_ALU(6)
    S_STG_E_128         R46, 0, R32, CTRL_RD(1, 6)
    S_NOP               CTRL_WAIT(2, 1)

.mp_done:
TURBO_KERNEL_END ga100_ar_mcta_p2p_bf16
