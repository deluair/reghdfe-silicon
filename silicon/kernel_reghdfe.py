"""Pure raw ARM64 + NEON 128-bit FP64 SIMD Stata `reghdfe` machine-code kernel emitter.

Emits a standalone, ad-hoc SHA-256 signed macOS ARM64 Mach-O executable directly from
Python stdlib: zero clang, zero as, zero ld, zero codesign, zero libc/libm calls.
All OS interaction uses direct XNU kernel traps (`svc #0x80`).

Implements the exact Correia (2015/2016) 2-way HDFE algorithm on `C2SHDF01` binaries:
  1. Raw XNU open + read(48) + mmap(PROT_READ) + mmap(MAP_ANON) dynamic workspace
  2. Iterative cascading singleton dropping + compaction + pre-demean TSS_full
  3. Exact bipartite connected components via Union-Find (path halving) -> df_a
  4. Exact nested-FE-in-cluster detection -> df_a_non_nested
  5. Method of Alternating Projections (FWL demeaning, tol = 1e-11, max 500 iters)
  6. NEON 128-bit FP64 SIMD Gram matrix (X'X, X'y) + partial-pivot Gauss-Jordan + beta
  7. Residuals, R2_full, R2_within, SE_IID, SE_HC1, SE_CRV1, TSTAT_CRV1
  8. Parseable KEY=VALUE stdout via pure ARM64 integer/FP64 formatters
"""

from __future__ import annotations

import pathlib
import struct

from silicon.arm64 import FP, LR, SP, XZR, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SYS_CLOSE,
    SYS_MMAP,
    SYS_MUNMAP,
    SYS_OPEN,
    SYS_READ,
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
)

# Magic header "C2SHDF01" as little-endian uint64
MAGIC_U64 = struct.unpack("<Q", b"C2SHDF01")[0]

# Immutable stack control block offsets (base pointer held in X28)
STATE_SIZE = 512
S_FILE_PTR = 0
S_FILE_SIZE = 8
S_N = 16
S_K = 24
S_G1 = 32
S_G2 = 40
S_GCL = 48

S_IN_Y = 56
S_IN_X = 64
S_IN_FE1 = 72
S_IN_FE2 = 80
S_IN_CL = 88

S_WS_PTR = 96
S_WS_SIZE = 104

# Contiguous workspace pointer slots (relocated by adding S_WS_PTR)
S_ACTIVE = 112
S_CNT1 = 120
S_CNT2 = 128
S_CNTCL = 136
S_PARENT = 144
S_SEEN1 = 152
S_SEEN2 = 160
S_Z = 168
S_FE1_EFF = 176
S_FE2_EFF = 184
S_CL_EFF = 192
S_GSUM = 200
S_INV1 = 208
S_INV2 = 216
S_U = 224
S_XTX = 232
S_XTX_INV = 240
S_AUG = 248
S_MEAT_HC1 = 256
S_MEAT_CL = 264
S_TMP_MAT = 272
S_XTY = 280
S_BETA = 288
S_SE_IID = 296
S_SE_HC1 = 304
S_SE_CRV1 = 312
S_TSTAT_CRV1 = 320
S_EX_TMP = 328
WS_SLOT_FIRST = S_ACTIVE
WS_SLOT_LAST = S_EX_TMP

# Computed scalars
S_N_EFF = 336
S_N_STRIDE = 344
S_N_DROPPED = 352
S_G1_ACT = 360
S_G2_ACT = 368
S_GCL_ACT = 376
S_N_COMP = 384
S_DF_A = 392
S_DF_A_NN = 400
S_MAP_ITERS = 408
S_TSS_FULL = 416
S_TSS_WITHIN = 424
S_RSS = 432
S_R2_FULL = 440
S_R2_WITHIN = 448
S_GCL_STRIDE = 456

STATE = 28


def _ld_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.ldr(reg, STATE, off)


def _st_s(asm: Arm64Asm, reg: int, off: int) -> None:
    asm.str(reg, STATE, off)


def _ld_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.ldr_d(dreg, STATE, off)


def _st_sd(asm: Arm64Asm, dreg: int, off: int) -> None:
    asm.str_d(dreg, STATE, off)


def _emit_reserve(asm: Arm64Asm, size_reg: int, slot_off: int) -> None:
    """Record current bump offset X21 into STATE[slot_off], advance X21 by size_reg, align 16."""
    _st_s(asm, 21, slot_off)
    asm.add(21, 21, size_reg)
    asm.add_imm(21, 21, 15)
    asm.movn(9, 15)  # ~15
    asm.and_reg(21, 21, 9)


def _emit_stage0_open_and_alloc(asm: Arm64Asm) -> None:
    """Parse argv[1], open+read+mmap C2SHDF01 file, and allocate anonymous RW workspace."""
    # Entry: X0 = argc, X1 = argv
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.sub_imm(SP, SP, STATE_SIZE)
    asm.mov(STATE, SP)
    asm.ldr(19, 1, 8)  # x19 = argv[1]

    # SYS_open(argv[1], O_RDONLY=0, 0)
    asm.mov(0, 19)
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_ok")
    emit_exit(asm, 2)

    asm.label("_open_ok")
    asm.mov(20, 0)  # x20 = fd

    # Read 48-byte header onto stack scratch (64 bytes, 16-byte aligned)
    asm.sub_imm(SP, SP, 64)
    asm.mov(0, 20)
    asm.mov(1, SP)
    asm.movz(2, 48)
    asm.movz(16, SYS_READ)
    asm.svc(0x80)
    asm.b_cond("cc", "_read_ok")
    emit_exit(asm, 3)

    asm.label("_read_ok")
    asm.cmp_imm(0, 48)
    asm.b_cond("eq", "_hdr_len_ok")
    emit_exit(asm, 3)

    asm.label("_hdr_len_ok")
    asm.ldr(0, SP, 0)
    asm.mov_imm64(1, MAGIC_U64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)

    asm.label("_magic_ok")
    # Unpack N, K, G1, G2, G_cl
    asm.ldr(19, SP, 8)  # N
    asm.ldr(21, SP, 16)  # K
    asm.ldr(22, SP, 24)  # G1
    asm.ldr(23, SP, 32)  # G2
    asm.ldr(24, SP, 40)  # G_cl
    asm.add_imm(SP, SP, 64)

    _st_s(asm, 19, S_N)
    _st_s(asm, 21, S_K)
    _st_s(asm, 22, S_G1)
    _st_s(asm, 23, S_G2)
    _st_s(asm, 24, S_GCL)

    # Exact file_size = 48 + (K + 1) * N * 8 + 3 * N * 4
    asm.add_imm(1, 21, 1)
    asm.mul(1, 1, 19)
    asm.lsl_imm(1, 1, 3)  # (K+1)*N*8
    asm.add(2, 19, 19, shift_lsl=1)  # 3*N
    asm.lsl_imm(2, 2, 2)  # 12*N
    asm.add(1, 1, 2)
    asm.add_imm(1, 1, 48)
    _st_s(asm, 1, S_FILE_SIZE)

    # SYS_mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    # x1 already holds file_size
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 20)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_in_ok")
    emit_exit(asm, 3)

    asm.label("_mmap_in_ok")
    asm.mov(25, 0)  # x25 = file_ptr
    _st_s(asm, 25, S_FILE_PTR)

    # SYS_close(fd)
    asm.mov(0, 20)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Compute input section pointers inside mapped file
    asm.add_imm(0, 25, 48)
    _st_s(asm, 0, S_IN_Y)
    asm.add(0, 0, 19, shift_lsl=3)  # + N*8
    _st_s(asm, 0, S_IN_X)
    asm.mul(1, 21, 19)  # K*N
    asm.add(0, 0, 1, shift_lsl=3)  # + K*N*8
    _st_s(asm, 0, S_IN_FE1)
    asm.add(0, 0, 19, shift_lsl=2)  # + N*4
    _st_s(asm, 0, S_IN_FE2)
    asm.add(0, 0, 19, shift_lsl=2)  # + N*4
    _st_s(asm, 0, S_IN_CL)

    # Compute bump-allocated workspace layout in X21 (x19=N, x21_orig=K->move K to x20)
    asm.mov(20, 21)  # x20 = K
    asm.movz(21, 0)  # x21 = bump offset

    _emit_reserve(asm, 19, S_ACTIVE)  # N bytes

    asm.lsl_imm(10, 22, 2)  # G1 * 4
    _emit_reserve(asm, 10, S_CNT1)
    _emit_reserve(asm, 10, S_SEEN1)

    asm.lsl_imm(10, 23, 2)  # G2 * 4
    _emit_reserve(asm, 10, S_CNT2)
    _emit_reserve(asm, 10, S_SEEN2)

    asm.lsl_imm(10, 24, 2)  # G_cl * 4
    _emit_reserve(asm, 10, S_CNTCL)

    asm.add(10, 22, 23)
    asm.lsl_imm(10, 10, 2)  # (G1 + G2) * 4
    _emit_reserve(asm, 10, S_PARENT)

    # Z: (K + 1) * (N + 2) * 8 bytes
    asm.add_imm(10, 20, 1)
    asm.add_imm(11, 19, 2)
    asm.mul(10, 10, 11)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_Z)

    asm.lsl_imm(10, 19, 2)  # N * 4
    _emit_reserve(asm, 10, S_FE1_EFF)
    _emit_reserve(asm, 10, S_FE2_EFF)
    _emit_reserve(asm, 10, S_CL_EFF)

    # gsum: max(G1, G2) * 8
    asm.mov(10, 22)
    asm.cmp(22, 23)
    asm.b_cond("hs", "_gmax_ok")
    asm.mov(10, 23)
    asm.label("_gmax_ok")
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_GSUM)

    asm.lsl_imm(10, 22, 3)  # G1 * 8
    _emit_reserve(asm, 10, S_INV1)
    asm.lsl_imm(10, 23, 3)  # G2 * 8
    _emit_reserve(asm, 10, S_INV2)

    # U: column-major [K, G_cl_stride] with even G_cl_stride for 16-byte NEON alignment
    asm.add_imm(10, 24, 1)
    asm.movn(11, 1)
    asm.and_reg(10, 10, 11)
    _st_s(asm, 10, S_GCL_STRIDE)
    asm.mul(10, 10, 20)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_U)

    # K*K*8 matrices
    asm.mul(10, 20, 20)
    asm.lsl_imm(10, 10, 3)
    _emit_reserve(asm, 10, S_XTX)
    _emit_reserve(asm, 10, S_XTX_INV)
    _emit_reserve(asm, 10, S_MEAT_HC1)
    _emit_reserve(asm, 10, S_MEAT_CL)
    _emit_reserve(asm, 10, S_TMP_MAT)

    # AUG: 2 * K * K * 8
    asm.lsl_imm(10, 10, 1)
    _emit_reserve(asm, 10, S_AUG)

    # K*8 vectors
    asm.lsl_imm(10, 20, 3)
    for slot in (S_XTY, S_BETA, S_SE_IID, S_SE_HC1, S_SE_CRV1, S_TSTAT_CRV1, S_EX_TMP):
        _emit_reserve(asm, 10, slot)

    # Round total workspace size up to 16 KiB page boundary
    asm.mov_imm64(10, 0x3FFF)
    asm.add(21, 21, 10)
    asm.movn(10, 0x3FFF)
    asm.and_reg(21, 21, 10)
    _st_s(asm, 21, S_WS_SIZE)

    emit_mmap_anon(asm, 21, 22)
    asm.b_cond("cc", "_ws_ok")
    emit_exit(asm, 5)

    asm.label("_ws_ok")
    _st_s(asm, 22, S_WS_PTR)

    # Relocate all workspace pointer slots by adding base X22
    asm.mov_imm64(9, WS_SLOT_FIRST)
    asm.mov_imm64(10, WS_SLOT_LAST)
    asm.label("_reloc_loop")
    asm.add(11, STATE, 9)
    asm.ldr(12, 11, 0)
    asm.add(12, 12, 22)
    asm.str(12, 11, 0)
    asm.add_imm(9, 9, 8)
    asm.cmp(9, 10)
    asm.b_cond("ls", "_reloc_loop")


def _emit_stage1_singletons_and_compact(asm: Arm64Asm) -> None:
    """Iterative cascading singleton dropping, compaction, TSS_full, active counts, inv_cnt."""
    _ld_s(asm, 19, S_N)
    _ld_s(asm, 20, S_G1)
    _ld_s(asm, 21, S_G2)
    _ld_s(asm, 22, S_ACTIVE)
    _ld_s(asm, 23, S_CNT1)
    _ld_s(asm, 24, S_CNT2)
    _ld_s(asm, 25, S_IN_FE1)
    _ld_s(asm, 26, S_IN_FE2)
    asm.mov(27, 19)  # x27 = running N_eff

    # active[0..N-1] = 1 (8 bytes/iter + byte tail, bottom-tested)
    asm.mov_imm64(1, 0x0101010101010101)
    asm.mov(2, 22)
    asm.lsr_imm(0, 19, 3)
    asm.cbz(0, "_s1_init_act_tail")
    asm.label("_s1_init_act8")
    asm.str(1, 2, 0)
    asm.add_imm(2, 2, 8)
    asm.subs_imm(0, 0, 1)
    asm.b_cond("ne", "_s1_init_act8")
    asm.label("_s1_init_act_tail")
    asm.movz(3, 7)
    asm.and_reg(0, 19, 3)
    asm.cbz(0, "_s1_pass")
    asm.label("_s1_init_act1")
    asm.strb_post(1, 2, 1)
    asm.subs_imm(0, 0, 1)
    asm.b_cond("ne", "_s1_init_act1")

    # Cascading singleton loop (bottom-tested inner loops)
    asm.label("_s1_pass")
    asm.cbz(20, "_s1_z2_init")
    asm.movz(0, 0)
    asm.label("_s1_z1")
    asm.str_w_reg_lsl2(XZR, 23, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_s1_z1")

    asm.label("_s1_z2_init")
    asm.cbz(21, "_s1_cnt_init")
    asm.movz(0, 0)
    asm.label("_s1_z2")
    asm.str_w_reg_lsl2(XZR, 24, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lo", "_s1_z2")

    # Count active observations into cnt1 and cnt2
    asm.label("_s1_cnt_init")
    asm.cbz(19, "_s1_drop_init")
    asm.movz(0, 0)
    asm.label("_s1_cnt")
    asm.ldrb_reg(1, 22, 0)
    asm.cbz(1, "_s1_cnt_next")
    asm.ldr_w_reg_lsl2(2, 25, 0)
    asm.ldr_w_reg_lsl2(3, 23, 2)
    asm.add_imm(3, 3, 1)
    asm.str_w_reg_lsl2(3, 23, 2)
    asm.ldr_w_reg_lsl2(2, 26, 0)
    asm.ldr_w_reg_lsl2(3, 24, 2)
    asm.add_imm(3, 3, 1)
    asm.str_w_reg_lsl2(3, 24, 2)
    asm.label("_s1_cnt_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_cnt")

    # Mark singletons inactive; track dropped count in X9
    asm.label("_s1_drop_init")
    asm.movz(9, 0)
    asm.cbz(19, "_s1_check_done")
    asm.movz(0, 0)
    asm.label("_s1_drop")
    asm.ldrb_reg(1, 22, 0)
    asm.cbz(1, "_s1_drop_next")
    asm.ldr_w_reg_lsl2(2, 25, 0)
    asm.ldr_w_reg_lsl2(3, 23, 2)
    asm.cmp_imm(3, 1)
    asm.b_cond("ls", "_s1_mark_drop")
    asm.ldr_w_reg_lsl2(2, 26, 0)
    asm.ldr_w_reg_lsl2(3, 24, 2)
    asm.cmp_imm(3, 1)
    asm.b_cond("hi", "_s1_drop_next")
    asm.label("_s1_mark_drop")
    asm.strb_reg(XZR, 22, 0)
    asm.add_imm(9, 9, 1)
    asm.label("_s1_drop_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_drop")

    asm.label("_s1_check_done")
    asm.sub(27, 27, 9)
    asm.cbnz(9, "_s1_pass")

    asm.cbnz(27, "_s1_neff_ok")
    emit_exit(asm, 6)

    asm.label("_s1_neff_ok")
    _st_s(asm, 27, S_N_EFF)
    asm.sub(10, 19, 27)
    _st_s(asm, 10, S_N_DROPPED)
    # N_stride = (N_eff + 1) & ~1 (even for 16-byte NEON column alignment)
    asm.add_imm(11, 27, 1)
    asm.movn(12, 1)
    asm.and_reg(11, 11, 12)
    _st_s(asm, 11, S_N_STRIDE)

    # Fast path when N_dropped == 0: zero-copy FE/cluster pointers + NEON copy/sum for y and X
    asm.cbnz(10, "_s1_compact_slow")

    _st_s(asm, 25, S_FE1_EFF)
    _st_s(asm, 26, S_FE2_EFF)
    _ld_s(asm, 27, S_IN_CL)
    _st_s(asm, 27, S_CL_EFF)

    # Copy in_y -> Z[0] and accumulate sum_y into d8 via 4-acc NEON FP64
    _ld_s(asm, 0, S_IN_Y)
    _ld_s(asm, 1, S_Z)
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(6)
    asm.movi_2d_zero(7)
    asm.lsr_imm(9, 19, 3)
    asm.cbz(9, "_s1_fy_hsum")
    asm.label("_s1_fy8")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 0, 32)
    asm.stp_q(2, 3, 1, 0)
    asm.stp_q(4, 5, 1, 32)
    asm.fadd_2d(0, 0, 2)
    asm.fadd_2d(1, 1, 3)
    asm.fadd_2d(6, 6, 4)
    asm.fadd_2d(7, 7, 5)
    asm.add_imm(0, 0, 64)
    asm.add_imm(1, 1, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_s1_fy8")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(6, 6, 7)
    asm.fadd_2d(0, 0, 6)

    asm.label("_s1_fy_hsum")
    asm.faddp_d(8, 0)
    asm.movz(10, 7)
    asm.and_reg(9, 19, 10)
    asm.cbz(9, "_s1_fcl_init")
    asm.label("_s1_fy1")
    asm.ldr_d_post(2, 0, 8)
    asm.str_d_post(2, 1, 8)
    asm.fadd_d(8, 8, 2)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_s1_fy1")

    # Count cnt_cl[in_cl[i]]++ (bottom-tested)
    asm.label("_s1_fcl_init")
    _ld_s(asm, 15, S_CNTCL)
    asm.movz(0, 0)
    asm.label("_s1_fcl_loop")
    asm.ldr_w_reg_lsl2(3, 27, 0)
    asm.ldr_w_reg_lsl2(4, 15, 3)
    asm.add_imm(4, 4, 1)
    asm.str_w_reg_lsl2(4, 15, 3)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_fcl_loop")

    # Copy X columns c = 0..K-1 into Z[c+1] via 64-byte NEON ldp/stp
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_Z)
    _ld_s(asm, 23, S_IN_X)
    _ld_s(asm, 24, S_N_STRIDE)
    asm.cbz(20, "_s1_tss_start")
    asm.movz(10, 0)
    asm.label("_s1_fx_outer")
    asm.mul(11, 10, 19)
    asm.add(0, 23, 11, shift_lsl=3)  # src = in_x + c * N * 8
    asm.add_imm(12, 10, 1)
    asm.mul(12, 12, 24)
    asm.add(1, 21, 12, shift_lsl=3)  # dst = Z + (c + 1) * N_stride * 8
    asm.lsr_imm(9, 19, 3)
    asm.cbz(9, "_s1_fx_tail")
    asm.label("_s1_fx8")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 0, 32)
    asm.stp_q(2, 3, 1, 0)
    asm.stp_q(4, 5, 1, 32)
    asm.add_imm(0, 0, 64)
    asm.add_imm(1, 1, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_s1_fx8")
    asm.label("_s1_fx_tail")
    asm.movz(13, 7)
    asm.and_reg(9, 19, 13)
    asm.cbz(9, "_s1_fx_next")
    asm.label("_s1_fx1")
    asm.ldr_d_post(2, 0, 8)
    asm.str_d_post(2, 1, 8)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_s1_fx1")
    asm.label("_s1_fx_next")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 20)
    asm.b_cond("lo", "_s1_fx_outer")
    asm.b("_s1_tss_start")

    # Slow path when N_dropped > 0: compact active rows
    asm.label("_s1_compact_slow")
    _ld_s(asm, 20, S_IN_Y)
    _ld_s(asm, 21, S_Z)
    _ld_s(asm, 23, S_FE1_EFF)
    _ld_s(asm, 24, S_FE2_EFF)
    _ld_s(asm, 27, S_IN_CL)
    _ld_s(asm, 14, S_CL_EFF)
    _ld_s(asm, 15, S_CNTCL)

    asm.fmov_d_x(8, XZR)  # d8 = sum_y = 0.0
    asm.movz(0, 0)  # i
    asm.movz(1, 0)  # w
    asm.label("_s1_comp_y")
    asm.ldrb_reg(2, 22, 0)
    asm.cbz(2, "_s1_comp_y_next")
    asm.ldr_d_reg_lsl3(0, 20, 0)
    asm.str_d_reg_lsl3(0, 21, 1)
    asm.fadd_d(8, 8, 0)
    asm.ldr_w_reg_lsl2(3, 25, 0)
    asm.str_w_reg_lsl2(3, 23, 1)
    asm.ldr_w_reg_lsl2(3, 26, 0)
    asm.str_w_reg_lsl2(3, 24, 1)
    asm.ldr_w_reg_lsl2(3, 27, 0)
    asm.str_w_reg_lsl2(3, 14, 1)
    asm.ldr_w_reg_lsl2(4, 15, 3)
    asm.add_imm(4, 4, 1)
    asm.str_w_reg_lsl2(4, 15, 3)
    asm.add_imm(1, 1, 1)
    asm.label("_s1_comp_y_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_comp_y")

    # Compact X columns c = 0..K-1 into Z[c + 1]
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 23, S_IN_X)
    _ld_s(asm, 24, S_N_STRIDE)
    asm.cbz(20, "_s1_tss_start")
    asm.movz(10, 0)  # c = 0
    asm.label("_s1_cx_outer")
    asm.mul(11, 10, 19)
    asm.add(11, 23, 11, shift_lsl=3)  # src = in_x + c * N * 8
    asm.add_imm(12, 10, 1)
    asm.mul(12, 12, 24)
    asm.add(12, 21, 12, shift_lsl=3)  # dst = Z + (c + 1) * N_stride * 8
    asm.movz(0, 0)  # i
    asm.movz(1, 0)  # w
    asm.label("_s1_cx_inner")
    asm.ldrb_reg(2, 22, 0)
    asm.cbz(2, "_s1_cx_skip")
    asm.ldr_d_reg_lsl3(0, 11, 0)
    asm.str_d_reg_lsl3(0, 12, 1)
    asm.add_imm(1, 1, 1)
    asm.label("_s1_cx_skip")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s1_cx_inner")
    asm.add_imm(10, 10, 1)
    asm.cmp(10, 20)
    asm.b_cond("lo", "_s1_cx_outer")

    # Compute y_mean = sum_y / N_eff and TSS_full = sum((Z[0][i] - y_mean)^2) via 8-wide NEON FP64
    asm.label("_s1_tss_start")
    _ld_s(asm, 9, S_N_EFF)
    _ld_s(asm, 21, S_Z)
    asm.ucvtf_d_x(1, 9)
    asm.fdiv_d(8, 8, 1)  # d8 = y_mean
    asm.dup_2d_elem0(16, 8)  # v16.2d = [y_mean, y_mean]
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(6)
    asm.movi_2d_zero(7)
    asm.mov(0, 21)
    asm.lsr_imm(10, 9, 3)
    asm.cbz(10, "_s1_tss_hsum")
    asm.label("_s1_tss8")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 0, 32)
    asm.fsub_2d(2, 2, 16)
    asm.fsub_2d(3, 3, 16)
    asm.fsub_2d(4, 4, 16)
    asm.fsub_2d(5, 5, 16)
    asm.fmla_2d(0, 2, 2)
    asm.fmla_2d(1, 3, 3)
    asm.fmla_2d(6, 4, 4)
    asm.fmla_2d(7, 5, 5)
    asm.add_imm(0, 0, 64)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_s1_tss8")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(6, 6, 7)
    asm.fadd_2d(0, 0, 6)

    asm.label("_s1_tss_hsum")
    asm.faddp_d(9, 0)
    asm.movz(11, 7)
    asm.and_reg(10, 9, 11)
    asm.cbz(10, "_s1_tss_done")
    asm.label("_s1_tss1")
    asm.ldr_d_post(2, 0, 8)
    asm.fsub_d(2, 2, 8)
    asm.fmadd_d(9, 2, 2, 9)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_s1_tss1")

    asm.label("_s1_tss_done")
    _st_sd(asm, 9, S_TSS_FULL)

    # Compute G1_active + inv_cnt1, G2_active + inv_cnt2, G_cl_active (bottom-tested)
    asm.ldr_d_lit(4, "c_one")

    # FE1
    _ld_s(asm, 20, S_G1)
    _ld_s(asm, 23, S_CNT1)
    _ld_s(asm, 24, S_INV1)
    asm.movz(9, 0)  # G1_act
    asm.cbz(20, "_s1_inv1_done")
    asm.movz(0, 0)
    asm.label("_s1_inv1")
    asm.ldr_w_reg_lsl2(1, 23, 0)
    asm.cbz(1, "_s1_inv1_zero")
    asm.add_imm(9, 9, 1)
    asm.ucvtf_d_x(0, 1)
    asm.fdiv_d(0, 4, 0)
    asm.str_d_reg_lsl3(0, 24, 0)
    asm.b("_s1_inv1_next")
    asm.label("_s1_inv1_zero")
    asm.str_reg_lsl3(XZR, 24, 0)
    asm.label("_s1_inv1_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_s1_inv1")
    asm.label("_s1_inv1_done")
    _st_s(asm, 9, S_G1_ACT)

    # FE2
    _ld_s(asm, 20, S_G2)
    _ld_s(asm, 23, S_CNT2)
    _ld_s(asm, 24, S_INV2)
    asm.movz(9, 0)  # G2_act
    asm.cbz(20, "_s1_inv2_done")
    asm.movz(0, 0)
    asm.label("_s1_inv2")
    asm.ldr_w_reg_lsl2(1, 23, 0)
    asm.cbz(1, "_s1_inv2_zero")
    asm.add_imm(9, 9, 1)
    asm.ucvtf_d_x(0, 1)
    asm.fdiv_d(0, 4, 0)
    asm.str_d_reg_lsl3(0, 24, 0)
    asm.b("_s1_inv2_next")
    asm.label("_s1_inv2_zero")
    asm.str_reg_lsl3(XZR, 24, 0)
    asm.label("_s1_inv2_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_s1_inv2")
    asm.label("_s1_inv2_done")
    _st_s(asm, 9, S_G2_ACT)

    # G_cl_active
    _ld_s(asm, 20, S_GCL)
    _ld_s(asm, 23, S_CNTCL)
    asm.movz(9, 0)
    asm.cbz(20, "_s1_gcl_done")
    asm.movz(0, 0)
    asm.label("_s1_gcl_loop")
    asm.ldr_w_reg_lsl2(1, 23, 0)
    asm.cbz(1, "_s1_gcl_next")
    asm.add_imm(9, 9, 1)
    asm.label("_s1_gcl_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_s1_gcl_loop")
    asm.label("_s1_gcl_done")
    _st_s(asm, 9, S_GCL_ACT)


def _emit_stage2_union_find(asm: Arm64Asm) -> None:
    """Exact bipartite connected components via Union-Find with path halving -> DF_A."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_G1)
    _ld_s(asm, 21, S_G2)
    _ld_s(asm, 22, S_PARENT)
    _ld_s(asm, 23, S_FE1_EFF)
    _ld_s(asm, 24, S_FE2_EFF)

    # parent[u] = u for u = 0..(G1 + G2 - 1) (bottom-tested)
    asm.add(9, 20, 21)
    asm.cbz(9, "_s2_union_init")
    asm.movz(0, 0)
    asm.label("_s2_init")
    asm.str_w_reg_lsl2(0, 22, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 9)
    asm.b_cond("lo", "_s2_init")

    # Union(fe1_eff[i], G1 + fe2_eff[i]) for i = 0..N_eff-1 (bottom-tested)
    asm.label("_s2_union_init")
    asm.cbz(19, "_s2_count_init")
    asm.movz(0, 0)
    asm.label("_s2_union_loop")

    # Find root of u = fe1_eff[i] with path halving
    asm.ldr_w_reg_lsl2(1, 23, 0)
    asm.label("_s2_find_u")
    asm.ldr_w_reg_lsl2(2, 22, 1)
    asm.cmp(2, 1)
    asm.b_cond("eq", "_s2_found_u")
    asm.ldr_w_reg_lsl2(3, 22, 2)
    asm.str_w_reg_lsl2(3, 22, 1)
    asm.mov(1, 3)
    asm.b("_s2_find_u")
    asm.label("_s2_found_u")

    # Find root of v = G1 + fe2_eff[i] with path halving
    asm.ldr_w_reg_lsl2(4, 24, 0)
    asm.add(4, 4, 20)
    asm.label("_s2_find_v")
    asm.ldr_w_reg_lsl2(5, 22, 4)
    asm.cmp(5, 4)
    asm.b_cond("eq", "_s2_found_v")
    asm.ldr_w_reg_lsl2(6, 22, 5)
    asm.str_w_reg_lsl2(6, 22, 4)
    asm.mov(4, 6)
    asm.b("_s2_find_v")
    asm.label("_s2_found_v")

    asm.cmp(1, 4)
    asm.b_cond("eq", "_s2_union_next")
    asm.str_w_reg_lsl2(4, 22, 1)
    asm.label("_s2_union_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s2_union_loop")

    # Count active roots in FE1 and FE2 (bottom-tested)
    asm.label("_s2_count_init")
    _ld_s(asm, 25, S_CNT1)
    _ld_s(asm, 26, S_CNT2)
    asm.movz(9, 0)  # n_comp

    asm.cbz(20, "_s2_cnt2_init")
    asm.movz(0, 0)
    asm.label("_s2_cnt1")
    asm.ldr_w_reg_lsl2(1, 25, 0)
    asm.cbz(1, "_s2_cnt1_next")
    asm.ldr_w_reg_lsl2(2, 22, 0)
    asm.cmp(2, 0)
    asm.b_cond("ne", "_s2_cnt1_next")
    asm.add_imm(9, 9, 1)
    asm.label("_s2_cnt1_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_s2_cnt1")

    asm.label("_s2_cnt2_init")
    asm.cbz(21, "_s2_done")
    asm.movz(0, 0)
    asm.label("_s2_cnt2")
    asm.ldr_w_reg_lsl2(1, 26, 0)
    asm.cbz(1, "_s2_cnt2_next")
    asm.add(3, 0, 20)
    asm.ldr_w_reg_lsl2(2, 22, 3)
    asm.cmp(2, 3)
    asm.b_cond("ne", "_s2_cnt2_next")
    asm.add_imm(9, 9, 1)
    asm.label("_s2_cnt2_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 21)
    asm.b_cond("lo", "_s2_cnt2")

    asm.label("_s2_done")
    _st_s(asm, 9, S_N_COMP)
    _ld_s(asm, 10, S_G1_ACT)
    _ld_s(asm, 11, S_G2_ACT)
    asm.add(10, 10, 11)
    asm.sub(10, 10, 9)
    _st_s(asm, 10, S_DF_A)


def _emit_stage3_nested_fe(asm: Arm64Asm) -> None:
    """Detect whether FE1 and/or FE2 are nested inside CRV1 clusters -> DF_A_NON_NESTED."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_CL_EFF)
    asm.mov_imm64(25, 0xFFFFFFFF)  # uint32 sentinel

    # Check FE1 nested -> X21
    _ld_s(asm, 22, S_G1)
    _ld_s(asm, 23, S_SEEN1)
    _ld_s(asm, 24, S_FE1_EFF)
    asm.cbz(22, "_s3_scan1_init")
    asm.movz(0, 0)
    asm.label("_s3_init1")
    asm.str_w_reg_lsl2(25, 23, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 22)
    asm.b_cond("lo", "_s3_init1")

    asm.label("_s3_scan1_init")
    asm.movz(21, 1)  # fe1_nested = 1
    asm.cbz(19, "_s3_check2")
    asm.movz(0, 0)
    asm.label("_s3_scan1")
    asm.ldr_w_reg_lsl2(1, 24, 0)  # f
    asm.ldr_w_reg_lsl2(2, 20, 0)  # c
    asm.ldr_w_reg_lsl2(3, 23, 1)  # seen[f]
    asm.cmp(3, 25)
    asm.b_cond("ne", "_s3_cmp1")
    asm.str_w_reg_lsl2(2, 23, 1)
    asm.b("_s3_scan1_next")
    asm.label("_s3_cmp1")
    asm.cmp(3, 2)
    asm.b_cond("eq", "_s3_scan1_next")
    asm.movz(21, 0)
    asm.b("_s3_check2")
    asm.label("_s3_scan1_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s3_scan1")

    # Check FE2 nested -> X26
    asm.label("_s3_check2")
    _ld_s(asm, 22, S_G2)
    _ld_s(asm, 23, S_SEEN2)
    _ld_s(asm, 24, S_FE2_EFF)
    asm.cbz(22, "_s3_scan2_init")
    asm.movz(0, 0)
    asm.label("_s3_init2")
    asm.str_w_reg_lsl2(25, 23, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 22)
    asm.b_cond("lo", "_s3_init2")

    asm.label("_s3_scan2_init")
    asm.movz(26, 1)  # fe2_nested = 1
    asm.cbz(19, "_s3_compute")
    asm.movz(0, 0)
    asm.label("_s3_scan2")
    asm.ldr_w_reg_lsl2(1, 24, 0)
    asm.ldr_w_reg_lsl2(2, 20, 0)
    asm.ldr_w_reg_lsl2(3, 23, 1)
    asm.cmp(3, 25)
    asm.b_cond("ne", "_s3_cmp2")
    asm.str_w_reg_lsl2(2, 23, 1)
    asm.b("_s3_scan2_next")
    asm.label("_s3_cmp2")
    asm.cmp(3, 2)
    asm.b_cond("eq", "_s3_scan2_next")
    asm.movz(26, 0)
    asm.b("_s3_compute")
    asm.label("_s3_scan2_next")
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 19)
    asm.b_cond("lo", "_s3_scan2")

    # df_a_non_nested: both->0, fe1->G2_act, fe2->G1_act, neither->df_a
    asm.label("_s3_compute")
    _ld_s(asm, 10, S_DF_A)
    asm.cbz(21, "_s3_not_f1")
    asm.cbz(26, "_s3_only_f1")
    asm.movz(10, 0)
    asm.b("_s3_store")
    asm.label("_s3_only_f1")
    _ld_s(asm, 10, S_G2_ACT)
    asm.b("_s3_store")
    asm.label("_s3_not_f1")
    asm.cbz(26, "_s3_store")
    _ld_s(asm, 10, S_G1_ACT)
    asm.label("_s3_store")
    _st_s(asm, 10, S_DF_A_NN)


def _emit_stage4_map_demeaning(asm: Arm64Asm) -> None:
    """Method of Alternating Projections (FWL demeaning), column-outer for L2 residency."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    asm.add_imm(20, 20, 1)  # K + 1 columns
    _ld_s(asm, 21, S_Z)
    _ld_s(asm, 22, S_N_STRIDE)
    asm.lsl_imm(22, 22, 3)  # column byte stride = N_stride * 8
    _ld_s(asm, 23, S_GSUM)

    asm.movz(27, 0)  # max_iters = 0
    asm.movz(25, 0)  # col = 0
    asm.mov(26, 21)  # col_ptr = Z

    asm.label("_s4_col")
    asm.movz(24, 0)  # iter = 0
    asm.label("_s4_iter")
    asm.add_imm(24, 24, 1)
    asm.fmov_d_x(0, XZR)  # d0 = max_delta = 0.0

    # Sweep FE1 on col_ptr
    asm.mov(0, 26)
    asm.mov(1, 19)
    _ld_s(asm, 2, S_FE1_EFF)
    _ld_s(asm, 3, S_G1)
    asm.mov(4, 23)
    _ld_s(asm, 5, S_INV1)
    asm.bl("_map_sweep")

    # Sweep FE2 on col_ptr
    asm.mov(0, 26)
    asm.mov(1, 19)
    _ld_s(asm, 2, S_FE2_EFF)
    _ld_s(asm, 3, S_G2)
    asm.mov(4, 23)
    _ld_s(asm, 5, S_INV2)
    asm.bl("_map_sweep")

    asm.ldr_d_lit(1, "c_tol")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_s4_col_done")
    asm.cmp_imm(24, 500)
    asm.b_cond("lo", "_s4_iter")

    asm.label("_s4_col_done")
    asm.cmp(24, 27)
    asm.b_cond("ls", "_s4_col_next")
    asm.mov(27, 24)

    asm.label("_s4_col_next")
    asm.add(26, 26, 22)
    asm.add_imm(25, 25, 1)
    asm.cmp(25, 20)
    asm.b_cond("lo", "_s4_col")

    _st_s(asm, 27, S_MAP_ITERS)


def _emit_stage5_gram_gj_beta(asm: Arm64Asm) -> None:
    """NEON 128-bit FP64 SIMD X'X and X'y + partial-pivot Gauss-Jordan inversion + beta."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_Z)
    _ld_s(asm, 22, S_N_STRIDE)
    asm.lsl_imm(22, 22, 3)  # col byte stride
    _ld_s(asm, 23, S_XTX)
    _ld_s(asm, 24, S_XTY)

    # Xty[a] = dot_neon(Z[a+1], Z[0]) and XtX[a, b] = dot_neon(Z[a+1], Z[b+1])
    asm.movz(25, 0)  # a = 0
    asm.label("_s5_a_loop")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_s5_gj_init")

    asm.add_imm(9, 25, 1)
    asm.mul(26, 9, 22)
    asm.add(26, 21, 26)  # x26 = ptr to X_a

    # Xty[a]
    asm.mov(0, 26)
    asm.mov(1, 21)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.str_d_reg_lsl3(0, 24, 25)

    # Upper triangle b = a..K-1
    asm.mov(27, 25)
    asm.label("_s5_b_loop")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_s5_a_next")

    asm.add_imm(9, 27, 1)
    asm.mul(1, 9, 22)
    asm.add(1, 21, 1)  # ptr to X_b
    asm.mov(0, 26)
    asm.mov(2, 19)
    asm.bl("_dot_neon")

    # Store symmetric XtX[a*K + b] and XtX[b*K + a]
    asm.mul(9, 25, 20)
    asm.add(9, 9, 27)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.mul(9, 27, 20)
    asm.add(9, 9, 25)
    asm.str_d_reg_lsl3(0, 23, 9)

    asm.add_imm(27, 27, 1)
    asm.b("_s5_b_loop")

    asm.label("_s5_a_next")
    asm.add_imm(25, 25, 1)
    asm.b("_s5_a_loop")

    # --- Partial-pivot Gauss-Jordan inversion: [XtX | I_K] -> XtX_inv ---
    asm.label("_s5_gj_init")
    _ld_s(asm, 21, S_AUG)  # x21 = AUG
    asm.lsl_imm(22, 20, 1)  # x22 = W = 2*K
    asm.ldr_d_lit(6, "c_one")
    asm.fmov_d_x(7, XZR)

    # Fill AUG[r*W + c] = XtX[r*K + c], AUG[r*W + K + c] = (r == c ? 1 : 0)
    asm.movz(0, 0)  # r
    asm.label("_s5_fill_r")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_s5_gj_col_init")
    asm.movz(1, 0)  # c
    asm.label("_s5_fill_c")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_s5_fill_r_next")
    asm.mul(2, 0, 20)
    asm.add(2, 2, 1)
    asm.ldr_d_reg_lsl3(0, 23, 2)
    asm.mul(3, 0, 22)
    asm.add(3, 3, 1)
    asm.str_d_reg_lsl3(0, 21, 3)
    asm.add(4, 3, 20)  # r*W + c + K
    asm.cmp(0, 1)
    asm.b_cond("eq", "_s5_id_one")
    asm.str_d_reg_lsl3(7, 21, 4)
    asm.b("_s5_fill_c_next")
    asm.label("_s5_id_one")
    asm.str_d_reg_lsl3(6, 21, 4)
    asm.label("_s5_fill_c_next")
    asm.add_imm(1, 1, 1)
    asm.b("_s5_fill_c")
    asm.label("_s5_fill_r_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s5_fill_r")

    # Gauss-Jordan main loop over col = 0..K-1 (x25 = col)
    asm.label("_s5_gj_col_init")
    asm.movz(25, 0)
    asm.label("_s5_gj_col")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_s5_gj_extract")

    # Find pivot row in col..K-1
    asm.mov(26, 25)  # piv = col
    asm.mul(2, 25, 22)
    asm.add(2, 2, 25)
    asm.ldr_d_reg_lsl3(0, 21, 2)
    asm.fabs_d(0, 0)  # d0 = max_val
    asm.add_imm(0, 25, 1)  # row = col + 1
    asm.label("_s5_piv_loop")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_s5_piv_done")
    asm.mul(2, 0, 22)
    asm.add(2, 2, 25)
    asm.ldr_d_reg_lsl3(1, 21, 2)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_s5_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(26, 0)
    asm.label("_s5_piv_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s5_piv_loop")

    # Swap row col and row piv if piv != col
    asm.label("_s5_piv_done")
    asm.cmp(26, 25)
    asm.b_cond("eq", "_s5_scale_piv")
    asm.mul(3, 25, 22)  # col * W
    asm.mul(4, 26, 22)  # piv * W
    asm.movz(0, 0)
    asm.label("_s5_swap_loop")
    asm.cmp(0, 22)
    asm.b_cond("hs", "_s5_scale_piv")
    asm.add(5, 3, 0)
    asm.add(6, 4, 0)
    asm.ldr_d_reg_lsl3(0, 21, 5)
    asm.ldr_d_reg_lsl3(1, 21, 6)
    asm.str_d_reg_lsl3(1, 21, 5)
    asm.str_d_reg_lsl3(0, 21, 6)
    asm.add_imm(0, 0, 1)
    asm.b("_s5_swap_loop")

    # Scale pivot row by 1.0 / AUG[col*W + col]
    asm.label("_s5_scale_piv")
    asm.mul(3, 25, 22)
    asm.add(2, 3, 25)
    asm.ldr_d_reg_lsl3(0, 21, 2)
    asm.fdiv_d(0, 6, 0)  # d0 = inv_piv (d6 = 1.0)
    asm.movz(1, 0)
    asm.label("_s5_scale_loop")
    asm.cmp(1, 22)
    asm.b_cond("hs", "_s5_elim_init")
    asm.add(5, 3, 1)
    asm.ldr_d_reg_lsl3(1, 21, 5)
    asm.fmul_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 21, 5)
    asm.add_imm(1, 1, 1)
    asm.b("_s5_scale_loop")

    # Eliminate all rows row != col
    asm.label("_s5_elim_init")
    asm.movz(0, 0)  # row = 0
    asm.label("_s5_elim_row")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_s5_gj_col_next")
    asm.cmp(0, 25)
    asm.b_cond("eq", "_s5_elim_row_next")
    asm.mul(4, 0, 22)  # row * W
    asm.add(2, 4, 25)
    asm.ldr_d_reg_lsl3(2, 21, 2)  # d2 = factor
    asm.movz(1, 0)  # j = 0
    asm.label("_s5_elim_j")
    asm.cmp(1, 22)
    asm.b_cond("hs", "_s5_elim_row_next")
    asm.add(5, 3, 1)  # col*W + j
    asm.add(7, 4, 1)  # row*W + j
    asm.ldr_d_reg_lsl3(3, 21, 5)
    asm.ldr_d_reg_lsl3(4, 21, 7)
    asm.fmsub_d(4, 2, 3, 4)  # d4 = d4 - factor * piv_row[j]
    asm.str_d_reg_lsl3(4, 21, 7)
    asm.add_imm(1, 1, 1)
    asm.b("_s5_elim_j")
    asm.label("_s5_elim_row_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s5_elim_row")

    asm.label("_s5_gj_col_next")
    asm.add_imm(25, 25, 1)
    asm.b("_s5_gj_col")

    # Extract right half into XtX_inv
    asm.label("_s5_gj_extract")
    _ld_s(asm, 23, S_XTX_INV)
    asm.movz(0, 0)
    asm.label("_s5_ext_r")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_s5_beta_init")
    asm.movz(1, 0)
    asm.label("_s5_ext_c")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_s5_ext_r_next")
    asm.mul(2, 0, 22)
    asm.add(2, 2, 20)
    asm.add(2, 2, 1)
    asm.ldr_d_reg_lsl3(0, 21, 2)
    asm.mul(3, 0, 20)
    asm.add(3, 3, 1)
    asm.str_d_reg_lsl3(0, 23, 3)
    asm.add_imm(1, 1, 1)
    asm.b("_s5_ext_c")
    asm.label("_s5_ext_r_next")
    asm.add_imm(0, 0, 1)
    asm.b("_s5_ext_r")

    # beta[a] = sum_b XtX_inv[a*K + b] * Xty[b]
    asm.label("_s5_beta_init")
    _ld_s(asm, 25, S_BETA)
    asm.movz(0, 0)  # a
    asm.label("_s5_beta_a")
    asm.cmp(0, 20)
    asm.b_cond("hs", "_s5_done")
    asm.fmov_d_x(0, XZR)
    asm.mul(3, 0, 20)
    asm.movz(1, 0)  # b
    asm.label("_s5_beta_b")
    asm.cmp(1, 20)
    asm.b_cond("hs", "_s5_beta_store")
    asm.add(4, 3, 1)
    asm.ldr_d_reg_lsl3(1, 23, 4)
    asm.ldr_d_reg_lsl3(2, 24, 1)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(1, 1, 1)
    asm.b("_s5_beta_b")
    asm.label("_s5_beta_store")
    asm.str_d_reg_lsl3(0, 25, 0)
    asm.add_imm(0, 0, 1)
    asm.b("_s5_beta_a")
    asm.label("_s5_done")


def _emit_stage6_residuals_and_vcov(asm: Arm64Asm) -> None:
    """Streaming NEON FP64 residuals, R2_full, R2_within, SE_IID, SE_HC1, SE_CRV1, TSTAT_CRV1."""
    _ld_s(asm, 19, S_N_EFF)
    _ld_s(asm, 20, S_K)
    _ld_s(asm, 21, S_Z)
    _ld_s(asm, 22, S_N_STRIDE)
    asm.lsl_imm(22, 22, 3)  # col byte stride
    _ld_s(asm, 23, S_BETA)

    # 1. TSS_within = dot(Z[0], Z[0]) via 8-wide NEON FP64
    asm.mov(0, 21)
    asm.mov(1, 21)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    _st_sd(asm, 0, S_TSS_WITHIN)

    # 2. Overwrite Z[0] in-place with e_i = y_tilde_i - sum_k beta[k] * Z[k+1][i]
    asm.cbz(20, "_s6_rss")
    asm.movz(24, 0)  # k = 0
    asm.add(25, 21, 22)  # &Z[1][0]
    asm.label("_s6_res_k")
    asm.mov(0, 21)
    asm.mov(1, 25)
    asm.mov(2, 19)
    asm.ldr_d_reg_lsl3(0, 23, 24)
    asm.bl("_axpy_neg_neon")
    asm.add(25, 25, 22)
    asm.add_imm(24, 24, 1)
    asm.cmp(24, 20)
    asm.b_cond("lo", "_s6_res_k")

    # 3. RSS = dot(Z[0], Z[0]) via 8-wide NEON FP64
    asm.label("_s6_rss")
    asm.mov(0, 21)
    asm.mov(1, 21)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    _st_sd(asm, 0, S_RSS)

    # 4. Overwrite Z[k+1][i] *= e_i (in-place NEON) and scatter-accumulate column-major U[k][cl_eff[i]]
    _ld_s(asm, 26, S_U)
    _ld_s(asm, 27, S_GCL_STRIDE)
    asm.lsl_imm(27, 27, 3)  # U column byte stride
    asm.cbz(20, "_s6_hc1_meat")
    asm.movz(24, 0)  # k = 0
    asm.add(25, 21, 22)  # &Z[1][0]
    asm.label("_s6_ex_k")
    asm.mov(0, 25)
    asm.mov(1, 21)
    asm.mov(2, 19)
    asm.bl("_mul_inplace_neon")
    asm.mov(0, 25)
    asm.mov(1, 19)
    _ld_s(asm, 2, S_CL_EFF)
    asm.mov(3, 26)
    asm.bl("_scatter_add")
    asm.add(25, 25, 22)
    asm.add(26, 26, 27)
    asm.add_imm(24, 24, 1)
    asm.cmp(24, 20)
    asm.b_cond("lo", "_s6_ex_k")

    # 5. meat_hc1[a, b] = dot_neon(Z[a+1], Z[b+1], N_eff) (symmetric store)
    asm.label("_s6_hc1_meat")
    _ld_s(asm, 23, S_MEAT_HC1)
    asm.cbz(20, "_s6_cl_meat")
    asm.movz(24, 0)  # a
    asm.label("_s6_hc1_a")
    asm.add_imm(9, 24, 1)
    asm.mul(26, 9, 22)
    asm.add(26, 21, 26)  # &Z[a+1][0]
    asm.mov(25, 24)  # b = a
    asm.label("_s6_hc1_b")
    asm.add_imm(9, 25, 1)
    asm.mul(1, 9, 22)
    asm.add(1, 21, 1)  # &Z[b+1][0]
    asm.mov(0, 26)
    asm.mov(2, 19)
    asm.bl("_dot_neon")
    asm.mul(9, 24, 20)
    asm.add(9, 9, 25)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.mul(9, 25, 20)
    asm.add(9, 9, 24)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(25, 25, 1)
    asm.cmp(25, 20)
    asm.b_cond("lo", "_s6_hc1_b")
    asm.add_imm(24, 24, 1)
    asm.cmp(24, 20)
    asm.b_cond("lo", "_s6_hc1_a")

    # 6. meat_cl[a, b] = dot_neon(U[a], U[b], G_cl) (symmetric store)
    asm.label("_s6_cl_meat")
    _ld_s(asm, 23, S_MEAT_CL)
    _ld_s(asm, 26, S_U)
    _ld_s(asm, 27, S_GCL_STRIDE)
    asm.lsl_imm(27, 27, 3)
    _ld_s(asm, 21, S_GCL)
    asm.cbz(20, "_s6_r2")
    asm.movz(24, 0)  # a
    asm.label("_s6_cl_a")
    asm.mul(22, 24, 27)
    asm.add(22, 26, 22)  # &U[a][0]
    asm.mov(25, 24)  # b = a
    asm.label("_s6_cl_b")
    asm.mul(1, 25, 27)
    asm.add(1, 26, 1)  # &U[b][0]
    asm.mov(0, 22)
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.mul(9, 24, 20)
    asm.add(9, 9, 25)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.mul(9, 25, 20)
    asm.add(9, 9, 24)
    asm.str_d_reg_lsl3(0, 23, 9)
    asm.add_imm(25, 25, 1)
    asm.cmp(25, 20)
    asm.b_cond("lo", "_s6_cl_b")
    asm.add_imm(24, 24, 1)
    asm.cmp(24, 20)
    asm.b_cond("lo", "_s6_cl_a")

    # R2_full = 1.0 - RSS / TSS_full, R2_within = 1.0 - RSS / TSS_within
    asm.label("_s6_r2")
    asm.ldr_d_lit(6, "c_one")
    _ld_sd(asm, 0, S_RSS)
    _ld_sd(asm, 1, S_TSS_FULL)
    asm.fdiv_d(2, 0, 1)
    asm.fsub_d(2, 6, 2)
    _st_sd(asm, 2, S_R2_FULL)

    _ld_sd(asm, 1, S_TSS_WITHIN)
    asm.fdiv_d(2, 0, 1)
    asm.fsub_d(2, 6, 2)
    _st_sd(asm, 2, S_R2_WITHIN)

    # SE_IID[k] = sqrt(XtX_inv[k*K + k] * RSS / (N_eff - K - df_a))
    _ld_s(asm, 10, S_DF_A)
    asm.sub(11, 19, 20)
    asm.sub(11, 11, 10)  # dof_resid = N_eff - K - df_a
    asm.ucvtf_d_x(1, 11)  # d1 = (double)dof_resid
    asm.fdiv_d(2, 0, 1)  # d2 = s2 = RSS / dof_resid
    _ld_s(asm, 21, S_XTX_INV)
    _ld_s(asm, 22, S_SE_IID)
    asm.cbz(20, "_s6_hc1_se")
    asm.movz(0, 0)
    asm.label("_s6_iid")
    asm.mul(2, 0, 20)
    asm.add(2, 2, 0)
    asm.ldr_d_reg_lsl3(3, 21, 2)
    asm.fmul_d(3, 3, 2)
    asm.fsqrt_d(3, 3)
    asm.str_d_reg_lsl3(3, 22, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_s6_iid")

    # SE_HC1 via _sandwich_diag(XtX_inv, meat_hc1, tmp_mat, se_hc1, K, N_eff / dof_resid)
    asm.label("_s6_hc1_se")
    asm.ucvtf_d_x(0, 19)
    asm.fdiv_d(0, 0, 1)  # scale = N_eff / dof_resid
    asm.mov(0, 21)
    _ld_s(asm, 1, S_MEAT_HC1)
    _ld_s(asm, 2, S_TMP_MAT)
    _ld_s(asm, 3, S_SE_HC1)
    asm.mov(4, 20)
    asm.bl("_sandwich_diag")

    # q_c = (G_cl_act / (G_cl_act - 1)) * ((N_eff - 1) / (N_eff - K - df_a_non_nested))
    _ld_s(asm, 9, S_GCL_ACT)
    asm.sub_imm(10, 9, 1)
    asm.ucvtf_d_x(0, 9)
    asm.ucvtf_d_x(1, 10)
    asm.fdiv_d(0, 0, 1)

    asm.sub_imm(9, 19, 1)  # N_eff - 1
    _ld_s(asm, 10, S_DF_A_NN)
    asm.sub(11, 19, 20)
    asm.sub(11, 11, 10)  # N_eff - K - df_a_non_nested
    asm.ucvtf_d_x(2, 9)
    asm.ucvtf_d_x(3, 11)
    asm.fdiv_d(2, 2, 3)
    asm.fmul_d(0, 0, 2)  # d0 = q_c

    asm.mov(0, 21)
    _ld_s(asm, 1, S_MEAT_CL)
    _ld_s(asm, 2, S_TMP_MAT)
    _ld_s(asm, 3, S_SE_CRV1)
    asm.mov(4, 20)
    asm.bl("_sandwich_diag")

    # TSTAT_CRV1[k] = beta[k] / SE_CRV1[k]
    _ld_s(asm, 21, S_BETA)
    _ld_s(asm, 22, S_SE_CRV1)
    _ld_s(asm, 23, S_TSTAT_CRV1)
    asm.cbz(20, "_s6_done")
    asm.movz(0, 0)
    asm.label("_s6_tstat")
    asm.ldr_d_reg_lsl3(0, 21, 0)
    asm.ldr_d_reg_lsl3(1, 22, 0)
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 23, 0)
    asm.add_imm(0, 0, 1)
    asm.cmp(0, 20)
    asm.b_cond("lo", "_s6_tstat")
    asm.label("_s6_done")


def _emit_stage7_output_and_exit(asm: Arm64Asm) -> None:
    """Print clean KEY=VALUE output to stdout, unmap memory, and exit(0)."""
    u64_fields = [
        ("s_n_input", b"N_INPUT=", S_N),
        ("s_n_eff", b"N_EFF=", S_N_EFF),
        ("s_n_drop", b"N_DROPPED_SINGLETONS=", S_N_DROPPED),
        ("s_g1_act", b"G1_ACTIVE=", S_G1_ACT),
        ("s_g2_act", b"G2_ACTIVE=", S_G2_ACT),
        ("s_n_comp", b"N_COMPONENTS=", S_N_COMP),
        ("s_df_a", b"DF_A=", S_DF_A),
        ("s_df_a_nn", b"DF_A_NON_NESTED=", S_DF_A_NN),
        ("s_gcl_act", b"G_CL_ACTIVE=", S_GCL_ACT),
        ("s_map_it", b"MAP_ITERS=", S_MAP_ITERS),
    ]
    for lbl, text, slot in u64_fields:
        asm.add_rodata(lbl, text, align=4)
        asm.adr(0, lbl)
        asm.movz(1, len(text))
        _ld_s(asm, 2, slot)
        asm.bl("_print_kv_u64")

    f64_fields = [
        ("s_r2_full", b"R2_FULL=", S_R2_FULL),
        ("s_r2_within", b"R2_WITHIN=", S_R2_WITHIN),
    ]
    for lbl, text, slot in f64_fields:
        asm.add_rodata(lbl, text, align=4)
        asm.adr(0, lbl)
        asm.movz(1, len(text))
        _ld_sd(asm, 0, slot)
        asm.bl("_print_kv_f64")

    vec_fields = [
        ("s_beta", b"BETA_", S_BETA),
        ("s_se_iid", b"SE_IID_", S_SE_IID),
        ("s_se_hc1", b"SE_HC1_", S_SE_HC1),
        ("s_se_crv1", b"SE_CRV1_", S_SE_CRV1),
        ("s_tstat", b"TSTAT_CRV1_", S_TSTAT_CRV1),
    ]
    _ld_s(asm, 19, S_K)
    for lbl, text, slot in vec_fields:
        asm.add_rodata(lbl, text, align=4)
        asm.adr(0, lbl)
        asm.movz(1, len(text))
        _ld_s(asm, 2, slot)
        asm.mov(3, 19)
        asm.bl("_print_vec_f64")

    # SYS_munmap(ws_ptr, ws_size) and SYS_munmap(file_ptr, file_size)
    _ld_s(asm, 0, S_WS_PTR)
    _ld_s(asm, 1, S_WS_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    _ld_s(asm, 0, S_FILE_PTR)
    _ld_s(asm, 1, S_FILE_SIZE)
    asm.movz(16, SYS_MUNMAP)
    asm.svc(0x80)

    asm.add_imm(SP, SP, STATE_SIZE)
    emit_exit(asm, 0)


def _emit_subroutines(asm: Arm64Asm) -> None:
    """Emit leaf compute subroutines and stdout KV formatting routines."""
    asm.add_rodata("s_eq", b"=", align=4)
    asm.add_rodata("s_nl", b"\n", align=4)

    # ------------------------------------------------------------------
    # _map_sweep(x0=col_ptr, x1=n_eff, x2=fe_ptr, x3=G, x4=gsum, x5=inv_cnt, d0=max_delta)
    # Leaf subroutine: 4x-unrolled bottom-tested accumulate & subtract, branchless fmaxnm
    # Clobbers x6-x13, d1-d7, d16; updates d0 = max(d0, max_g |mean_g|)
    # ------------------------------------------------------------------
    asm.label("_map_sweep")
    # Zero gsum[0..G-1] using 128-bit zero-idiom movi.2d + stp q (4 doubles/iter)
    asm.movi_2d_zero(1)
    asm.mov(8, 4)
    asm.lsr_imm(6, 3, 2)
    asm.cbz(6, "_ms_z_tail")
    asm.label("_ms_z4")
    asm.stp_q(1, 1, 8, 0)
    asm.add_imm(8, 8, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_ms_z4")
    asm.label("_ms_z_tail")
    asm.movz(13, 3)
    asm.and_reg(6, 3, 13)
    asm.cbz(6, "_ms_acc_init")
    asm.label("_ms_z1")
    asm.str(XZR, 8, 0)
    asm.add_imm(8, 8, 8)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_ms_z1")

    # Scatter-accumulate gsum[fe[i]] += col[i] (4x unrolled, bottom-tested, exact FP64 order)
    asm.label("_ms_acc_init")
    asm.mov(8, 0)  # col_ptr
    asm.mov(9, 2)  # fe_ptr
    asm.lsr_imm(6, 1, 2)
    asm.cbz(6, "_ms_acc_tail")
    asm.label("_ms_acc4")
    asm.ldp_w(7, 10, 9, 0)
    asm.ldp_w(11, 12, 9, 8)
    asm.ldp_d(1, 2, 8, 0)
    asm.ldp_d(3, 4, 8, 16)
    asm.ldr_d_reg_lsl3(5, 4, 7)
    asm.fadd_d(5, 5, 1)
    asm.str_d_reg_lsl3(5, 4, 7)
    asm.ldr_d_reg_lsl3(5, 4, 10)
    asm.fadd_d(5, 5, 2)
    asm.str_d_reg_lsl3(5, 4, 10)
    asm.ldr_d_reg_lsl3(5, 4, 11)
    asm.fadd_d(5, 5, 3)
    asm.str_d_reg_lsl3(5, 4, 11)
    asm.ldr_d_reg_lsl3(5, 4, 12)
    asm.fadd_d(5, 5, 4)
    asm.str_d_reg_lsl3(5, 4, 12)
    asm.add_imm(9, 9, 16)
    asm.add_imm(8, 8, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_ms_acc4")
    asm.label("_ms_acc_tail")
    asm.movz(13, 3)
    asm.and_reg(6, 1, 13)
    asm.cbz(6, "_ms_mean_init")
    asm.label("_ms_acc1")
    asm.ldr_w(7, 9, 0)
    asm.add_imm(9, 9, 4)
    asm.ldr_d_post(1, 8, 8)
    asm.ldr_d_reg_lsl3(5, 4, 7)
    asm.fadd_d(5, 5, 1)
    asm.str_d_reg_lsl3(5, 4, 7)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_ms_acc1")

    # Scale group sums by inv_cnt and track max_delta via branchless fmaxnm (bottom-tested)
    asm.label("_ms_mean_init")
    asm.cbz(3, "_ms_sub_init")
    asm.mov(8, 4)
    asm.mov(9, 5)
    asm.mov(6, 3)
    asm.label("_ms_mean")
    asm.ldr_d(1, 8, 0)
    asm.ldr_d_post(2, 9, 8)
    asm.fmul_d(1, 1, 2)
    asm.str_d_post(1, 8, 8)
    asm.fabs_d(3, 1)
    asm.fmaxnm_d(0, 0, 3)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_ms_mean")

    # Subtract group means col[i] -= gsum[fe[i]] (4x unrolled independent gathers, bottom-tested)
    asm.label("_ms_sub_init")
    asm.mov(8, 0)
    asm.mov(9, 2)
    asm.lsr_imm(6, 1, 2)
    asm.cbz(6, "_ms_sub_tail")
    asm.label("_ms_sub4")
    asm.ldp_w(7, 10, 9, 0)
    asm.ldp_w(11, 12, 9, 8)
    asm.ldp_d(1, 2, 8, 0)
    asm.ldp_d(3, 4, 8, 16)
    asm.ldr_d_reg_lsl3(5, 4, 7)
    asm.ldr_d_reg_lsl3(6, 4, 10)
    asm.ldr_d_reg_lsl3(7, 4, 11)
    asm.ldr_d_reg_lsl3(16, 4, 12)
    asm.fsub_d(1, 1, 5)
    asm.fsub_d(2, 2, 6)
    asm.fsub_d(3, 3, 7)
    asm.fsub_d(4, 4, 16)
    asm.stp_d(1, 2, 8, 0)
    asm.stp_d(3, 4, 8, 16)
    asm.add_imm(9, 9, 16)
    asm.add_imm(8, 8, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_ms_sub4")
    asm.label("_ms_sub_tail")
    asm.movz(13, 3)
    asm.and_reg(6, 1, 13)
    asm.cbz(6, "_ms_ret")
    asm.label("_ms_sub1")
    asm.ldr_w(7, 9, 0)
    asm.add_imm(9, 9, 4)
    asm.ldr_d(1, 8, 0)
    asm.ldr_d_reg_lsl3(5, 4, 7)
    asm.fsub_d(1, 1, 5)
    asm.str_d_post(1, 8, 8)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_ms_sub1")

    asm.label("_ms_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _scatter_add(x0=src_ptr, x1=n, x2=id_ptr, x3=dst_buf)
    # 4x-unrolled bottom-tested scatter-accumulate: dst[id[i]] += src[i]
    # ------------------------------------------------------------------
    asm.label("_scatter_add")
    asm.mov(8, 0)
    asm.mov(9, 2)
    asm.lsr_imm(6, 1, 2)
    asm.cbz(6, "_sa_tail")
    asm.label("_sa_loop4")
    asm.ldp_w(7, 10, 9, 0)
    asm.ldp_w(11, 12, 9, 8)
    asm.ldp_d(1, 2, 8, 0)
    asm.ldp_d(3, 4, 8, 16)
    asm.ldr_d_reg_lsl3(5, 3, 7)
    asm.fadd_d(5, 5, 1)
    asm.str_d_reg_lsl3(5, 3, 7)
    asm.ldr_d_reg_lsl3(5, 3, 10)
    asm.fadd_d(5, 5, 2)
    asm.str_d_reg_lsl3(5, 3, 10)
    asm.ldr_d_reg_lsl3(5, 3, 11)
    asm.fadd_d(5, 5, 3)
    asm.str_d_reg_lsl3(5, 3, 11)
    asm.ldr_d_reg_lsl3(5, 3, 12)
    asm.fadd_d(5, 5, 4)
    asm.str_d_reg_lsl3(5, 3, 12)
    asm.add_imm(9, 9, 16)
    asm.add_imm(8, 8, 32)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_sa_loop4")
    asm.label("_sa_tail")
    asm.movz(13, 3)
    asm.and_reg(6, 1, 13)
    asm.cbz(6, "_sa_ret")
    asm.label("_sa_tloop")
    asm.ldr_w(7, 9, 0)
    asm.add_imm(9, 9, 4)
    asm.ldr_d_post(1, 8, 8)
    asm.ldr_d_reg_lsl3(5, 3, 7)
    asm.fadd_d(5, 5, 1)
    asm.str_d_reg_lsl3(5, 3, 7)
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_sa_tloop")
    asm.label("_sa_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _dot_neon(x0=a_ptr, x1=b_ptr, x2=n) -> d0
    # 4-accumulator (8-wide FP64, 64 B/iter) NEON dot product using movi.2d #0 zero-idiom
    # ------------------------------------------------------------------
    asm.label("_dot_neon")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(6)
    asm.movi_2d_zero(7)
    asm.lsr_imm(9, 2, 3)  # n // 8
    asm.cbz(9, "_dn_rem4")
    asm.label("_dn_loop8")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 1, 0)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(1, 3, 5)
    asm.ldp_q(16, 17, 0, 32)
    asm.ldp_q(18, 19, 1, 32)
    asm.fmla_2d(6, 16, 18)
    asm.fmla_2d(7, 17, 19)
    asm.add_imm(0, 0, 64)
    asm.add_imm(1, 1, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_dn_loop8")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(6, 6, 7)
    asm.fadd_2d(0, 0, 6)

    asm.label("_dn_rem4")
    asm.movz(10, 4)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_dn_rem2")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 1, 0)
    asm.fmla_2d(0, 2, 4)
    asm.fmla_2d(0, 3, 5)
    asm.add_imm(0, 0, 32)
    asm.add_imm(1, 1, 32)

    asm.label("_dn_rem2")
    asm.movz(10, 2)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_dn_hsum")
    asm.ldr_q_post(2, 0, 16)
    asm.ldr_q_post(3, 1, 16)
    asm.fmla_2d(0, 2, 3)

    asm.label("_dn_hsum")
    asm.faddp_d(0, 0)

    asm.movz(10, 1)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_dn_ret")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d(3, 1, 0)
    asm.fmadd_d(0, 2, 3, 0)

    asm.label("_dn_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _axpy_neg_neon(x0=dst_ptr, x1=src_ptr, x2=n, d0=alpha)
    # 8-wide NEON FP64 streaming fused multiply-subtract: dst[i] -= alpha * src[i]
    # ------------------------------------------------------------------
    asm.label("_axpy_neg_neon")
    asm.dup_2d_elem0(7, 0)
    asm.lsr_imm(9, 2, 3)
    asm.cbz(9, "_an_tail")
    asm.label("_an_loop8")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 1, 0)
    asm.fmls_2d(2, 4, 7)
    asm.fmls_2d(3, 5, 7)
    asm.stp_q(2, 3, 0, 0)
    asm.ldp_q(16, 17, 0, 32)
    asm.ldp_q(18, 19, 1, 32)
    asm.fmls_2d(16, 18, 7)
    asm.fmls_2d(17, 19, 7)
    asm.stp_q(16, 17, 0, 32)
    asm.add_imm(0, 0, 64)
    asm.add_imm(1, 1, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_an_loop8")
    asm.label("_an_tail")
    asm.movz(10, 7)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_an_ret")
    asm.label("_an_loop1")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d_post(3, 1, 8)
    asm.fmsub_d(2, 3, 0, 2)
    asm.str_d_post(2, 0, 8)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_an_loop1")
    asm.label("_an_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _mul_inplace_neon(x0=dst_ptr, x1=src_ptr, x2=n)
    # 8-wide NEON FP64 streaming multiply: dst[i] *= src[i]
    # ------------------------------------------------------------------
    asm.label("_mul_inplace_neon")
    asm.lsr_imm(9, 2, 3)
    asm.cbz(9, "_mi_tail")
    asm.label("_mi_loop8")
    asm.ldp_q(2, 3, 0, 0)
    asm.ldp_q(4, 5, 1, 0)
    asm.fmul_2d(2, 2, 4)
    asm.fmul_2d(3, 3, 5)
    asm.stp_q(2, 3, 0, 0)
    asm.ldp_q(16, 17, 0, 32)
    asm.ldp_q(18, 19, 1, 32)
    asm.fmul_2d(16, 16, 18)
    asm.fmul_2d(17, 17, 19)
    asm.stp_q(16, 17, 0, 32)
    asm.add_imm(0, 0, 64)
    asm.add_imm(1, 1, 64)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_mi_loop8")
    asm.label("_mi_tail")
    asm.movz(10, 7)
    asm.and_reg(9, 2, 10)
    asm.cbz(9, "_mi_ret")
    asm.label("_mi_loop1")
    asm.ldr_d(2, 0, 0)
    asm.ldr_d_post(3, 1, 8)
    asm.fmul_d(2, 2, 3)
    asm.str_d_post(2, 0, 8)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_mi_loop1")
    asm.label("_mi_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _sandwich_diag(x0=bread, x1=meat, x2=tmp, x3=out_se, x4=K, d0=scale)
    # Computes tmp = bread @ meat, then out_se[k] = sqrt(scale * (tmp @ bread)[k, k])
    # ------------------------------------------------------------------
    asm.label("_sandwich_diag")
    asm.movz(5, 0)  # i
    asm.label("_sw_i")
    asm.cmp(5, 4)
    asm.b_cond("hs", "_sw_diag_init")
    asm.movz(6, 0)  # j
    asm.label("_sw_j")
    asm.cmp(6, 4)
    asm.b_cond("hs", "_sw_i_next")
    asm.fmov_d_x(1, XZR)  # sum
    asm.movz(7, 0)  # l
    asm.label("_sw_l")
    asm.cmp(7, 4)
    asm.b_cond("hs", "_sw_store_tmp")
    asm.mul(8, 5, 4)
    asm.add(8, 8, 7)
    asm.ldr_d_reg_lsl3(2, 0, 8)  # bread[i, l]
    asm.mul(9, 7, 4)
    asm.add(9, 9, 6)
    asm.ldr_d_reg_lsl3(3, 1, 9)  # meat[l, j]
    asm.fmadd_d(1, 2, 3, 1)
    asm.add_imm(7, 7, 1)
    asm.b("_sw_l")
    asm.label("_sw_store_tmp")
    asm.mul(8, 5, 4)
    asm.add(8, 8, 6)
    asm.str_d_reg_lsl3(1, 2, 8)
    asm.add_imm(6, 6, 1)
    asm.b("_sw_j")
    asm.label("_sw_i_next")
    asm.add_imm(5, 5, 1)
    asm.b("_sw_i")

    # Diagonal of (tmp @ bread) * scale -> sqrt -> out_se[k]
    asm.label("_sw_diag_init")
    asm.movz(5, 0)  # k
    asm.label("_sw_dk")
    asm.cmp(5, 4)
    asm.b_cond("hs", "_sw_ret")
    asm.fmov_d_x(1, XZR)
    asm.movz(7, 0)  # l
    asm.label("_sw_dl")
    asm.cmp(7, 4)
    asm.b_cond("hs", "_sw_dk_store")
    asm.mul(8, 5, 4)
    asm.add(8, 8, 7)
    asm.ldr_d_reg_lsl3(2, 2, 8)  # tmp[k, l]
    asm.mul(9, 7, 4)
    asm.add(9, 9, 5)
    asm.ldr_d_reg_lsl3(3, 0, 9)  # bread[l, k]
    asm.fmadd_d(1, 2, 3, 1)
    asm.add_imm(7, 7, 1)
    asm.b("_sw_dl")
    asm.label("_sw_dk_store")
    asm.fmul_d(1, 1, 0)
    asm.fsqrt_d(1, 1)
    asm.str_d_reg_lsl3(1, 3, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_sw_dk")
    asm.label("_sw_ret")
    asm.ret()

    # ------------------------------------------------------------------
    # _print_kv_u64(x0=prefix_ptr, x1=prefix_len, x2=val)
    # ------------------------------------------------------------------
    asm.label("_print_kv_u64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.mov(19, 2)
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.mov(0, 19)
    asm.bl("_print_u64")
    asm.movz(0, 1)
    asm.adr(1, "s_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _print_kv_f64(x0=prefix_ptr, x1=prefix_len, d0=val)
    # ------------------------------------------------------------------
    asm.label("_print_kv_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 16)
    asm.str_d(0, SP, 0)
    asm.mov(2, 1)
    asm.mov(1, 0)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ldr_d(0, SP, 0)
    asm.bl("_print_f64")
    asm.movz(0, 1)
    asm.adr(1, "s_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    # ------------------------------------------------------------------
    # _print_vec_f64(x0=prefix_ptr, x1=prefix_len, x2=arr_ptr, x3=K)
    # ------------------------------------------------------------------
    asm.label("_print_vec_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.mov(19, 0)  # prefix_ptr
    asm.mov(20, 1)  # prefix_len
    asm.mov(21, 2)  # arr_ptr
    asm.mov(22, 3)  # K
    asm.movz(23, 0)  # idx

    asm.label("_pv_loop")
    asm.cmp(23, 22)
    asm.b_cond("hs", "_pv_done")
    asm.movz(0, 1)
    asm.mov(1, 19)
    asm.mov(2, 20)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.mov(0, 23)
    asm.bl("_print_u64")

    asm.movz(0, 1)
    asm.adr(1, "s_eq")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.ldr_d_reg_lsl3(0, 21, 23)
    asm.bl("_print_f64")

    asm.movz(0, 1)
    asm.adr(1, "s_nl")
    asm.movz(2, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(23, 23, 1)
    asm.b("_pv_loop")

    asm.label("_pv_done")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    emit_print_u64_subroutine(asm, "_print_u64")
    emit_print_f64_subroutine(asm, "_print_f64")


def build_reghdfe_binary(out_path: pathlib.Path) -> dict:
    """Assemble and emit the standalone signed ARM64 Mach-O `silicon_reghdfe` executable."""
    asm = Arm64Asm()
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_tol", 1e-11)

    asm.label("_start")
    _emit_stage0_open_and_alloc(asm)
    _emit_stage1_singletons_and_compact(asm)
    _emit_stage2_union_find(asm)
    _emit_stage3_nested_fe(asm)
    _emit_stage4_map_demeaning(asm)
    _emit_stage5_gram_gj_beta(asm)
    _emit_stage6_residuals_and_vcov(asm)
    _emit_stage7_output_and_exit(asm)
    _emit_subroutines(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_reghdfe")


if __name__ == "__main__":
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out = repo_root / "build" / "silicon_reghdfe"
    meta = build_reghdfe_binary(out)
    print(
        f"Emitted {meta['binary']} "
        f"({meta['total_bytes']} bytes, {meta['instruction_count']} instructions, "
        f"{meta['rodata_bytes']} rodata bytes)"
    )
