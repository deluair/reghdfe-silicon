"""Verify raw ARM64 & NEON 128-bit FP64 instruction encodings against Apple's otool -tv."""

from __future__ import annotations

import pathlib
import re
import subprocess

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64

INVALID_PATTERNS = (
    re.compile(r"\.long\b"),
    re.compile(r"\.word\b"),
    re.compile(r"<unknown>", re.IGNORECASE),
    re.compile(r"\budf\b", re.IGNORECASE),
    re.compile(r"\bunimplemented\b", re.IGNORECASE),
    re.compile(r"\?\?\?"),
)


def _build_full_isa_sample(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    asm.add_f64_const("c_pi", 3.141592653589793)
    asm.add_f64x2_const("c_vec", 1.5, 2.5)
    asm.add_u64_const("c_mask", 0x0123456789ABCDEF)

    asm.label("_start")
    # Integer moves & immediates
    asm.movz(0, 0x1234, 0)
    asm.movk(0, 0x5678, 16)
    asm.movn(1, 0x00FF, 0)
    asm.mov_imm64(2, 0xDEADBEEFCAFEBABE)
    asm.mov(3, 2)
    asm.mov(SP, SP)

    # Integer ALU & shifts
    asm.add_imm(4, 3, 16)
    asm.sub_imm(5, 4, 8)
    asm.subs_imm(6, 5, 1)
    asm.cmp_imm(6, 0)
    asm.add(7, 4, 5, shift_lsl=2)
    asm.sub(8, 7, 5, shift_lsl=1)
    asm.subs(9, 8, 7)
    asm.cmp(9, 8)
    asm.mul(10, 4, 5)
    asm.madd(11, 4, 5, 6)
    asm.msub(12, 4, 5, 6)
    asm.udiv(13, 11, 4)
    asm.sdiv(14, 12, 5)
    asm.and_reg(15, 13, 14)
    asm.orr_reg(19, 13, 14)
    asm.eor_reg(20, 19, 15, shift_lsl=3)
    asm.lsl_imm(21, 20, 4)
    asm.lsr_imm(22, 21, 4)
    asm.ror_imm(23, 22, 7)
    asm.neg(24, 23)

    # 64-bit, byte, and pair memory ops
    asm.ldr(0, 19, 8)
    asm.str(0, 19, 16)
    asm.ldr_reg_lsl3(1, 19, 20)
    asm.str_reg_lsl3(1, 19, 20)
    asm.ldrb(2, 19, 1)
    asm.strb(2, 19, 2)
    asm.strb_post(2, 19, 1)
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ldp_w(3, 4, 19, 8)
    asm.ldp_d(1, 2, 19, 16)
    asm.stp_d(1, 2, 19, 32)
    asm.ldp_q(2, 3, 19, 32)
    asm.stp_q(2, 3, 19, 64)

    # 32-bit uint32 & indexed uint8 loads/stores
    asm.ldr_w(3, 19, 4)
    asm.str_w(3, 19, 8)
    asm.ldr_w_reg_lsl2(4, 19, 20)
    asm.str_w_reg_lsl2(4, 19, 20)
    asm.ldrb_reg(5, 19, 20)
    asm.strb_reg(5, 19, 20)

    # FP64 scalar loads/stores & arithmetic
    asm.ldr_d(0, 19, 8)
    asm.str_d(0, 19, 16)
    asm.ldr_d_post(1, 19, 8)
    asm.str_d_post(1, 19, 8)
    asm.ldr_d_reg_lsl3(2, 19, 20)
    asm.str_d_reg_lsl3(2, 19, 20)
    asm.ldr_d_lit(3, "c_pi")
    asm.fmov_d_x(4, 0)
    asm.fmov_x_d(6, 4)
    asm.fmov_d(5, 3)
    asm.scvtf_d_x(6, 6)
    asm.ucvtf_d_x(7, 7)
    asm.fcvtzs_x_d(8, 6)
    asm.fcvtns_x_d(9, 7)
    asm.fadd_d(0, 1, 2)
    asm.fsub_d(1, 2, 3)
    asm.fmul_d(2, 3, 4)
    asm.fdiv_d(3, 4, 5)
    asm.fmadd_d(4, 0, 1, 2)
    asm.fmsub_d(5, 0, 1, 2)
    asm.fsqrt_d(6, 4)
    asm.fabs_d(7, 5)
    asm.fneg_d(8, 6)
    asm.fmaxnm_d(8, 7, 8)
    asm.fcmp_d(7, 8)
    asm.fcmp_d_zero(0)

    # NEON 128-bit FP64 SIMD loads/stores & arithmetic
    asm.ldr_q(0, 19, 16)
    asm.str_q(0, 19, 32)
    asm.ldr_q_post(1, 19, 16)
    asm.str_q_post(1, 19, 16)
    asm.ldr_q_lit(2, "c_vec")
    asm.movi_2d_zero(3)
    asm.eor_v16b(12, 0, 1)
    asm.dup_2d_elem0(4, 0)
    asm.fadd_2d(5, 0, 1)
    asm.fsub_2d(6, 5, 2)
    asm.fmul_2d(7, 6, 4)
    asm.fdiv_2d(8, 7, 2)
    asm.fmla_2d(3, 0, 1)
    asm.fmls_2d(3, 0, 1)
    asm.fsqrt_2d(9, 8)
    asm.faddp_d(10, 3)
    asm.ins_d_from_d0(11, 1, 10)
    asm.umov_x_d1(10, 11)

    # PC-relative, control flow, and direct XNU syscall trap
    asm.adr(11, "c_mask")
    asm.cbz(10, "_target")
    asm.cbnz(10, "_target")
    asm.b_cond("eq", "_target")
    asm.bl("_helper")
    asm.b("_target")

    asm.label("_helper")
    asm.nop()
    asm.ret()

    asm.label("_target")
    asm.movz(0, 0)
    asm.movz(16, 1)
    asm.svc(0x80)

    code, code_len = asm.assemble()
    return emit_macho_arm64(code, code_len, out_path, identifier="arm64_isa_test")


def _disassemble_instructions(binary: pathlib.Path) -> list[str]:
    proc = subprocess.run(
        ["otool", "-tv", str(binary)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines: list[str] = []
    for raw_line in proc.stdout.splitlines():
        if re.match(r"^[0-9a-fA-F]{16}\t", raw_line):
            lines.append(raw_line.split("\t", 1)[1])
    return lines


def test_arm64_encoder_disassembles_cleanly(tmp_path: pathlib.Path) -> None:
    binary = tmp_path / "arm64_isa_test"
    meta = _build_full_isa_sample(binary)
    assert meta["instruction_count"] >= 90

    insns = _disassemble_instructions(binary)
    assert len(insns) == meta["instruction_count"]

    bad = [line for line in insns if any(pat.search(line) for pat in INVALID_PATTERNS)]
    assert bad == [], f"Invalid/unknown ARM64 instructions emitted: {bad}"

    text = "\n".join(insns)

    # Exact mnemonic checks (integer, 32-bit, byte, FP64 scalar, NEON 2D, syscall)
    expected_patterns = {
        "movk": r"^movk\tx",
        "movn/mov": r"^mov[n]?\tx",
        "madd": r"^madd\tx",
        "msub": r"^msub\tx",
        "udiv": r"^udiv\tx",
        "sdiv": r"^sdiv\tx",
        "ror": r"^ror\tx",
        "ldr_w": r"^ldr\tw3, \[x19, #0x4\]",
        "str_w": r"^str\tw3, \[x19, #0x8\]",
        "ldr_w_reg_lsl2": r"^ldr\tw4, \[x19, x20, lsl #2\]",
        "str_w_reg_lsl2": r"^str\tw4, \[x19, x20, lsl #2\]",
        "ldrb_reg": r"^ldrb\tw5, \[x19, x20\]",
        "strb_reg": r"^strb\tw5, \[x19, x20\]",
        "ldr_d": r"^ldr\td0, \[x19, #0x8\]",
        "str_d": r"^str\td0, \[x19, #0x10\]",
        "fmadd_d": r"^fmadd\td4, d0, d1, d2",
        "fmsub_d": r"^fmsub\td5, d0, d1, d2",
        "fsqrt_d": r"^fsqrt\td6, d4",
        "fcvtns_x_d": r"^fcvtns\tx9, d7",
        "fcvtzs_x_d": r"^fcvtzs\tx8, d6",
        "ldr_q": r"^ldr\tq0, \[x19, #0x10\]",
        "str_q": r"^str\tq0, \[x19, #0x20\]",
        "dup_2d_elem0": r"^dup\.2d\tv4, v0\[0\]",
        "ldp_w": r"^ldp\tw3, w4, \[x19, #0x8\]",
        "ldp_d": r"^ldp\td1, d2, \[x19, #0x10\]",
        "stp_d": r"^stp\td1, d2, \[x19, #0x20\]",
        "ldp_q": r"^ldp\tq2, q3, \[x19, #0x20\]",
        "stp_q": r"^stp\tq2, q3, \[x19, #0x40\]",
        "fmaxnm_d": r"^fmaxnm\td8, d7, d8",
        "movi_2d_zero": r"^movi\.2d\tv3, #0000000000000000",
        "fmla_2d": r"^fmla\.2d\tv3, v0, v1",
        "fmls_2d": r"^fmls\.2d\tv3, v0, v1",
        "faddp_d": r"^faddp\.2d\td10, v3",
        "fadd_2d": r"^fadd\.2d\tv5, v0, v1",
        "fsub_2d": r"^fsub\.2d\tv6, v5, v2",
        "fmul_2d": r"^fmul\.2d\tv7, v6, v4",
        "fdiv_2d": r"^fdiv\.2d\tv8, v7, v2",
        "fsqrt_2d": r"^fsqrt\.2d\tv9, v8",
        "ins_d_from_d0": r"^mov\.d\tv11\[1\], v10\[0\]",
        "umov_x_d1": r"^mov\.d\tx10, v11\[1\]",
        "adr": r"^adr\tx11,",
        "svc_0x80": r"^svc\t#0x80$",
    }
    for name, pattern in expected_patterns.items():
        assert re.search(pattern, text, re.MULTILINE), (
            f"Expected mnemonic '{name}' (pattern {pattern!r}) not found in disassembly:\n{text}"
        )
