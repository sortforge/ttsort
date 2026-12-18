#!/usr/bin/env python3
"""Verify compiled ttsort ELF objects (AVX2, AVX-512, SSE4.2, NEON, portable) against Lean 4."""
import argparse
import logging
import multiprocessing
import os
import pathlib
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time

logging.disable(logging.CRITICAL)

import angr  # noqa: E402
import archinfo  # noqa: E402
import capstone  # noqa: E402
import capstone.x86 as cs_x86  # noqa: E402
import pyvex  # noqa: E402
import z3  # noqa: E402
from angr.engines.vex.claripy import irop as vex_irop  # noqa: E402

claripy = angr.claripy

_PATCHES_INSTALLED = False
_RET_ADDR = 0xDEADBEEF0000
_MAX_BLOCKS = 25000


class _CustomIROp:
    def __init__(self, name: str, fn):
        self.name = name
        self._fn = fn
        self._float = False

    def calculate(self, *args):
        unpacked = tuple(
            (a.to_claripy() if hasattr(a, "to_claripy") else a).raw_to_bv() for a in args
        )
        return self._fn(unpacked)


def _eval_perm1(eb: int, count: int, args):
    index, value = args
    sel_bits = count.bit_length() - 1
    sel_mask = (1 << sel_bits) - 1
    lanes = []
    for i in range(count):
        sel_raw = index[(i + 1) * eb - 1 : i * eb]
        if sel_raw.concrete:
            j = sel_raw.concrete_value & sel_mask
            lanes.append(value[(j + 1) * eb - 1 : j * eb])
        else:
            sel = sel_raw[sel_bits - 1 : 0]
            lane = value[eb - 1 : 0]
            for j in range(1, count):
                lane = claripy.If(sel == j, value[(j + 1) * eb - 1 : j * eb], lane)
            lanes.append(lane)
    return claripy.Concat(*reversed(lanes))


def _eval_permi2(eb: int, count: int, args):
    index, src1, src2 = args
    sel_bits = (2 * count).bit_length() - 1
    sel_mask = (1 << sel_bits) - 1
    lanes = []
    for i in range(count):
        sel_raw = index[(i + 1) * eb - 1 : i * eb]
        if sel_raw.concrete:
            idx = sel_raw.concrete_value & sel_mask
            src, j = (src1, idx) if idx < count else (src2, idx - count)
            lanes.append(src[(j + 1) * eb - 1 : j * eb])
        else:
            sel = sel_raw[sel_bits - 1 : 0]
            lane = src1[eb - 1 : 0]
            for j in range(1, count):
                lane = claripy.If(sel == j, src1[(j + 1) * eb - 1 : j * eb], lane)
            for j in range(count):
                lane = claripy.If(sel == count + j, src2[(j + 1) * eb - 1 : j * eb], lane)
            lanes.append(lane)
    return claripy.Concat(*reversed(lanes))


def _eval_vec_ushl(eb: int, count: int, args):
    v, sh = args
    lanes = []
    for i in range(count - 1, -1, -1):
        lo = i * eb
        vi = v[lo + eb - 1 : lo]
        si8 = sh[lo + 7 : lo]
        if si8.op == "BVV":
            s = si8.args[0] - 256 if si8.args[0] >= 128 else si8.args[0]
            if s >= eb or s <= -eb:
                lanes.append(claripy.BVV(0, eb))
            else:
                lanes.append(vi << s if s >= 0 else claripy.LShR(vi, -s))
        else:
            se = claripy.SignExt(eb - 8, si8)
            neg = -se
            lanes.append(
                claripy.If(
                    claripy.SGE(se, 0),
                    claripy.If(claripy.SGE(se, eb), claripy.BVV(0, eb), vi << se),
                    claripy.If(claripy.SGE(neg, eb), claripy.BVV(0, eb), claripy.LShR(vi, neg)),
                )
            )
    return claripy.Concat(*lanes)


def install_irop_patches() -> None:
    """Install missing AVX-512 / AArch64 IROps and O(1) cast/perm fast paths."""
    global _PATCHES_INSTALLED
    if _PATCHES_INSTALLED:
        return
    _PATCHES_INSTALLED = True

    for op_name, eb, cnt in (
        ("Iop_PermI16x32", 16, 32), ("Iop_PermI16x16", 16, 16), ("Iop_PermI16x8", 16, 8),
        ("Iop_PermI32x16", 32, 16), ("Iop_PermI32x8", 32, 8), ("Iop_PermI32x4", 32, 4),
        ("Iop_PermI64x8", 64, 8), ("Iop_PermI64x4", 64, 4), ("Iop_PermI64x2", 64, 2),
    ):
        vex_irop.operations[op_name] = _CustomIROp(
            op_name, lambda args, eb=eb, cnt=cnt: _eval_permi2(eb, cnt, args)
        )

    for op_name, lo_bits in (
        ("Iop_ZeroHI64ofV128", 64), ("Iop_ZeroHI96ofV128", 32),
        ("Iop_ZeroHI112ofV128", 16), ("Iop_ZeroHI120ofV128", 8),
    ):
        if op_name not in vex_irop.operations:
            vex_irop.operations[op_name] = _CustomIROp(
                op_name,
                lambda args, lb=lo_bits: claripy.Concat(claripy.BVV(0, 128 - lb), args[0][lb - 1 : 0]),
            )

    _swar64 = (
        claripy.BVV(0x5555555555555555, 64),
        claripy.BVV(0x3333333333333333, 64),
        claripy.BVV(0x0F0F0F0F0F0F0F0F, 64),
    )
    _swar128 = (
        claripy.BVV(0x55555555555555555555555555555555, 128),
        claripy.BVV(0x33333333333333333333333333333333, 128),
        claripy.BVV(0x0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F0F, 128),
    )

    def _swar_cnt8(x, masks):
        m55, m33, m0f = masks
        x = (x & m55) + (claripy.LShR(x, 1) & m55)
        x = (x & m33) + (claripy.LShR(x, 2) & m33)
        return (x & m0f) + (claripy.LShR(x, 4) & m0f)

    def _eval_cnt8(count: int, args):
        v = args[0]
        if v.concrete:
            val = v.concrete_value
            out = 0
            for i in range(count):
                out |= ((val >> (i * 8)) & 0xFF).bit_count() << (i * 8)
            return claripy.BVV(out, count * 8)
        if count == 8:
            return _swar_cnt8(v, _swar64)
        hi, lo = v[127:64], v[63:0]
        if hi.concrete and hi.concrete_value == 0:
            return claripy.Concat(claripy.BVV(0, 64), _swar_cnt8(lo, _swar64))
        return _swar_cnt8(v, _swar128)

    for op_name, cnt in (("Iop_Cnt8x16", 16), ("Iop_Cnt8x8", 8)):
        if op_name not in vex_irop.operations:
            vex_irop.operations[op_name] = _CustomIROp(
                op_name, lambda args, c=cnt: _eval_cnt8(c, args)
            )

    for op_name, src_eb, cnt in (
        ("Iop_NarrowUn64to32x2", 64, 2), ("Iop_NarrowUn32to16x4", 32, 4), ("Iop_NarrowUn16to8x8", 16, 8),
    ):
        if op_name not in vex_irop.operations:
            vex_irop.operations[op_name] = _CustomIROp(
                op_name,
                lambda args, eb=src_eb, c=cnt: claripy.Concat(
                    *[args[0][i * eb + (eb // 2) - 1 : i * eb] for i in range(c - 1, -1, -1)]
                ),
            )

    if "Iop_Reverse16sIn32_x4" not in vex_irop.operations:
        vex_irop.operations["Iop_Reverse16sIn32_x4"] = _CustomIROp(
            "Iop_Reverse16sIn32_x4",
            lambda args: claripy.Concat(
                *[
                    claripy.Concat(args[0][32 * i + 15 : 32 * i], args[0][32 * i + 31 : 32 * i + 16])
                    for i in (3, 2, 1, 0)
                ]
            ),
        )

    for op_name, eb, cnt in (("Iop_Sh64Ux2", 64, 2), ("Iop_Sh32Ux4", 32, 4)):
        if op_name not in vex_irop.operations:
            vex_irop.operations[op_name] = _CustomIROp(
                op_name, lambda args, eb=eb, cnt=cnt: _eval_vec_ushl(eb, cnt, args)
            )

    if "Iop_Perm32x16" in vex_irop.operations:
        vex_irop.operations["Iop_Perm32x16"]._calculate = lambda args: _eval_perm1(32, 16, args)
    if "Iop_Perm64x8" in vex_irop.operations:
        vex_irop.operations["Iop_Perm64x8"]._calculate = lambda args: _eval_perm1(64, 8, args)

    # IEEE-754 FNEG/FABS and INT<->FP bit reinterprets (fmov/movd/movq) are pure bitwise ops;
    # bypass SMT-LIB2 bvToFP/fpToIEEEBV so NaN bit patterns stay bit-exact in Z3.
    def _bv_id(args):
        a = args[0]
        return a.raw_to_bv() if isinstance(a, claripy.ast.FP) else a

    for op_name in (
        "Iop_ReinterpI32asF32", "Iop_ReinterpF32asI32",
        "Iop_ReinterpI64asF64", "Iop_ReinterpF64asI64",
    ):
        vex_irop.operations[op_name] = _CustomIROp(op_name, _bv_id)

    for op_name, bits, mask, is_neg in (
        ("Iop_NegF32", 32, 0x80000000, True),
        ("Iop_NegF64", 64, 0x8000000000000000, True),
        ("Iop_Neg32Fx2", 64, 0x8000000080000000, True),
        ("Iop_Neg32Fx4", 128, 0x80000000800000008000000080000000, True),
        ("Iop_Neg64Fx2", 128, 0x80000000000000008000000000000000, True),
        ("Iop_AbsF32", 32, 0x7FFFFFFF, False),
        ("Iop_AbsF64", 64, 0x7FFFFFFFFFFFFFFF, False),
        ("Iop_Abs32Fx2", 64, 0x7FFFFFFF7FFFFFFF, False),
        ("Iop_Abs32Fx4", 128, 0x7FFFFFFF7FFFFFFF7FFFFFFF7FFFFFFF, False),
        ("Iop_Abs64Fx2", 128, 0x7FFFFFFFFFFFFFFF7FFFFFFFFFFFFFFF, False),
    ):
        fn = (
            (lambda args, b=bits, m=mask: args[0] ^ claripy.BVV(m, b))
            if is_neg else
            (lambda args, b=bits, m=mask: args[0] & claripy.BVV(m, b))
        )
        vex_irop.operations[op_name] = _CustomIROp(op_name, fn)

    # Avoid claripy pushing 32<->64 extracts through unmemoized shared sorting DAGs.
    orig_64to32 = vex_irop.operations["Iop_64to32"]._calculate
    orig_64hi32 = vex_irop.operations["Iop_64HIto32"]._calculate
    orig_32hl64 = vex_irop.operations["Iop_32HLto64"]._calculate
    orig_32to16 = vex_irop.operations["Iop_32to16"]._calculate
    orig_32hi16 = vex_irop.operations["Iop_32HIto16"]._calculate
    orig_16hl32 = vex_irop.operations["Iop_16HLto32"]._calculate
    orig_shl64 = vex_irop.operations["Iop_Shl64"]._calculate
    orig_shr64 = vex_irop.operations["Iop_Shr64"]._calculate

    def fast_32u64(args):
        a = args[0]
        return claripy.BVV(a.args[0] & 0xFFFFFFFF, 64) if a.op == "BVV" else claripy.BV("ZeroExt", (32, a))

    def _is_blend_or(a) -> bool:
        if a.op != "__or__" or len(a.args) != 2:
            return False
        a0, a1 = a.args
        return (
            a0.op == "__and__" and a1.op == "__and__"
            and len(a0.args) == 2 and len(a1.args) == 2
            and all(c.op != "BVV" for c in a0.args)
            and all(c.op != "BVV" for c in a1.args)
        )

    def fast_64to32(args):
        a = args[0]
        if a.op == "BVV":
            return claripy.BVV(a.args[0] & 0xFFFFFFFF, 32)
        if a.op in ("ZeroExt", "SignExt") and a.args[1].size() == 32:
            return a.args[1]
        if a.op == "Concat" and a.args[-1].size() == 32:
            return a.args[-1]
        if a.op == "If":
            c, t, f = a.args
            if t.op in ("ZeroExt", "SignExt") and f.op in ("ZeroExt", "SignExt"):
                if t.args[1].size() == 32 and f.args[1].size() == 32:
                    return claripy.If(c, t.args[1], f.args[1])
        if a.op in ("__xor__", "__and__") or _is_blend_or(a):
            return claripy.BV("Extract", (31, 0, a))
        return orig_64to32(args)

    def fast_64hi32(args):
        a = args[0]
        if a.op == "BVV":
            return claripy.BVV((a.args[0] >> 32) & 0xFFFFFFFF, 32)
        if a.op == "Concat" and a.args[0].size() == 32:
            return a.args[0]
        if a.op in ("__xor__", "__and__") or _is_blend_or(a):
            return claripy.BV("Extract", (63, 32, a))
        return orig_64hi32(args)

    def fast_32hl64(args):
        hi, lo = args
        if (
            hi.op == "Extract" and hi.args[0] == 63 and hi.args[1] == 32
            and lo.op == "Extract" and lo.args[0] == 31 and lo.args[1] == 0
            and id(hi.args[2]) == id(lo.args[2]) and hi.args[2].size() == 64
        ):
            return hi.args[2]
        return orig_32hl64(args)

    def fast_32to16(args):
        a = args[0]
        if a.op == "BVV":
            return claripy.BVV(a.args[0] & 0xFFFF, 16)
        if a.op == "Concat" and a.args[-1].size() == 16:
            return a.args[-1]
        return claripy.BV("Extract", (15, 0, a))

    def fast_32hi16(args):
        a = args[0]
        if a.op == "BVV":
            return claripy.BVV((a.args[0] >> 16) & 0xFFFF, 16)
        if a.op == "Concat" and a.args[0].size() == 16:
            return a.args[0]
        return claripy.BV("Extract", (31, 16, a))

    def fast_16hl32(args):
        hi, lo = args
        if (
            hi.op == "Extract" and hi.args[0] == 31 and hi.args[1] == 16
            and lo.op == "Extract" and lo.args[0] == 15 and lo.args[1] == 0
            and id(hi.args[2]) == id(lo.args[2]) and hi.args[2].size() == 32
        ):
            return hi.args[2]
        return orig_16hl32(args)

    def fast_shl64(args):
        a, sh = args
        if sh.op == "BVV" and sh.args[0] == 32 and a.op == "Concat" and len(a.args) == 2 and a.args[1].size() == 32:
            return claripy.Concat(a.args[1], claripy.BVV(0, 32))
        return orig_shl64(args)

    def fast_shr64(args):
        a, sh = args
        if sh.op == "BVV" and sh.args[0] == 32 and a.op == "Concat" and len(a.args) == 2 and a.args[0].size() == 32:
            return claripy.Concat(claripy.BVV(0, 32), a.args[0])
        return orig_shr64(args)

    vex_irop.operations["Iop_32Uto64"]._calculate = fast_32u64
    vex_irop.operations["Iop_64to32"]._calculate = fast_64to32
    vex_irop.operations["Iop_64HIto32"]._calculate = fast_64hi32
    vex_irop.operations["Iop_32HLto64"]._calculate = fast_32hl64
    vex_irop.operations["Iop_32to16"]._calculate = fast_32to16
    vex_irop.operations["Iop_32HIto16"]._calculate = fast_32hi16
    vex_irop.operations["Iop_16HLto32"]._calculate = fast_16hl32
    vex_irop.operations["Iop_Shl64"]._calculate = fast_shl64
    vex_irop.operations["Iop_Shr64"]._calculate = fast_shr64


def _evex_vpshufd_shuffle(src_bv, imm8: int, n_lanes: int):
    dwords = [src_bv[(i + 1) * 32 - 1 : i * 32] for i in range(4 * n_lanes)]
    out = [dwords[4 * lane + ((imm8 >> (2 * j)) & 3)] for lane in range(n_lanes) for j in range(4)]
    return claripy.Concat(*reversed(out))


def _make_evex_vpshufd_mem_hook(
    insn_addr: int, insn_size: int, dst_reg: str, base_reg: str | None, index_reg: str | None,
    scale: int, disp: int, imm8: int, vec_bits: int, broadcast: bool, opmask_idx: int,
    zeroing: bool, endness,
):
    n_lanes = vec_bits // 128
    vec_bytes = vec_bits // 8
    zmm_reg = "zmm" + dst_reg[3:]

    def hook(state):
        ea = claripy.BVV(0, 64)
        if base_reg is not None:
            ea = ea + (claripy.BVV(insn_addr + insn_size, 64) if base_reg == "rip" else state.registers.load(base_reg))
        if index_reg is not None:
            ea = ea + state.registers.load(index_reg) * claripy.BVV(scale, 64)
        if disp:
            ea = ea + claripy.BVV(disp & 0xFFFFFFFFFFFFFFFF, 64)

        if broadcast:
            res = claripy.Concat(*([state.memory.load(ea, 4, endness=endness)] * (4 * n_lanes)))
        else:
            res = _evex_vpshufd_shuffle(state.memory.load(ea, vec_bytes, endness=endness), imm8, n_lanes)

        if opmask_idx != 0:
            kval = state.registers.load(f"k{opmask_idx}")
            if kval[4 * n_lanes - 1 : 0].symbolic:
                raise AssertionError(
                    f"EVEX vpshufd [mem] at {hex(insn_addr)} uses symbolic opmask k{opmask_idx}"
                )
            old = claripy.BVV(0, vec_bits) if zeroing else state.registers.load(dst_reg)
            masked = []
            for i in range(4 * n_lanes):
                bit = kval[i : i]
                new_d = res[(i + 1) * 32 - 1 : i * 32]
                old_d = old[(i + 1) * 32 - 1 : i * 32]
                masked.append(new_d if bit.concrete_value == 1 else old_d)
            res = claripy.Concat(*reversed(masked))

        if vec_bits < 512:
            res = claripy.Concat(claripy.BVV(0, 512 - vec_bits), res)
        state.registers.store(zmm_reg, res)

    return hook


def patch_evex_vpshufd_mem(proj: angr.Project) -> set[int]:
    """Work around PyVEX 10.0.8 EVEX `vpshufd dst, [mem], imm8` reading dst instead of mem."""
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
    md.detail = True
    hooked: set[int] = set()
    main_obj = proj.loader.main_object
    regions = [s for s in main_obj.sections if s.is_executable and s.memsize > 0] or [
        s for s in main_obj.segments if s.is_executable and s.memsize > 0
    ]

    for sec in regions:
        data = proj.loader.memory.load(sec.vaddr, sec.memsize)
        for insn in md.disasm(data, sec.vaddr):
            raw = bytes(insn.bytes)
            if insn.mnemonic != "vpshufd" or not raw or raw[0] != 0x62:
                continue
            if len(insn.operands) != 3 or insn.operands[1].type != cs_x86.X86_OP_MEM:
                continue
            dst_op, mem_op, imm_op = insn.operands
            if dst_op.type != cs_x86.X86_OP_REG or imm_op.type != cs_x86.X86_OP_IMM:
                raise AssertionError(f"Unexpected EVEX vpshufd operand types at {hex(insn.address)}")
            evex_p2 = raw[3]
            hook_fn = _make_evex_vpshufd_mem_hook(
                insn.address, insn.size, insn.reg_name(dst_op.reg),
                insn.reg_name(mem_op.mem.base) if mem_op.mem.base else None,
                insn.reg_name(mem_op.mem.index) if mem_op.mem.index else None,
                mem_op.mem.scale, mem_op.mem.disp, imm_op.imm & 0xFF,
                {0: 128, 1: 256, 2: 512}[(evex_p2 >> 5) & 3],
                bool((evex_p2 >> 4) & 1), evex_p2 & 7, bool((evex_p2 >> 7) & 1),
                proj.arch.memory_endness,
            )
            proj.hook(insn.address, hook_fn, length=insn.size)
            hooked.add(insn.address)
    return hooked


def _self_test_evex_vpshufd_mem() -> None:
    """Confirm PyVEX still mis-lifts EVEX vpshufd [mem] and our hook matches Intel SDM."""
    code = bytes([0x62, 0xF1, 0x7D, 0x48, 0x70, 0x46, 0xFF, 0xB1, 0xC3])  # vpshufd zmm0, [rsi-0x40], 0xb1; ret
    base_addr = 0x400000
    proj = angr.load_shellcode(code, arch="AMD64", load_address=base_addr, start_offset=0)

    irsb = pyvex.lift(code[:8], base_addr, archinfo.ArchAMD64())
    assert not any(
        isinstance(st, pyvex.stmt.WrTmp) and isinstance(st.data, pyvex.expr.Load) for st in irsb.statements
    ), "PyVEX EVEX vpshufd mem bug appears fixed upstream; verify workaround necessity"
    assert patch_evex_vpshufd_mem(proj) == {base_addr}

    buf_addr = 0x200000
    state = proj.factory.call_state(base_addr, ret_addr=_RET_ADDR)
    state.regs.rsi = buf_addr + 0x40
    state.regs.zmm0 = claripy.Concat(*[claripy.BVS(f"sent{15 - i}", 32) for i in range(16)])
    mem_dwords = [claripy.BVS(f"m{i}", 32) for i in range(16)]
    for i, dw in enumerate(mem_dwords):
        state.memory.store(buf_addr + 4 * i, dw, endness=proj.arch.memory_endness)

    sm = proj.factory.simgr(state)
    sm.run(until=lambda m: not m.active or m.active[0].addr == _RET_ADDR)
    assert len(sm.active) == 1 and sm.active[0].addr == _RET_ADDR
    out_zmm0 = sm.active[0].regs.zmm0
    for i in range(16):
        got = out_zmm0[(i + 1) * 32 - 1 : i * 32]
        assert got is mem_dwords[i ^ 1] or (got == mem_dwords[i ^ 1]).is_true()


def check_rules_z3() -> None:
    """Prove every comparator, cast, bijection, and clamp rewrite rule in Z3."""
    count = 0

    def prove_batch(rules):
        nonlocal count
        solver = z3.Solver()
        for name, lhs, rhs in rules:
            solver.push()
            solver.add(lhs != rhs)
            if solver.check() != z3.unsat:
                raise AssertionError(f"Z3 rule check FAILED for {name}: {solver.model()}")
            solver.pop()
            count += 1

    for bits in (16, 32, 64):
        a, b = z3.BitVecs("a b", bits)
        mn, mx = z3.If(a < b, a, b), z3.If(a > b, a, b)
        all_ones, zero = z3.BitVecVal(-1, bits), z3.BitVecVal(0, bits)
        top = z3.BitVecVal((1 << (bits - 1)) - 1, bits)
        sign = z3.BitVecVal(1 << (bits - 1), bits)
        rules = [
            (f"slt_min_{bits}", z3.If(a < b, a, b), mn),
            (f"sgt_max_{bits}", z3.If(a > b, a, b), mx),
            (f"sle_min_{bits}", z3.If(a <= b, a, b), mn),
            (f"sge_max_{bits}", z3.If(a >= b, a, b), mx),
            (f"sgt_swap_min_{bits}", z3.If(a > b, b, a), mn),
            (f"slt_swap_max_{bits}", z3.If(a < b, b, a), mx),
            (f"min_top_r_{bits}", z3.If(a < top, a, top), a),
            (f"max_top_r_{bits}", z3.If(a > top, a, top), top),
            (f"min_comm_{bits}", mn, z3.If(b < a, b, a)),
            (f"max_comm_{bits}", mx, z3.If(b > a, b, a)),
            (f"not_invol_{bits}", ~(~a), a),
            (f"not_xor_ones_{bits}", a ^ all_ones, ~a),
            (f"not_min_{bits}", ~mn, z3.If((~a) > (~b), ~a, ~b)),
            (f"not_max_{bits}", ~mx, z3.If((~a) < (~b), ~a, ~b)),
            (f"uint_flip_invol_{bits}", (a ^ sign) ^ sign, a),
            (f"uint_flip_order_{bits}", z3.ULE(a, b), (a ^ sign) <= (b ^ sign)),
        ]
        if bits in (32, 64):
            sgt_m = z3.If(a > b, all_ones, zero)
            sgt_sar = sgt_m >> (bits - 1)
            fa = a ^ z3.LShR(a >> (bits - 1), 1)
            fb = b ^ z3.LShR(b >> (bits - 1), 1)
            sa, sb = z3.Extract(bits - 1, bits - 1, a), z3.Extract(bits - 1, bits - 1, b)
            ieee_le = z3.If(sa != sb, sa == 1, z3.If(sa == 0, z3.ULE(a, b), z3.UGE(a, b)))
            rules.extend([
                (f"xor_mask_min_{bits}", a ^ ((a ^ b) & sgt_m), mn),
                (f"xor_mask_max_{bits}", b ^ ((a ^ b) & sgt_m), mx),
                (f"xor_mask_min_comm_{bits}", a ^ ((b ^ a) & sgt_m), mn),
                (f"xor_mask_max_comm_{bits}", b ^ ((b ^ a) & sgt_m), mx),
                (f"xor_nmask_max_{bits}", a ^ ((a ^ b) & ~sgt_m), mx),
                (f"xor_nmask_min_{bits}", b ^ ((a ^ b) & ~sgt_m), mn),
                (f"xor_nmask_max_comm_{bits}", a ^ ((b ^ a) & ~sgt_m), mx),
                (f"xor_nmask_min_comm_{bits}", b ^ ((b ^ a) & ~sgt_m), mn),
                (f"sgt_mask_sar_{bits}", sgt_sar, sgt_m),
                (f"blend_or_min_{bits}", (b & sgt_sar) | (a & ~sgt_sar), mn),
                (f"blend_or_max_{bits}", (a & sgt_sar) | (b & ~sgt_sar), mx),
                (f"blend_or_min_comm_{bits}", (a & ~sgt_sar) | (b & sgt_sar), mn),
                (f"blend_or_max_comm_{bits}", (b & ~sgt_sar) | (a & sgt_sar), mx),
                (f"ult_min_{bits}", z3.If(z3.ULT(a, b), a, b), z3.If(z3.ULE(a, b), a, b)),
                (f"ugt_max_{bits}", z3.If(z3.UGT(a, b), a, b), z3.If(z3.UGE(a, b), a, b)),
                (f"ugt_swap_min_{bits}", z3.If(z3.UGT(a, b), b, a), z3.If(z3.ULT(a, b), a, b)),
                (f"ult_swap_max_{bits}", z3.If(z3.ULT(a, b), b, a), z3.If(z3.UGT(a, b), a, b)),
                (f"umin_comm_{bits}", z3.If(z3.ULT(a, b), a, b), z3.If(z3.ULT(b, a), b, a)),
                (f"umax_comm_{bits}", z3.If(z3.UGT(a, b), a, b), z3.If(z3.UGT(b, a), b, a)),
                (f"float_flip_invol_{bits}", fa ^ z3.LShR(fa >> (bits - 1), 1), a),
                (f"float_flip_totalOrder_{bits}", fa <= fb, ieee_le),
            ])
            if bits == 64:
                u64, w64 = z3.BitVecs("u64 w64", 64)
                lo_uw, hi_uw = z3.If(u64 < w64, u64, w64), z3.If(u64 > w64, u64, w64)
                mx_a_lo, mn_a_hi = z3.If(a > lo_uw, a, lo_uw), z3.If(a < hi_uw, a, hi_uw)
                m_ac, m_ba = z3.If(a > hi_uw, all_ones, zero), z3.If(lo_uw > a, all_ones, zero)
                rules.extend([
                    ("float_flip_avx2_cmp64", a ^ z3.LShR(z3.If(zero > a, all_ones, zero), 1), fa),
                    ("clamp_min_max_lo_64", mx_a_lo ^ ((mx_a_lo ^ hi_uw) & m_ac), z3.If(mx_a_lo < hi_uw, mx_a_lo, hi_uw)),
                    ("clamp_min_max_hi_64", hi_uw ^ ((hi_uw ^ mx_a_lo) & m_ac), z3.If(mx_a_lo > hi_uw, mx_a_lo, hi_uw)),
                    ("clamp_min_max_lo_nmask_64", hi_uw ^ ((hi_uw ^ mx_a_lo) & ~m_ac), z3.If(mx_a_lo < hi_uw, mx_a_lo, hi_uw)),
                    ("clamp_min_max_hi_nmask_64", mx_a_lo ^ ((mx_a_lo ^ hi_uw) & ~m_ac), z3.If(mx_a_lo > hi_uw, mx_a_lo, hi_uw)),
                    ("clamp_max_min_hi_64", mn_a_hi ^ ((mn_a_hi ^ lo_uw) & m_ba), z3.If(mn_a_hi > lo_uw, mn_a_hi, lo_uw)),
                    ("clamp_max_min_lo_64", lo_uw ^ ((lo_uw ^ mn_a_hi) & m_ba), z3.If(mn_a_hi < lo_uw, mn_a_hi, lo_uw)),
                    ("clamp_max_min_hi_nmask_64", lo_uw ^ ((lo_uw ^ mn_a_hi) & ~m_ba), z3.If(mn_a_hi > lo_uw, mn_a_hi, lo_uw)),
                    ("clamp_max_min_lo_nmask_64", mn_a_hi ^ ((mn_a_hi ^ lo_uw) & ~m_ba), z3.If(mn_a_hi < lo_uw, mn_a_hi, lo_uw)),
                ])
        prove_batch(rules)

    x16, y16 = z3.BitVecs("x16 y16", 16)
    w32 = z3.Concat(x16, y16)
    rol16 = (w32 << 16) | z3.LShR(w32, 16)
    x32, y32, hi32 = z3.BitVecs("x32 y32 hi32", 32)
    x64 = z3.BitVec("x64", 64)
    c = z3.Bool("c")
    prove_batch([
        ("rol32_16_hi", z3.Extract(31, 16, rol16), y16),
        ("rol32_16_lo", z3.Extract(15, 0, rol16), x16),
        ("sext16_slt", z3.SignExt(16, x16) < z3.SignExt(16, y16), x16 < y16),
        ("sext16_sgt", z3.SignExt(16, x16) > z3.SignExt(16, y16), x16 > y16),
        ("f32_zext_lshr", z3.Extract(31, 0, z3.LShR(z3.ZeroExt(32, x32 >> 31), 1)), z3.LShR(x32 >> 31, 1)),
        ("f32_sext_sar_lshr", z3.Extract(31, 0, z3.LShR(z3.ZeroExt(32, z3.Extract(31, 0, z3.SignExt(32, x32) >> 31)), 1)), z3.LShR(x32 >> 31, 1)),
        ("extract_zext_32", z3.Extract(31, 0, z3.ZeroExt(32, x32)), x32),
        ("extract_sext_32", z3.Extract(31, 0, z3.SignExt(32, x32)), x32),
        ("extract_concat_32", z3.Extract(31, 0, z3.Concat(hi32, x32)), x32),
        ("extract_hi_concat_32", z3.Extract(63, 32, z3.Concat(hi32, x32)), hi32),
        ("extract_lshr32_concat_32", z3.Extract(31, 0, z3.LShR(z3.Concat(hi32, x32), 32)), hi32),
        ("extract_shl32_concat_32", z3.Extract(63, 32, z3.Concat(hi32, x32) << 32), x32),
        ("concat_extract_32_16", z3.Concat(z3.Extract(31, 16, x32), z3.Extract(15, 0, x32)), x32),
        ("concat_extract_64", z3.Concat(z3.Extract(63, 32, x64), z3.Extract(31, 0, x64)), x64),
        ("extract_ite_32", z3.Extract(31, 0, z3.If(c, z3.Concat(hi32, x32), z3.Concat(hi32, y32))), z3.If(c, x32, y32)),
    ])

    _self_test_evex_vpshufd_mem()
    print(f"PASS [checkrules]: {count} rewrite rules proved in Z3 + EVEX vpshufd self-test OK")


class CanonDag:
    """Canonical hash-consed (op, lo, hi) DAG with TOP (+inf) simplification."""

    def __init__(self, num_inputs: int):
        self.num_inputs = num_inputs
        self.top = num_inputs
        self.canon: dict[tuple[str, int, int], int] = {}
        self.gates: list[tuple[str, int, int]] = []

    def op(self, kind: str, a: int, b: int) -> int:
        if a == b:
            return a
        if a == self.top:
            return b if kind == "min" else self.top
        if b == self.top:
            return a if kind == "min" else self.top
        key = (kind, a, b) if a < b else (kind, b, a)
        wid = self.canon.get(key)
        if wid is None:
            wid = self.num_inputs + 1 + len(self.gates)
            self.gates.append(key)
            self.canon[key] = wid
        return wid


def load_lean_plans(emit_bin: pathlib.Path) -> dict[str, tuple[CanonDag, list[int]]]:
    out = subprocess.check_output([str(emit_bin)], text=True)
    plans: dict[str, tuple[CanonDag, list[int]]] = {}
    cur_name: str | None = None
    cur_dag: CanonDag | None = None
    wire_map: list[int] = []
    for raw in out.splitlines():
        parts = raw.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "PLAN":
            cur_name, n_in = parts[1], int(parts[2])
            cur_dag = CanonDag(n_in)
            wire_map = list(range(n_in + 1))
        elif tag in ("m", "M"):
            assert cur_dag is not None
            wire_map.append(cur_dag.op("min" if tag == "m" else "max", wire_map[int(parts[1])], wire_map[int(parts[2])]))
        elif tag == "OUT":
            assert cur_name is not None and cur_dag is not None
            plans[cur_name] = (cur_dag, [wire_map[int(tok)] for tok in parts[1:]])
            cur_name, cur_dag = None, None
    return plans


def _match_sign_mask(inner, bits: int):
    """Match arithmetic sign mask (-1 if x < 0 else 0) and return `x`, else None."""
    if inner.op == "__rshift__" and len(inner.args) == 2 and inner.args[1].op == "BVV" and inner.args[1].args[0] == bits - 1:
        return inner.args[0]
    if inner.op == "__sub__" and len(inner.args) == 2 and inner.args[0].op == "BVV" and inner.args[0].args[0] == 0:
        s = inner.args[1]
        if s.op == "LShR" and len(s.args) == 2 and s.args[1].op == "BVV" and s.args[1].args[0] == bits - 1:
            return s.args[0]
    if inner.op == "If" and len(inner.args) == 3:
        cond, t, f = inner.args
        if (
            cond.op == "SGT" and cond.args[0].op == "BVV" and cond.args[0].args[0] == 0
            and t.op == "BVV" and t.args[0] == (1 << bits) - 1
            and f.op == "BVV" and f.args[0] == 0
        ):
            return cond.args[1]
    if (
        bits == 32 and inner.op == "Extract" and inner.args[0] == 31 and inner.args[1] == 0
        and inner.args[2].op == "__rshift__" and len(inner.args[2].args) == 2
        and inner.args[2].args[1].op == "BVV" and inner.args[2].args[1].args[0] == 31
        and inner.args[2].args[0].op == "SignExt" and inner.args[2].args[0].args[0] == 32
    ):
        return inner.args[2].args[0].args[1]
    return None


def _match_float_flip_mask(node, bits: int):
    """Match IEEE 754 totalOrder sign mask `LShR(sign_mask(x), 1)` and return `x`."""
    if bits == 32 and node.op == "Extract" and node.args[0] == 31 and node.args[1] == 0:
        sh = node.args[2]
        if sh.op == "LShR" and len(sh.args) == 2 and sh.args[1].op == "BVV" and sh.args[1].args[0] == 1:
            z = sh.args[0]
            if z.op == "ZeroExt" and z.args[0] == 32:
                return _match_sign_mask(z.args[1], 32)
            if z.op == "Concat" and len(z.args) == 2 and z.args[0].op == "BVV" and z.args[0].args[0] == 0:
                return _match_sign_mask(z.args[1], 32)
    if node.op == "LShR" and len(node.args) == 2 and node.args[1].op == "BVV" and node.args[1].args[0] == 1:
        return _match_sign_mask(node.args[0], bits)
    if (
        node.op == "Concat" and len(node.args) == 2
        and node.args[0].op == "BVV" and node.args[0].args[0] == 0 and node.args[0].size() == 1
        and node.args[1].op == "Extract" and node.args[1].args[0] == bits - 1 and node.args[1].args[1] == 1
    ):
        return _match_sign_mask(node.args[1].args[2], bits)
    return None


def _store_sym(state, proj: angr.Project, addr: int, n: int, eb: int, prefix: str = "x") -> None:
    bits = eb * 8
    endness = proj.arch.memory_endness
    for i in range(n):
        state.memory.store(addr + eb * i, claripy.BVS(f"{prefix}{i}", bits), endness=endness)


def _exec_symbolic(
    proj: angr.Project,
    sym_name: str,
    call_args: tuple,
    init_fn,
    allowed_hooks: set[int] | None = None,
):
    """Run one symbolic execution path and assert 0 forks, 0 constraints, 0 secret addresses."""
    sym = proj.loader.find_symbol(sym_name)
    if sym is None:
        raise AssertionError(f"Symbol {sym_name} not found in {proj.filename}")

    allowed = allowed_hooks or set()
    extern_obj = proj.loader.extern_object
    state = proj.factory.call_state(
        sym.rebased_addr,
        *call_args,
        ret_addr=_RET_ADDR,
        add_options={
            angr.options.LAZY_SOLVES,
            angr.options.ZERO_FILL_UNCONSTRAINED_MEMORY,
            angr.options.ZERO_FILL_UNCONSTRAINED_REGISTERS,
        },
        remove_options={
            angr.options.SIMPLIFY_EXPRS,
            angr.options.SIMPLIFY_CONSTRAINTS,
            angr.options.SIMPLIFY_MEMORY_READS,
            angr.options.SIMPLIFY_MEMORY_WRITES,
            angr.options.SIMPLIFY_REGISTER_READS,
            angr.options.SIMPLIFY_REGISTER_WRITES,
        },
    )
    for ob_name, ob_bits in (("ttsort_optblocker_32", 32), ("ttsort_optblocker_64", 64)):
        osym = proj.loader.find_symbol(ob_name)
        if osym is not None:
            state.memory.store(osym.rebased_addr, claripy.BVV(0, ob_bits), endness=proj.arch.memory_endness)
    init_fn(state, proj)

    init_rsp = state.regs.sp.concrete_value if state.regs.sp.concrete else 0
    lo_sp = [init_rsp]
    sym_addrs: list[tuple[str, object]] = []
    state.inspect.b(
        "mem_read", when=angr.BP_BEFORE,
        action=lambda s: sym_addrs.append(("R", s.inspect.attrs.mem_read_address))
        if isinstance(s.inspect.attrs.mem_read_address, claripy.ast.Base) and s.inspect.attrs.mem_read_address.symbolic else None,
    )

    def _on_mem_write(s):
        addr = s.inspect.attrs.mem_write_address
        if isinstance(addr, claripy.ast.Base):
            if addr.symbolic:
                sym_addrs.append(("W", addr))
            elif init_rsp:
                av = addr.concrete_value
                if init_rsp - 0x20000 <= av < init_rsp and av < lo_sp[0]:
                    lo_sp[0] = av

    state.inspect.b("mem_write", when=angr.BP_BEFORE, action=_on_mem_write)

    sm = proj.factory.simgr(state)
    blocks = 0
    while sm.active:
        if len(sm.active) != 1:
            raise AssertionError(f"{sym_name}: forked into {len(sm.active)} states at block {blocks}")
        cur_addr = sm.active[0].addr
        if cur_addr == _RET_ADDR:
            break
        if extern_obj is not None and extern_obj.contains_addr(cur_addr):
            proc = proj.hooked_by(cur_addr) if proj.is_hooked(cur_addr) else None
            if getattr(proc, "display_name", "") not in ("memcpy", "memmove", "memset", "__memset_chk"):
                esym = proj.loader.find_symbol(cur_addr)
                raise AssertionError(
                    f"{sym_name}: unresolved external '{esym.name if esym else hex(cur_addr)}' ({proc})"
                )
        elif proj.is_hooked(cur_addr) and cur_addr not in allowed:
            raise AssertionError(f"{sym_name}: unexpected hook {proj.hooked_by(cur_addr)} at {hex(cur_addr)}")
        sm.step(num_inst=48)  # Stay below libvex's IRSB temp limit on long AVX-512 blocks.
        blocks += 1
        if blocks > _MAX_BLOCKS:
            raise AssertionError(f"{sym_name}: exceeded {_MAX_BLOCKS} symbolic blocks at {hex(cur_addr)}")

    if len(sm.active) != 1 or sm.active[0].addr != _RET_ADDR:
        raise AssertionError(f"{sym_name}: unexpected termination active={sm.active} errored={sm.errored}")
    final = sm.active[0]
    if final.solver.constraints:
        raise AssertionError(f"{sym_name}: non-empty path constraints ({len(final.solver.constraints)})")
    if sym_addrs:
        raise AssertionError(f"{sym_name}: secret-dependent memory address(es): {sym_addrs[:3]}")
    _, sym_stack = _check_zeroization(sym_name, final, proj, stack_lo=lo_sp[0], stack_hi=init_rsp)
    final._tt_sym_stack = sym_stack
    return final, blocks


def _check_zeroization(
    sym_name: str, final, proj: angr.Project,
    scratch_addr: int = 0, scratch_bytes: int = 0, min_wipe_bytes: int = 0,
    stack_lo: int = 0, stack_hi: int = 0, max_spill_bytes: int = 320,
) -> tuple[int, int]:
    """Assert caller scratch has 0 symbolic bytes, every touched byte is wiped to 0x00,
    the wiped region covers at least min_wipe_bytes, and stack frames don't leak temp buffers."""
    endness = proj.arch.memory_endness
    zeroed = 0
    if scratch_addr and scratch_bytes:
        sym_sc = 0
        dirty_concrete = 0
        zero_mask: list[bool] = []
        for off in range(0, scratch_bytes, 8):
            w = final.memory.load(scratch_addr + off, 8, endness=endness)
            if w.symbolic:
                sym_sc += 8
                zero_mask.append(False)
            else:
                v = w.concrete_value
                if v == 0:
                    zeroed += 8
                    zero_mask.append(True)
                elif v == 0xA5A5A5A5A5A5A5A5:
                    zero_mask.append(False)
                else:
                    dirty_concrete += 8
                    zero_mask.append(False)
        if sym_sc > 0:
            raise AssertionError(f"{sym_name}: {sym_sc} symbolic secret byte(s) left in caller scratch")
        if dirty_concrete > 0:
            raise AssertionError(
                f"{sym_name}: {dirty_concrete} non-zero concrete byte(s) left in caller scratch (incomplete wipe)"
            )
        if min_wipe_bytes > 0 and zeroed < min_wipe_bytes:
            raise AssertionError(
                f"{sym_name}: caller scratch wiped {zeroed}B < expected {min_wipe_bytes}B"
            )
        if zeroed > 0:
            # Verify wiped words form a clean prefix from scratch_addr (no unwiped gaps).
            first_zero = zero_mask.index(True)
            last_zero = len(zero_mask) - 1 - zero_mask[::-1].index(True)
            span_words = last_zero - first_zero + 1
            if span_words * 8 != zeroed:
                raise AssertionError(
                    f"{sym_name}: non-contiguous scratch wipe ({zeroed}B zeroed across {span_words * 8}B span)"
                )
    sym_stack = 0
    if stack_lo and stack_hi > stack_lo:
        lo_aligned = stack_lo & ~7
        for addr in range(lo_aligned, stack_hi, 8):
            w = final.memory.load(addr, 8, endness=endness)
            if w.symbolic:
                sym_stack += 8
        if sym_stack > max_spill_bytes:
            raise AssertionError(
                f"{sym_name}: {sym_stack} symbolic secret bytes left on stack (spill cap {max_spill_bytes}; "
                "unzeroed stack temp buffer or DSE'd ttsort_secure_zero?)"
            )
    return zeroed, sym_stack


def _host_arch_status(arch: str) -> tuple[bool, str]:
    if platform.system() != "Linux":
        return False, f"non-Linux host ({platform.system()})"
    mach = platform.machine().lower()
    if arch == "portable":
        return (True, "") if mach in ("x86_64", "amd64", "aarch64", "arm64") else (False, f"unsupported host {mach}")
    if arch == "neon":
        return (True, "") if mach in ("aarch64", "arm64") else (False, f"host is {mach}, not arm64")
    if mach not in ("x86_64", "amd64"):
        return False, f"host is {mach}, not x86_64"
    try:
        cpuinfo = pathlib.Path("/proc/cpuinfo").read_text()
    except OSError:
        return False, "cannot read /proc/cpuinfo"
    if arch == "sse42":
        return (True, "") if "sse4_2" in cpuinfo else (False, "host lacks SSE4.2")
    if arch == "avx2":
        return (True, "") if "avx2" in cpuinfo else (False, "host lacks AVX2")
    if arch == "avx512":
        missing = [f for f in ("avx512f", "avx512vl", "avx512dq", "avx512bw") if f not in cpuinfo]
        return (True, "") if not missing else (False, f"host lacks {'/'.join(missing)}")
    return False, f"unknown arch {arch}"


def _eval_dag_concrete(dag: CanonDag, outs: list[int], vals: list[int], bits: int, domain: str) -> list[int]:
    """Evaluate extracted min/max CanonDag on concrete bit-pattern inputs (matching C ABI)."""
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    top_signed = sign - 1

    def to_signed(u: int) -> int:
        u &= mask
        return u - (1 << bits) if (u & sign) else u

    def fflip(u: int) -> int:
        u &= mask
        m = (mask if (u & sign) else 0) >> 1
        return u ^ m

    if domain == "sint":
        in_v = [to_signed(u) for u in vals]
        top_v = top_signed
    elif domain == "uint_xor":
        in_v = [to_signed(u ^ sign) for u in vals]
        top_v = top_signed
    elif domain == "uint_native":
        in_v = [u & mask for u in vals]
        top_v = mask
    elif domain == "float":
        in_v = [to_signed(fflip(u)) for u in vals]
        top_v = top_signed
    else:
        raise AssertionError(f"Unknown domain {domain}")

    wires = list(in_v) + [top_v]
    for kind, a, b in dag.gates:
        wa, wb = wires[a], wires[b]
        wires.append(wa if (wa < wb if kind == "min" else wa > wb) else wb)

    raw = [wires[w] & mask for w in outs]
    if domain == "uint_xor":
        return [(u ^ sign) & mask for u in raw]
    if domain == "float":
        return [fflip(u) for u in raw]
    return raw


def _make_diff_vectors(n: int, bits: int, domain: str) -> list[list[int]]:
    """Generate 16 adversarial concrete bit-pattern vectors (edge cases, NaNs, duplicates, random)."""
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    smax = sign - 1
    if domain == "float":
        if bits == 32:
            edges = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00001, 0x7FC00042,
                     0xFFC00001, 0xFF800007, 0x00000001, 0x80000001, 0x3F800000, 0xBF800000]
        else:
            edges = [0x0000000000000000, 0x8000000000000000, 0x7FF0000000000000, 0xFFF0000000000000,
                     0x7FF8000000000001, 0xFFF8000000000042, 0x0000000000000001, 0x8000000000000001,
                     0x3FF0000000000000, 0xBFF0000000000000]
    else:
        edges = [0, 1, mask, sign, smax, sign + 1, smax - 1, 0x5555555555555555 & mask]

    vecs: list[list[int]] = [
        [0] * n,
        [smax] * n,
        [sign] * n,
        [edges[i % len(edges)] for i in range(n)],
        [edges[(n - 1 - i) % len(edges)] for i in range(n)],
        [(i * 7 + 3) & mask for i in range(n)],
        [((n - i) * 7 + 3) & mask for i in range(n)],
        [(smax if (i & 1) else sign) for i in range(n)],
    ]
    st = 0x9E3779B97F4A7C15 ^ (n * 0xBF58476D1CE4E5B9) ^ bits
    for _ in range(8):
        row = []
        for _j in range(n):
            st = (st ^ ((st << 13) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            st = (st ^ (st >> 7)) & 0xFFFFFFFFFFFFFFFF
            st = (st ^ ((st << 17) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            row.append(st & mask)
        vecs.append(row)
    return vecs


def _c_elem_type(sym_name: str, eb: int) -> str:
    if "_float32" in sym_name:
        return "float"
    if "_float64" in sym_name:
        return "double"
    if "_uint16" in sym_name:
        return "uint16_t"
    if "_int16" in sym_name:
        return "int16_t"
    if "_uint32" in sym_name:
        return "uint32_t"
    if "_int32" in sym_name:
        return "int32_t"
    if "_uint64" in sym_name:
        return "uint64_t"
    if "_int64" in sym_name:
        return "int64_t"
    return {2: "int16_t", 4: "int32_t", 8: "int64_t"}[eb]


def _build_diff_runner(
    arch: str, obj_path: str, syms: list[tuple[str, int, bool]], tmp_dir: pathlib.Path,
    extra_objs: list[str] = (),
) -> tuple[pathlib.Path | None, str]:
    """Link the exact verified .o file into a typed C99 concrete-execution differential runner."""
    cc = os.environ.get("CC", shutil.which("cc") or shutil.which("gcc"))
    if not cc:
        return None, "no C compiler found"
    supported, reason = _host_arch_status(arch)
    if not supported:
        return None, reason
    seen: dict[str, tuple[int, bool]] = {}
    for sym, eb, is_topk in syms:
        seen[sym] = (eb, is_topk)
    if not seen:
        return None, "no DAG targets"

    dispatches = []
    for sym, (eb, is_topk) in sorted(seen.items()):
        cty = _c_elem_type(sym, eb)
        if is_topk:
            dispatches.append(f'    else if (strcmp(sym, "{sym}") == 0) {sym}((const {cty} *)buf, n, k, ({cty} *)out);')
        else:
            dispatches.append(f'    else if (strcmp(sym, "{sym}") == 0) {sym}(({cty} *)buf, n);')

    enable_macros = {
        "sse42": ["#define TTSORT_ENABLE_SSE42"],
        "avx2": ["#define TTSORT_ENABLE_AVX2"],
        "avx512": ["#define TTSORT_ENABLE_AVX2", "#define TTSORT_ENABLE_AVX512"],
        "neon": ["#define TTSORT_ENABLE_NEON"],
        "portable": [],
    }[arch]

    src = f"""{chr(10).join(enable_macros)}
#include "ttsort_internal.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
__attribute__((weak)) volatile uint32_t ttsort_optblocker_32 = 0;
__attribute__((weak)) volatile uint64_t ttsort_optblocker_64 = 0;
int main(int argc, char **argv) {{
    if (argc != 6) return 2;
    const char *sym = argv[1];
    long long n = strtoll(argv[2], NULL, 10);
    long long k = strtoll(argv[3], NULL, 10);
    size_t eb = (size_t)strtoull(argv[4], NULL, 10);
    long long m = strtoll(argv[5], NULL, 10);
    uint8_t *buf = (uint8_t *)malloc((size_t)n * eb);
    uint8_t *out = (uint8_t *)malloc((size_t)(k > 0 ? k : n) * eb);
    if (!buf || !out) return 3;
    for (long long t = 0; t < m; t++) {{
        if (fread(buf, eb, (size_t)n, stdin) != (size_t)n) return 4;
        if (0) {{}}
{chr(10).join(dispatches)}
        else return 5;
        const uint8_t *src_p = (k > 0) ? out : buf;
        size_t out_n = (size_t)(k > 0 ? k : n);
        if (fwrite(src_p, eb, out_n, stdout) != out_n) return 6;
    }}
    free(buf); free(out);
    return 0;
}}
"""
    root = pathlib.Path(__file__).resolve().parent.parent
    c_path = tmp_dir / f"diff_{arch}.c"
    bin_path = tmp_dir / f"diff_{arch}"
    c_path.write_text(src)
    subprocess.check_call([
        cc, "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror",
        f"-I{root / 'include'}", f"-I{root / 'src'}",
        str(c_path), str(obj_path), *extra_objs, "-o", str(bin_path),
    ])
    return bin_path, "ok"


def assert_diff_concrete(
    arch: str, sym_name: str, n: int, eb: int, domain: str,
    bin_dag: CanonDag, bin_outs: list[int], k: int = 0,
) -> bool:
    """Cross-check lifted CanonDag against real compiled binary execution on 16 edge-case vectors."""
    runner = _G_DIFF_RUNNERS.get(arch)
    if runner is None:
        return False
    bits = eb * 8
    fmt = {2: "<H", 4: "<I", 8: "<Q"}[eb]
    vecs = _make_diff_vectors(n, bits, domain)
    payload = b"".join(struct.pack(fmt, u) for row in vecs for u in row)
    proc = subprocess.run(
        [str(runner), sym_name, str(n), str(k), str(eb), str(len(vecs))],
        input=payload, stdout=subprocess.PIPE, check=True,
    )
    out_n = k if k > 0 else n
    raw = proc.stdout
    assert len(raw) == len(vecs) * out_n * eb
    for vi, row in enumerate(vecs):
        dag_out = _eval_dag_concrete(bin_dag, bin_outs, row, bits, domain)
        base = vi * out_n * eb
        hw_out = [struct.unpack_from(fmt, raw, base + j * eb)[0] for j in range(out_n)]
        if dag_out != hw_out:
            raise AssertionError(
                f"{sym_name} N={n}: LIFTER MISMATCH vs real compiled binary on vec[{vi}] "
                f"(dag={dag_out[:4]} != hw={hw_out[:4]})"
            )
    return True


def unroll_and_extract(
    proj: angr.Project, sym_name: str, n: int, elem_bytes: int,
    is_topk: bool = False, k: int = 0, allowed_hooks: set[int] | None = None, domain: str = "sint",
) -> tuple[CanonDag, list[int], int]:
    """Symbolically execute ELF symbol and extract canonical min/max DAG."""
    buf_addr, out_addr = 0x200000, 0x300000
    call_args = (buf_addr, n, k, out_addr) if is_topk else (buf_addr, n)
    final, blocks = _exec_symbolic(
        proj, sym_name, call_args, lambda st, p: _store_sym(st, p, buf_addr, n, elem_bytes), allowed_hooks
    )

    bits = elem_bytes * 8
    all_ones = (1 << bits) - 1
    top_val = (1 << (bits - 1)) - 1
    sign_val = 1 << (bits - 1)
    out_n, base = (k, out_addr) if is_topk else (n, buf_addr)
    raw_outs = [final.memory.load(base + elem_bytes * i, elem_bytes, endness=proj.arch.memory_endness) for i in range(out_n)]

    dag = CanonDag(n)
    memo: dict[tuple[int, bool], int] = {}

    def xor_key(a):
        return ("BVV", a.args[0]) if a.op == "BVV" else id(a)

    def xor_flat(node) -> list:
        out, stk = [], [node]
        while stk:
            x = stk.pop()
            if x.op == "__xor__":
                stk.extend(x.args)
            else:
                out.append(x)
        return out

    def xor_bag(node) -> set:
        bag: set = set()
        for a in xor_flat(node):
            k_a = xor_key(a)
            bag.remove(k_a) if k_a in bag else bag.add(k_a)
        return bag

    def parse_sgt_mask(node):
        neg = node.op == "__invert__"
        inner = node.args[0] if neg else node
        if (
            inner.op == "__rshift__" and len(inner.args) == 2
            and inner.args[1].op == "BVV" and inner.args[1].args[0] == bits - 1
        ):
            inner = inner.args[0]
        if inner.op == "If":
            cond, t, f = inner.args
            want_op = "UGT" if domain == "uint_native" else "SGT"
            if (
                cond.op == want_op and t.op == "BVV" and f.op == "BVV"
                and t.args[0] == (1 << bits) - 1 and f.args[0] == 0
            ):
                return cond.args[0], cond.args[1], neg
        return None

    concat_cache: dict[tuple[int, int], object] = {}

    def unsplit_concat(c_hi, c_lo):
        key = (id(c_hi), id(c_lo))
        if key in concat_cache:
            return concat_cache[key]
        lo_sz = c_lo.size()
        res = None
        if (
            c_hi.op == "Extract" and c_lo.op == "Extract"
            and c_hi.args[1] == c_lo.args[0] + 1
            and id(c_hi.args[2]) == id(c_lo.args[2])
        ):
            if c_hi.args[0] == c_hi.args[2].size() - 1 and c_lo.args[1] == 0 and c_hi.args[2].size() == bits:
                res = c_hi.args[2]
            else:
                res = claripy.Extract(c_hi.args[0], c_lo.args[1], c_hi.args[2])
        elif (
            c_lo.op == "Extract" and c_lo.args[1] == 1
            and c_hi.op in ("Concat", "ZeroExt")
        ):
            hi_ex = None
            if (
                c_hi.op == "Concat" and len(c_hi.args) == 2
                and c_hi.args[0].op == "BVV" and c_hi.args[0].args[0] == 0 and c_hi.args[0].size() == 1
                and c_hi.args[1].op == "Extract"
            ):
                hi_ex = c_hi.args[1]
            elif c_hi.op == "ZeroExt" and c_hi.args[0] == 1 and c_hi.args[1].op == "Extract":
                hi_ex = c_hi.args[1]
            if (
                hi_ex is not None
                and hi_ex.args[0] == c_lo.args[2].size() - 1
                and hi_ex.args[1] == c_lo.args[0] + 1
                and id(hi_ex.args[2]) == id(c_lo.args[2])
            ):
                res = claripy.LShR(c_lo.args[2], 1)
        elif c_hi.op == "BVV" and c_lo.op == "BVV":
            res = claripy.BVV((c_hi.args[0] << lo_sz) | c_lo.args[0], c_hi.size() + lo_sz)
        elif c_hi.op == "__invert__" and c_lo.op == "__invert__":
            inner = unsplit_concat(c_hi.args[0], c_lo.args[0])
            if inner is not None:
                res = ~inner
        elif c_hi.op == "If" and c_lo.op == "If" and id(c_hi.args[0]) == id(c_lo.args[0]):
            ut = unsplit_concat(c_hi.args[1], c_lo.args[1])
            uf = unsplit_concat(c_hi.args[2], c_lo.args[2])
            if ut is not None and uf is not None:
                res = claripy.If(c_hi.args[0], ut, uf)
        elif c_hi.op == c_lo.op and c_hi.op in ("__xor__", "__or__", "__and__") and len(c_hi.args) == len(c_lo.args):
            # Try positional pairing first, then greedy matching for reordered commutative args.
            paired = [unsplit_concat(ha, la) for ha, la in zip(c_hi.args, c_lo.args)]
            if all(p is not None for p in paired):
                res = claripy.BV(c_hi.op, tuple(paired))
            else:
                used = [False] * len(c_lo.args)
                matched = []
                for ha in c_hi.args:
                    got = None
                    for j, la in enumerate(c_lo.args):
                        if not used[j]:
                            u = unsplit_concat(ha, la)
                            if u is not None:
                                used[j] = True
                                got = u
                                break
                    if got is None:
                        matched = None
                        break
                    matched.append(got)
                if matched is not None:
                    res = claripy.BV(c_hi.op, tuple(matched))
        if res is None and c_hi.op == "__xor__":
            # Handle sign-bit / upper-half XOR constants: Concat(hi ^ C, lo) == Concat(hi, lo) ^ (C << lo_sz).
            const_xor = 0
            rem_hi = []
            for ha in c_hi.args:
                if ha.op == "BVV":
                    const_xor ^= ha.args[0]
                else:
                    rem_hi.append(ha)
            if const_xor != 0 and rem_hi:
                hi_clean = rem_hi[0] if len(rem_hi) == 1 else claripy.BV("__xor__", tuple(rem_hi))
                base_u = unsplit_concat(hi_clean, c_lo)
                if base_u is not None and base_u.size() == c_hi.size() + lo_sz:
                    res = claripy.BV("__xor__", (base_u, claripy.BVV(const_xor << lo_sz, base_u.size())))
        concat_cache[key] = res
        return res

    def peel(node):
        while True:
            if node.op == "fpToIEEEBV" and len(node.args) == 1 and node.args[0].op == "bvToFP":
                node = node.args[0].args[0]
                continue
            if (
                node.op == "Extract" and node.args[2].op == "fpToIEEEBV"
                and len(node.args[2].args) == 1 and node.args[2].args[0].op == "bvToFP"
            ):
                inner, hi, lo = node.args[2].args[0].args[0], node.args[0], node.args[1]
                if hi - lo + 1 == inner.size():
                    node = inner
                    continue
                if inner.op == "Concat":
                    pos, matched = inner.size(), None
                    for ch in inner.args:
                        sz = ch.size()
                        if pos - 1 == hi and pos - sz == lo:
                            matched = ch
                            break
                        pos -= sz
                    if matched is not None:
                        node = matched
                        continue
            if node.op == "If":
                cond, t, f = node.args
                if cond.op == "BoolV":
                    node = t if cond.args[0] else f
                    continue
                if cond.op == "__eq__" and cond.args[0].op == "BVV" and cond.args[1].op == "BVV":
                    node = t if cond.args[0].args[0] == cond.args[1].args[0] else f
                    continue
            if node.op == "__or__" and len(node.args) == 2 and node.size() == 16:
                a, b = node.args
                if a.op == "Extract" and b.op == "Extract" and a.args[:2] == b.args[:2]:
                    hi, lo = a.args[0], a.args[1]
                    s1, s2 = (b.args[2], a.args[2]) if a.args[2].op == "LShR" and b.args[2].op == "__lshift__" else (a.args[2], b.args[2])
                    if (
                        s1.op == "__lshift__" and s2.op == "LShR"
                        and s1.args[1].op == "BVV" and s1.args[1].args[0] == 16
                        and s2.args[1].op == "BVV" and s2.args[1].args[0] == 16
                        and id(s1.args[0]) == id(s2.args[0])
                        and s1.args[0].op == "Concat" and len(s1.args[0].args) == 2
                    ):
                        c_hi, c_lo = s1.args[0].args
                        if c_hi.size() == 16 and c_lo.size() == 16 and (hi, lo) in ((31, 16), (15, 0)):
                            node = c_lo if (hi, lo) == (31, 16) else c_hi
                            continue
            if node.op == "Extract" and node.size() == 32:
                hi, lo, inner = node.args
                if (
                    (hi, lo) == (31, 0) and inner.op == "LShR" and len(inner.args) == 2
                    and inner.args[1].op == "BVV" and inner.args[1].args[0] == 32
                    and inner.args[0].op == "Concat" and len(inner.args[0].args) == 2
                    and inner.args[0].args[0].size() == 32 and inner.args[0].args[1].size() == 32
                ):
                    node = inner.args[0].args[0]
                    continue
                if (
                    (hi, lo) == (63, 32) and inner.op == "__lshift__" and len(inner.args) == 2
                    and inner.args[1].op == "BVV" and inner.args[1].args[0] == 32
                    and inner.args[0].op == "Concat" and len(inner.args[0].args) == 2
                    and inner.args[0].args[0].size() == 32 and inner.args[0].args[1].size() == 32
                ):
                    node = inner.args[0].args[1]
                    continue
            if node.op == "Concat" and len(node.args) > 2 and node.size() == bits:
                parts = list(node.args)
                changed = False
                while len(parts) > 1:
                    nxt = []
                    i = 0
                    step_ok = False
                    while i < len(parts):
                        if i + 1 < len(parts):
                            u = unsplit_concat(parts[i], parts[i + 1])
                            if u is not None:
                                nxt.append(u)
                                i += 2
                                step_ok = True
                                continue
                        nxt.append(parts[i])
                        i += 1
                    if not step_ok:
                        break
                    parts = nxt
                    changed = True
                if changed and len(parts) == 1:
                    node = parts[0]
                    continue
            if node.op == "Concat" and len(node.args) == 2 and node.size() == bits:
                c_hi, c_lo = node.args
                uns = unsplit_concat(c_hi, c_lo)
                if uns is not None:
                    node = uns
                    continue
                if c_lo.op == "Extract" and c_lo.args[1] == 0 and c_hi.op == "__xor__" and len(c_hi.args) == 2:
                    lo_sz, src_v = c_lo.size(), c_lo.args[2]
                    if src_v.size() == bits and c_lo.args[0] == lo_sz - 1:
                        rewritten = None
                        for xa, xb in (c_hi.args, (c_hi.args[1], c_hi.args[0])):
                            if (
                                xa.op == "Extract" and xa.args[0] == bits - 1 and xa.args[1] == lo_sz
                                and id(xa.args[2]) == id(src_v) and xb.op == "BVV"
                            ):
                                rewritten = claripy.BV("__xor__", (src_v, claripy.BVV(xb.args[0] << lo_sz, bits)))
                                break
                        if rewritten is not None:
                            node = rewritten
                            continue
            return node

    sign_bvv = claripy.BVV(sign_val, bits)
    strip_sign_cache: dict[int, object] = {}

    def strip_sign_xor(n):
        nid = id(n)
        if nid in strip_sign_cache:
            return strip_sign_cache[nid]
        pn = peel(n)
        if pn.op == "__xor__":
            flat = xor_flat(pn)
            rem = []
            dropped = False
            for a in flat:
                if not dropped and a.op == "BVV" and a.args[0] == sign_val:
                    dropped = True
                    continue
                rem.append(a)
            if dropped and rem:
                res = rem[0] if len(rem) == 1 else claripy.BV("__xor__", tuple(rem))
                strip_sign_cache[nid] = res
                return res
        if pn.op == "If":
            c, t, f = pn.args
            res = claripy.If(c, strip_sign_xor(t), strip_sign_xor(f))
            strip_sign_cache[nid] = res
            return res
        res = claripy.BV("__xor__", (pn, sign_bvv))
        strip_sign_cache[nid] = res
        return res

    same_cache: dict[tuple[int, int], bool] = {}

    def _same(u, v) -> bool:
        if id(u) == id(v):
            return True
        key = (id(u), id(v))
        if key in same_cache:
            return same_cache[key]
        res = False
        if u.op == v.op == "__xor__" and len(u.args) == 2 and len(v.args) == 2:
            res = xor_bag(u) == xor_bag(v)
        elif (
            u.op == v.op
            and len(u.args) == len(v.args)
            and u.op in ("If", "SLT", "SLE", "SGT", "SGE", "ULT", "ULE", "UGT", "UGE")
        ):
            res = all(
                _same(peel(a), peel(b)) if hasattr(a, "op") and hasattr(b, "op") else a == b
                for a, b in zip(u.args, v.args)
            )
        same_cache[key] = res
        return res

    outs = []
    for idx, o in enumerate(raw_outs):
        o = peel(o)
        if domain == "uint_xor":
            outs.append(strip_sign_xor(o))
        elif domain == "float":
            if o.op != "__xor__":
                raise AssertionError(f"{sym_name} N={n}: float output[{idx}] missing post-flip XOR")
            o_bag = xor_bag(o)
            found = next(
                (
                    inner
                    for arg in o.args
                    if (inner := _match_float_flip_mask(arg, bits)) is not None
                    and (
                        xor_bag(inner) == (o_bag ^ {xor_key(arg)})
                        or (
                            len(o.args) == 2
                            and _same(
                                peel(inner),
                                peel(o.args[1] if id(arg) == id(o.args[0]) else o.args[0]),
                            )
                        )
                    )
                ),
                None,
            )
            if found is None:
                raise AssertionError(f"{sym_name} N={n}: float output[{idx}] post-flip bijection mismatch")
            outs.append(found)
        else:
            outs.append(o)

    match_cache: dict[int, tuple] = {}

    def match_node(node):
        cached = match_cache.get(id(node))
        if cached is not None:
            return cached
        res = _match_node_uncached(node)
        match_cache[id(node)] = res
        return res

    def _match_node_uncached(node):
        node = peel(node)
        if node.op == "__invert__" and len(node.args) == 1 and domain != "uint_native":
            return ("not", node.args[0])
        if domain in ("sint", "uint_native") and node.op == "BVS":
            if not node.args[0].startswith("x"):
                raise AssertionError(f"Unexpected symbolic variable {node.args[0]}")
            return ("in", int(node.args[0].split("_")[0][1:]))
        if domain == "uint_xor" and node.op == "__xor__" and len(node.args) == 2:
            for bvs_c, cnst in (node.args, (node.args[1], node.args[0])):
                if cnst.op == "BVV" and cnst.args[0] == sign_val and bvs_c.op == "BVS" and bvs_c.args[0].startswith("x"):
                    return ("in", int(bvs_c.args[0].split("_")[0][1:]))
                if cnst.op == "BVV" and cnst.args[0] == top_val and bvs_c.op == "BVS" and bvs_c.args[0].startswith("x"):
                    return ("in_not", int(bvs_c.args[0].split("_")[0][1:]))
        if domain == "float" and node.op == "__xor__" and len(node.args) == 2:
            for bvs_c, m_c in (node.args, (node.args[1], node.args[0])):
                if bvs_c.op == "BVS" and bvs_c.args[0].startswith("x"):
                    inner = _match_float_flip_mask(m_c, bits)
                    if inner is not None and id(inner) == id(bvs_c):
                        return ("in", int(bvs_c.args[0].split("_")[0][1:]))

        if node.op == "BVV" and node.args[0] == top_val and domain != "uint_native":
            return ("top",)
        if node.op == "BVV" and node.args[0] == sign_val and domain != "uint_native":
            return ("top_not",)

        if node.op == "If":
            cond, t, f = node.args
            t, f = peel(t), peel(f)
            lt_ops = ("ULT", "ULE") if domain == "uint_native" else ("SLT", "SLE")
            gt_ops = ("UGT", "UGE") if domain == "uint_native" else ("SGT", "SGE")
            if cond.op in lt_ops or cond.op in gt_ops:
                ca, cb = peel(cond.args[0]), peel(cond.args[1])
                if ca.op == "SignExt" and cb.op == "SignExt" and ca.args[0] == cb.args[0]:
                    ca, cb = peel(ca.args[1]), peel(cb.args[1])
                is_lt = cond.op in lt_ops
                if _same(ca, t) and _same(cb, f):
                    return ("min" if is_lt else "max", ca, cb)
                if _same(ca, f) and _same(cb, t):
                    return ("max" if is_lt else "min", ca, cb)

        if node.op == "__xor__":
            full_bag = xor_bag(node)
            args_flat = xor_flat(node)
            cands = []
            for arg in args_flat:
                if arg.op == "__and__" and len(arg.args) == 2:
                    for xr, mk in (arg.args, (arg.args[1], arg.args[0])):
                        mm = parse_sgt_mask(mk)
                        if mm is None:
                            continue
                        ma, mb, neg = mm
                        ba, bb = xor_bag(ma), xor_bag(mb)
                        rest_bag = full_bag ^ {xor_key(arg)}
                        bxr = xor_bag(xr)
                        if bxr == (ba ^ bb):
                            if rest_bag == ba:
                                return ("max" if neg else "min", ma, mb)
                            if rest_bag == bb:
                                return ("min" if neg else "max", ma, mb)
                        if bits == 64:
                            cands.append((xr, ma, mb, ba, bb, neg, rest_bag, bxr))

            # Speculative clamp on AArch64 NEON int64 (proved by clamp_*_64 in Z3).
            for xr, ma, mb, ba, bb, neg, rest_bag, bxr in cands:
                other_bag = rest_bag ^ bxr
                t_bag, f_bag = (rest_bag, other_bag) if neg else (other_bag, rest_bag)
                tmap = {xor_key(a): a for a in args_flat}
                for x in xor_flat(xr):
                    tmap[xor_key(x)] = x
                for side_bag, bound, piv, req_op, dual_op, out_t, out_f in (
                    (bb, mb, ma, "max", "min", "min", "max"),
                    (ba, ma, mb, "min", "max", "max", "min"),
                ):
                    if t_bag != side_bag and f_bag != side_bag:
                        continue
                    peer_bag = f_bag if t_bag == side_bag else t_bag
                    if not peer_bag or not all(k in tmap for k in peer_bag):
                        continue
                    elems = [tmap[k] for k in peer_bag]
                    peer_node = elems[0] if len(elems) == 1 else claripy.BV("__xor__", tuple(elems))
                    rm, bm = match_node(peer_node), match_node(bound)
                    if rm[0] == req_op and bm[0] == req_op:
                        other = rm[2] if id(rm[1]) == id(piv) else (rm[1] if id(rm[2]) == id(piv) else None)
                        if other is not None:
                            dm = match_node(other)
                            if dm[0] == dual_op and {id(dm[1]), id(dm[2])} == {id(bm[1]), id(bm[2])}:
                                return (out_t if t_bag == side_bag else out_f, peer_node, bound)

            # Bitwise NOT encoded as `x ^ all_ones` (e.g., SSE4.2 V128_NOT32 in descending sub-networks).
            if domain != "uint_native" and ("BVV", all_ones) in full_bag:
                rem_terms = []
                dropped = False
                for a in args_flat:
                    if not dropped and a.op == "BVV" and a.args[0] == all_ones:
                        dropped = True
                        continue
                    rem_terms.append(a)
                if dropped and rem_terms:
                    inner_n = rem_terms[0] if len(rem_terms) == 1 else claripy.BV("__xor__", tuple(rem_terms))
                    return ("not", inner_n)

        if node.op == "__or__" and len(node.args) == 2:
            a0, a1 = node.args
            if a0.op == "__and__" and a1.op == "__and__" and len(a0.args) == 2 and len(a1.args) == 2:
                for p0, m0 in (a0.args, (a0.args[1], a0.args[0])):
                    mm0 = parse_sgt_mask(m0)
                    if mm0 is None:
                        continue
                    ma0, mb0, neg0 = mm0
                    ba, bb = xor_bag(ma0), xor_bag(mb0)
                    for p1, m1 in (a1.args, (a1.args[1], a1.args[0])):
                        mm1 = parse_sgt_mask(m1)
                        if mm1 is None or mm1[2] == neg0:
                            continue
                        ma1, mb1, _ = mm1
                        if xor_bag(ma1) != ba or xor_bag(mb1) != bb:
                            continue
                        t_val, f_val = (p1, p0) if neg0 else (p0, p1)
                        bt, bf = xor_bag(t_val), xor_bag(f_val)
                        if bf == ba and bt == bb:
                            return ("min", ma0, mb0)
                        if bf == bb and bt == ba:
                            return ("max", ma0, mb0)

        raise AssertionError(
            f"{sym_name} N={n} ({domain}): unrecognized AST node op={node.op} n_args={len(node.args)}"
        )

    for root in outs:
        stack = [(root, False, False)]
        while stack:
            node, neg, visited = stack.pop()
            key = (id(node), neg)
            if key in memo:
                continue
            m = match_node(node)
            tag = m[0]
            if tag == "not":
                child = m[1]
                ckey = (id(child), not neg)
                if not visited:
                    stack.append((node, neg, True))
                    if ckey not in memo:
                        stack.append((child, not neg, False))
                else:
                    memo[key] = memo[ckey]
            elif tag == "in":
                if neg:
                    raise AssertionError(f"{sym_name} N={n} ({domain}): unpaired bitwise NOT on input x{m[1]}")
                memo[key] = m[1]
            elif tag == "in_not":
                if not neg:
                    raise AssertionError(f"{sym_name} N={n} ({domain}): unpaired inverted input x{m[1]}")
                memo[key] = m[1]
            elif tag == "top":
                if neg:
                    raise AssertionError(f"{sym_name} N={n} ({domain}): unpaired bitwise NOT on TOP sentinel")
                memo[key] = dag.top
            elif tag == "top_not":
                if not neg:
                    raise AssertionError(f"{sym_name} N={n} ({domain}): unpaired inverted TOP sentinel")
                memo[key] = dag.top
            else:
                op_kind, ca, cb = m
                if neg:
                    op_kind = "max" if op_kind == "min" else "min"
                ka, kb = (id(ca), neg), (id(cb), neg)
                if not visited:
                    stack.append((node, neg, True))
                    if ka not in memo:
                        stack.append((ca, neg, False))
                    if kb not in memo:
                        stack.append((cb, neg, False))
                else:
                    memo[key] = dag.op(op_kind, memo[ka], memo[kb])

    return dag, [memo[(id(o), False)] for o in outs], blocks


def _eval_bool_dag(dag: CanonDag, outs: list[int], bv: list[z3.BoolRef]) -> list[z3.BoolRef]:
    wires: list[z3.BoolRef] = list(bv) + [z3.BoolVal(True)]
    for kind, a, b in dag.gates:
        wires.append(z3.And(wires[a], wires[b]) if kind == "min" else z3.Or(wires[a], wires[b]))
    return [wires[w] for w in outs]


def assert_z3_miter_lean(
    label: str, bin_dag: CanonDag, bin_outs: list[int],
    plan_dag: CanonDag, plan_outs: list[int], descending: bool = False, k: int = 0,
) -> None:
    """Prove pure min/max sort (k=0) or top-k (k>0) DAG matches a Lean sorting circuit on all {0,1}^n."""
    n = bin_dag.num_inputs
    out_n = k if k > 0 else n
    if plan_dag.num_inputs != n or len(bin_outs) != out_n or len(plan_outs) != n:
        raise AssertionError(f"{label}: dimension mismatch")
    bv = [z3.Bool(f"b{i}") for i in range(n)]
    ref_wires = plan_outs[:k] if k > 0 else (list(reversed(plan_outs)) if descending else plan_outs)
    got_b = _eval_bool_dag(bin_dag, bin_outs, bv)
    ref_b = _eval_bool_dag(plan_dag, ref_wires, bv)
    s = z3.Solver()
    s.add(z3.Or([got_b[i] != ref_b[i] for i in range(out_n)]))
    if s.check() != z3.unsat:
        raise AssertionError(f"{label}: Z3 0-1 miter against Lean sort FAILED")


def assert_exact_dag_iso(
    label: str, bin_dag: CanonDag, bin_outs: list[int], plan_dag: CanonDag, plan_outs: list[int],
) -> None:
    if bin_dag.num_inputs != plan_dag.num_inputs or len(bin_outs) != len(plan_outs):
        raise AssertionError(f"{label}: dimension mismatch")
    n = bin_dag.num_inputs
    b2p: dict[int, int] = {i: i for i in range(n + 1)}
    for idx, (op_kind, a, b) in enumerate(bin_dag.gates):
        pa, pb = b2p.get(a), b2p.get(b)
        if pa is None or pb is None:
            continue
        pw = plan_dag.canon.get((op_kind, pa, pb) if pa < pb else (op_kind, pb, pa))
        if pw is not None:
            b2p[n + 1 + idx] = pw

    mismatches = [i for i, (bo, po) in enumerate(zip(bin_outs, plan_outs)) if b2p.get(bo) != po]
    if mismatches:
        raise AssertionError(
            f"{label}: DAG iso FAILED on {len(mismatches)}/{len(bin_outs)} outputs (first: out[{mismatches[0]}])"
        )


_G_PROJS: dict[str, tuple[angr.Project, set[int]]] = {}
_G_PLANS: dict[str, tuple[CanonDag, list[int]]] = {}
_G_DIFF_RUNNERS: dict[str, pathlib.Path | None] = {}


def _bv_sum(terms: list, bits: int):
    acc = claripy.BVV(0, bits)
    for t in terms:
        acc = acc + t
    return acc


def _strip_fp_reinterp(expr):
    """Collapse bitwise-identity fpToIEEEBV(bvToFP(x)) wrappers before Z3 solving."""
    memo: dict[int, object] = {}

    def walk(node):
        if not isinstance(node, claripy.ast.Base):
            return node
        nid = id(node)
        if nid in memo:
            return memo[nid]
        if node.op == "fpToIEEEBV" and len(node.args) == 1 and node.args[0].op == "bvToFP":
            res = walk(node.args[0].args[0])
            memo[nid] = res
            return res
        if not node.args:
            memo[nid] = node
            return node
        new_args = tuple(walk(a) for a in node.args)
        if all(na is oa for na, oa in zip(new_args, node.args)):
            res = node
        elif isinstance(node, claripy.ast.BV):
            res = claripy.BV(node.op, new_args)
        elif isinstance(node, claripy.ast.Bool):
            res = claripy.Bool(node.op, new_args)
        else:
            res = node.swap_args(new_args)
        memo[nid] = res
        return res

    return walk(expr)


def _prove_claripy_unsat(label: str, bad_cond, diag: dict | None = None) -> None:
    s = claripy.Solver()
    s.add(_strip_fp_reinterp(bad_cond))
    if s.satisfiable():
        extra = ""
        if diag:
            vals = {k: hex(s.eval(_strip_fp_reinterp(v), 1)[0]) for k, v in diag.items()}
            asts = {k: str(_strip_fp_reinterp(v))[:180] for k, v in diag.items() if k.startswith("o")}
            extra = f" model={vals} asts={asts}"
        raise AssertionError(f"{label}: functional Z3 equivalence FAILED (counterexample exists{extra})")


def _ret_reg(fin, proj: angr.Project, eb: int, is_float: bool = False):
    reg = (fin.regs.q0 if is_float else fin.regs.x0) if proj.arch.name == "AARCH64" else (
        fin.regs.xmm0 if is_float else fin.regs.rax
    )
    return reg[eb * 8 - 1 : 0]


def _run_func_target(kind: str, spec: tuple) -> str:
    """Symbolically execute and prove functional correctness in Z3 + CT (0 forks, 0 sym-addrs)."""
    arch, sym_name = spec[0], spec[1]
    proj, hooks = _G_PROJS[arch]
    a0, a1 = 0x200000, 0x210000
    endness = proj.arch.memory_endness
    t0 = time.time()

    if kind == "func_compact":
        n, eb = spec[2], spec[3]
        xs = [claripy.BVS(f"x{i}", eb * 8) for i in range(n)]
        ms = [claripy.BVS(f"m{i}", 8) for i in range(n)]

        def init_fn(st, p):
            for i in range(n):
                st.memory.store(a0 + eb * i, xs[i], endness=p.arch.memory_endness)
                st.memory.store(a1 + i, ms[i])

        final, blocks = _exec_symbolic(proj, sym_name, (a0, a1, n), init_fn, hooks)
        mb = [m != 0 for m in ms]
        ret = _ret_reg(final, proj, 8, False)
        outs = [final.memory.load(a0 + eb * i, eb, endness=endness) for i in range(n)]
        cnt = _bv_sum([claripy.If(b, claripy.BVV(1, 64), claripy.BVV(0, 64)) for b in mb], 64)
        bad = [ret != cnt]
        for j in range(n):
            pos = _bv_sum([claripy.If(mb[i], claripy.BVV(1, 4), claripy.BVV(0, 4)) for i in range(j)], 4)
            sel = outs[0]
            for p_idx in range(1, n):
                sel = claripy.If(pos == p_idx, outs[p_idx], sel)
            bad.append(claripy.And(mb[j], sel != xs[j]))
        _prove_claripy_unsat(f"{sym_name} N={n}", claripy.Or(*bad))
        return (
            f"PASS [angr->Z3 compact    ] {sym_name:28s} N={n:<4d}: {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | 8-bit marks stable+tight PROVED"
        )

    if kind == "func_sort128":
        signed = spec[2]
        lo = [claripy.BVS(f"lo{i}", 64) for i in range(2)]
        hi = [claripy.BVS(f"hi{i}", 64) for i in range(2)]

        def init_fn(st, p):
            for i in range(2):
                st.memory.store(a0 + 16 * i, lo[i], endness=p.arch.memory_endness)
                st.memory.store(a0 + 16 * i + 8, hi[i], endness=p.arch.memory_endness)

        final, blocks = _exec_symbolic(proj, sym_name, (a0, 2), init_fn, hooks)
        x0, x1 = claripy.Concat(hi[0], lo[0]), claripy.Concat(hi[1], lo[1])
        y0 = claripy.Concat(final.memory.load(a0 + 8, 8, endness=endness), final.memory.load(a0, 8, endness=endness))
        y1 = claripy.Concat(final.memory.load(a0 + 24, 8, endness=endness), final.memory.load(a0 + 16, 8, endness=endness))
        le = claripy.SLE(x0, x1) if signed else claripy.ULE(x0, x1)
        exp0, exp1 = claripy.If(le, x0, x1), claripy.If(le, x1, x0)
        _prove_claripy_unsat(f"{sym_name} N=2", claripy.Or(y0 != exp0, y1 != exp1))
        return (
            f"PASS [angr->Z3 128b       ] {sym_name:28s} N=2   : {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | exact 128b minmax PROVED"
        )

    if kind == "func_kv":
        kb, vb, signed = spec[2], spec[3], spec[4]
        ks = [claripy.BVS(f"k{i}", kb * 8) for i in range(2)]
        vs = [claripy.BVS(f"v{i}", vb * 8) for i in range(2)]

        def init_fn(st, p):
            for i in range(2):
                st.memory.store(a0 + kb * i, ks[i], endness=p.arch.memory_endness)
                st.memory.store(a1 + vb * i, vs[i], endness=p.arch.memory_endness)

        final, blocks = _exec_symbolic(proj, sym_name, (a0, a1, 2), init_fn, hooks)
        ok = [final.memory.load(a0 + kb * i, kb, endness=endness) for i in range(2)]
        ov = [final.memory.load(a1 + vb * i, vb, endness=endness) for i in range(2)]
        gt = claripy.SGT if signed else claripy.UGT
        same_ord = claripy.And(ok[0] == ks[0], ov[0] == vs[0], ok[1] == ks[1], ov[1] == vs[1])
        swap_ord = claripy.And(ok[0] == ks[1], ov[0] == vs[1], ok[1] == ks[0], ov[1] == vs[0])
        _prove_claripy_unsat(
            f"{sym_name} N=2",
            claripy.Or(gt(ok[0], ok[1]), claripy.Not(claripy.Or(same_ord, swap_ord))),
            diag={"k0": ks[0], "k1": ks[1], "v0": vs[0], "v1": vs[1],
                  "ok0": ok[0], "ok1": ok[1], "ov0": ov[0], "ov1": ov[1]},
        )
        return (
            f"PASS [angr->Z3 kv         ] {sym_name:28s} N=2   : {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | sorted+pair-bij PROVED"
        )

    if kind == "func_select16":
        n, k = spec[2], spec[3]
        assert n == 2 and k in (0, 1)
        xs = [claripy.BVS(f"x{i}", 16) for i in range(n)]

        def init_fn(st, p):
            for i in range(n):
                st.memory.store(a0 + 2 * i, xs[i], endness=p.arch.memory_endness)

        final, blocks = _exec_symbolic(proj, sym_name, (a0, n, k), init_fn, hooks)
        val = _ret_reg(final, proj, 2, False)
        exp = claripy.If(claripy.SLE(xs[0], xs[1]), xs[k], xs[1 - k])
        _prove_claripy_unsat(f"{sym_name} N={n} k={k}", val != exp)
        return (
            f"PASS [angr->Z3 select16   ] {sym_name:28s} N={n:<3d}k={k}: {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | full 16b domain PROVED"
        )

    raise AssertionError(f"Unknown functional target kind: {kind}")


def _run_ct_target(kind: str, spec: tuple) -> str:
    arch, sym_name = spec[0], spec[1]
    proj, hooks = _G_PROJS[arch]
    a0, a1, o0, o1, scr = 0x200000, 0x210000, 0x300000, 0x310000, 0x1000000
    t0 = time.time()
    check_scratch_bytes = 0
    min_wipe_bytes = 0

    def _prefill_scratch(st, scb: int):
        for off in range(0, scb, 8):
            st.memory.store(scr + off, claripy.BVV(0xA5A5A5A5A5A5A5A5, 64))

    def _next_pow2(v: int) -> int:
        return 1 if v <= 1 else 1 << (v - 1).bit_length()

    if kind == "ct_sort":
        n, eb = spec[2], spec[3]
        call_args = (a0, n)
        init_fn = lambda st, p: _store_sym(st, p, a0, n, eb)
        check_fn = lambda fin, p: fin.memory.load(a0, eb, endness=p.arch.memory_endness).symbolic
        tag = f"N={n:<4d}"
    elif kind == "ct_kv":
        n, kb, vb = spec[2], spec[3], spec[4]
        call_args = (a0, a1, n)
        init_fn = lambda st, p: (_store_sym(st, p, a0, n, kb, "k"), _store_sym(st, p, a1, n, vb, "v"))
        check_fn = lambda fin, p: (
            fin.memory.load(a0, kb, endness=p.arch.memory_endness).symbolic
            and fin.memory.load(a1, vb, endness=p.arch.memory_endness).symbolic
        )
        tag = f"N={n:<4d}"
    elif kind == "ct_topk_kv":
        n, k, kb, vb = spec[2], spec[3], spec[4], spec[5]
        use_scr = k > 32
        check_scratch_bytes = 4096 if use_scr else 0
        min_wipe_bytes = _next_pow2(k) * (kb + vb) if use_scr else 0
        call_args = (a0, a1, n, k, o0, o1, 0, scr if use_scr else 0, check_scratch_bytes)
        init_fn = lambda st, p: (
            _store_sym(st, p, a0, n, kb, "k"),
            _store_sym(st, p, a1, n, vb, "v"),
            _prefill_scratch(st, check_scratch_bytes) if use_scr else None,
        )
        check_fn = lambda fin, p: (
            fin.memory.load(o0, kb, endness=p.arch.memory_endness).symbolic
            and fin.memory.load(o1, vb, endness=p.arch.memory_endness).symbolic
        )
        tag = f"N={n:<3d} k={k:<2d}"
    elif kind == "ct_argtopk":
        n, k, kb = spec[2], spec[3], spec[4]
        check_scratch_bytes = 4096
        min_wipe_bytes = _next_pow2(k) * (8 if kb == 4 else 16) if k > 32 else 0
        call_args = (a0, n, k, o0, 0, scr, check_scratch_bytes)
        init_fn = lambda st, p: (_store_sym(st, p, a0, n, kb, "k"), _prefill_scratch(st, check_scratch_bytes))
        check_fn = lambda fin, p: fin.memory.load(o0, 8, endness=p.arch.memory_endness).symbolic
        tag = f"N={n:<3d} k={k:<2d}"
    elif kind == "ct_argsort":
        n, kb = spec[2], spec[3]
        check_scratch_bytes = 4096
        min_wipe_bytes = n * kb
        call_args = (a0, n, o0, 0, scr, check_scratch_bytes)
        init_fn = lambda st, p: (_store_sym(st, p, a0, n, kb, "k"), _prefill_scratch(st, check_scratch_bytes))
        check_fn = lambda fin, p: fin.memory.load(o0, 8, endness=p.arch.memory_endness).symbolic
        tag = f"N={n:<4d}"
    elif kind == "ct_select":
        n, k, eb, is_float = spec[2], spec[3], spec[4], spec[5]
        call_args = (a0, n, k)
        init_fn = lambda st, p: _store_sym(st, p, a0, n, eb)
        check_fn = lambda fin, p: _ret_reg(fin, p, eb, is_float).symbolic
        tag = f"N={n:<3d} k={k:<2d}"
    elif kind == "ct_select4b":
        n, k, eb, mode = spec[2], spec[3], spec[4], spec[5]
        call_args = (a0, n, k, mode)
        init_fn = lambda st, p: _store_sym(st, p, a0, n, eb)
        check_fn = lambda fin, p: _ret_reg(fin, p, eb, False).symbolic
        tag = f"N={n:<3d} k={k:<2d}"
    elif kind == "ct_compact":
        n, eb = spec[2], spec[3]
        call_args = (a0, a1, n, eb) if sym_name.endswith("_bytes") else (a0, a1, n)

        def init_fn(st, p):
            _store_sym(st, p, a0, n, eb)
            for i in range(n):
                st.memory.store(a1 + i, claripy.BVS(f"m{i}", 8))

        check_fn = lambda fin, p: (
            _ret_reg(fin, p, 8, False).symbolic
            and fin.memory.load(a0, eb, endness=p.arch.memory_endness).symbolic
        )
        tag = f"N={n:<4d}"
    else:
        raise AssertionError(f"Unknown CT target kind: {kind}")

    final, blocks = _exec_symbolic(proj, sym_name, call_args, init_fn, hooks)
    if not check_fn(final, proj):
        raise AssertionError(f"{sym_name}: non-symbolic output (early exit?)")
    zero_note = ""
    if check_scratch_bytes:
        zeroed, _ = _check_zeroization(
            sym_name, final, proj, scratch_addr=scr, scratch_bytes=check_scratch_bytes,
            min_wipe_bytes=min_wipe_bytes,
        )
        if zeroed:
            zero_note = f" | scratch wiped ({zeroed}B exact)"
    spill = getattr(final, "_tt_sym_stack", 0)
    spill_note = f" | stack-spill {spill}B" if spill else ""
    return (
        f"PASS [angr CT             ] {sym_name:28s} {tag}: {time.time() - t0:5.2f}s | "
        f"{blocks:3d} blks | 0 forks | 0 constraints | 0 sym-addrs{zero_note}{spill_note}"
    )


def _run_work_item(item: tuple[str, tuple]) -> str:
    kind, spec = item
    if kind.startswith("func_"):
        return _run_func_target(kind, spec)
    if kind == "sort":
        arch, plan_key, sym_name, n, eb = spec[:5]
        domain = spec[5] if len(spec) > 5 else "sint"
        descending = spec[6] if len(spec) > 6 else False
        proj, hooks = _G_PROJS[arch]
        t0 = time.time()
        bin_dag, bin_outs, blocks = unroll_and_extract(proj, sym_name, n, eb, allowed_hooks=hooks, domain=domain)
        plan_dag, plan_outs = _G_PLANS[plan_key]
        label = f"{sym_name}_{n}" if domain != "sint" or descending or not plan_key.startswith(sym_name) else plan_key
        assert_exact_dag_iso(label, bin_dag, bin_outs, plan_dag, list(reversed(plan_outs)) if descending else plan_outs)
        diff_ok = assert_diff_concrete(arch, sym_name, n, eb, domain, bin_dag, bin_outs)
        tag = "angr->Lean4" if domain == "sint" and not descending else f"angr->Lean4+{domain}"
        if diff_ok:
            tag += "+diff"
        return (
            f"PASS [{tag:22s}] {label:28s}: {time.time() - t0:5.2f}s | {blocks:3d} blks | "
            f"0 forks | 0 sym-addrs | {len(bin_dag.gates):5d} gates == Lean4 ({n}/{n} outputs exact)"
        )
    if kind == "sort_z3":
        arch, plan_key, sym_name, n, eb, domain, descending = spec
        proj, hooks = _G_PROJS[arch]
        t0 = time.time()
        bin_dag, bin_outs, blocks = unroll_and_extract(proj, sym_name, n, eb, allowed_hooks=hooks, domain=domain)
        diff_ok = assert_diff_concrete(arch, sym_name, n, eb, domain, bin_dag, bin_outs)
        plan_dag, plan_outs = _G_PLANS[plan_key]
        label = f"{sym_name}_{n}"
        assert_z3_miter_lean(label, bin_dag, bin_outs, plan_dag, plan_outs, descending=descending)
        tag = "angr->Z3==Lean4+diff" if diff_ok else "angr->Z3==Lean4"
        return (
            f"PASS [{tag:22s}] {label:28s}: {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | {len(bin_dag.gates):5d} gates == Lean4 (0-1 SAT miter)"
        )
    if kind == "topk_z3":
        arch, plan_key, sym_name, n, eb, k = spec
        proj, hooks = _G_PROJS[arch]
        t0 = time.time()
        bin_dag, bin_outs, blocks = unroll_and_extract(proj, sym_name, n, eb, is_topk=True, k=k, allowed_hooks=hooks)
        diff_ok = assert_diff_concrete(arch, sym_name, n, eb, "sint", bin_dag, bin_outs, k=k)
        plan_dag, plan_outs = _G_PLANS[plan_key]
        label = f"{sym_name}_{n}_k{k}"
        assert_z3_miter_lean(label, bin_dag, bin_outs, plan_dag, plan_outs, k=k)
        tag = "angr->Z3 topk+diff" if diff_ok else "angr->Z3 topk==Lean4"
        return (
            f"PASS [{tag:22s}] {label:28s}: {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | {len(bin_dag.gates):5d} gates == Lean4[:{k}] (0-1 SAT)"
        )
    if kind == "topk":
        arch, sym_name, n, eb, k = spec
        proj, hooks = _G_PROJS[arch]
        t0 = time.time()
        bin_dag, bin_outs, blocks = unroll_and_extract(proj, sym_name, n, eb, is_topk=True, k=k, allowed_hooks=hooks)
        diff_ok = assert_diff_concrete(arch, sym_name, n, eb, "sint", bin_dag, bin_outs, k=k)
        tag = "angr CT+DAG+diff" if diff_ok else "angr CT+DAG"
        return (
            f"PASS [{tag:22s}] {sym_name:24s} N={n:<4d} k={k}: {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | {len(bin_dag.gates):5d} pure min/max gates"
        )
    return _run_ct_target(kind, spec)


def _simd_ct_targets(arch: str, extra_topk_kv: list[tuple] | None = None) -> list[tuple[str, tuple]]:
    p = f"ttsort_{arch}"
    items: list[tuple[str, tuple]] = [
        ("func_compact", (arch, f"{p}_compact_u32", 8, 4)),
        ("func_compact", (arch, f"{p}_compact_u64", 8, 8)),
        ("func_sort128", (arch, f"{p}_int128", True)),
        ("func_sort128", (arch, f"{p}_uint128", False)),
        ("func_kv", (arch, f"{p}_kv_i32_u32", 4, 4, True)),
        ("func_kv", (arch, f"{p}_kv_u64_u64", 8, 8, False)),
        ("func_select16", (arch, f"{p}_int16_select", 2, 0)),
        ("func_select16", (arch, f"{p}_int16_select", 2, 1)),
        ("ct_select4b", (arch, f"{p}_select32_4b", 65, 32, 4, 0)),
        ("ct_select4b", (arch, f"{p}_select64_4b", 65, 32, 8, 0)),
        ("ct_sort", (arch, f"{p}_int128", 8, 16)),
        ("ct_sort", (arch, f"{p}_uint128", 8, 16)),
        ("ct_kv", (arch, f"{p}_kv_i32_u32", 16, 4, 4)),
        ("ct_kv", (arch, f"{p}_kv_u64_u64", 16, 8, 8)),
        ("ct_kv", (arch, f"{p}_kv_f64_u64", 16, 8, 8)),
        ("ct_topk_kv", (arch, f"{p}_topk_kv_i32_u32", 64, 8, 4, 4)),
        ("ct_topk_kv", (arch, f"{p}_topk_kv_i32_u32", 128, 65, 4, 4)),
        ("ct_topk_kv", (arch, f"{p}_topk_kv_f64_u64", 32, 8, 8, 8)),
        ("ct_compact", (arch, f"{p}_compact_u32", 32, 4)),
        ("ct_compact", (arch, f"{p}_compact_u64", 32, 8)),
        ("ct_compact", (arch, f"{p}_compact_bytes", 16, 12)),
    ]
    if extra_topk_kv:
        items.extend(("ct_topk_kv", (arch, *e)) for e in extra_topk_kv)
    for t, n_tk, n_as, kb in (
        ("i32", 64, 32, 4), ("u32", 64, 32, 4), ("f32", 64, 32, 4),
        ("i64", 32, 16, 8), ("u64", 32, 16, 8), ("f64", 32, 16, 8),
    ):
        items.append(("ct_argtopk", (arch, f"{p}_argtopk_{t}", n_tk, 8, kb)))
        items.append(("ct_argsort", (arch, f"{p}_argsort_{t}", n_as, kb)))
    items.append(("ct_argtopk", (arch, f"{p}_argtopk_i32", 128, 65, 4)))
    for t, eb, is_f in (
        ("int16", 2, False), ("int32", 4, False), ("float32", 4, True),
        ("int64", 8, False), ("float64", 8, True),
    ):
        items.append(("ct_select", (arch, f"{p}_{t}_select", 32, 16, eb, is_f)))
    return items


def _build_work(arch_mode: str, args) -> tuple[dict[str, tuple[angr.Project, set[int]]], list[tuple[str, tuple]]]:
    projs: dict[str, tuple[angr.Project, set[int]]] = {}
    work: list[tuple[str, tuple]] = []

    def want(arch: str, path: str) -> bool:
        return arch_mode == arch or (arch_mode == "all" and pathlib.Path(path).is_file())

    if want("avx2", args.obj):
        projs["avx2"] = (angr.Project(args.obj, auto_load_libs=False), set())
        if not args.fast:
            work.extend([
                ("sort", ("avx2", "ttsort_avx2_int32_1024", "ttsort_avx2_int32", 1024, 4)),
                ("sort", ("avx2", "ttsort_avx2_int32_761", "ttsort_avx2_int32", 761, 4)),
                ("sort", ("avx2", "ttsort_avx2_int32_768", "ttsort_avx2_int32", 768, 4)),
                ("sort", ("avx2", "ttsort_avx2_int32_768", "ttsort_avx2_uint32", 768, 4, "uint_native")),
            ])
        work.extend([
            ("topk", ("avx2", "ttsort_avx2_int32_topk", 1024, 4, 8)),
            ("topk", ("avx2", "ttsort_avx2_int32_topk", 256, 4, 8)),
            ("topk_z3", ("avx2", "ttsort_avx2_int32_64", "ttsort_avx2_int32_topk", 64, 4, 8)),
            ("topk_z3", ("avx2", "ttsort_avx2_int64_128", "ttsort_avx2_int64_topk", 128, 8, 8)),
            ("sort", ("avx2", "ttsort_avx2_int64_128", "ttsort_avx2_int64", 128, 8)),
            ("sort", ("avx2", "ttsort_avx2_int64_64", "ttsort_avx2_int64", 64, 8)),
            ("sort", ("avx2", "ttsort_avx2_int32_64", "ttsort_avx2_int32", 64, 4)),
            ("sort", ("avx2", "ttsort_avx2_int64_16", "ttsort_avx2_int64", 16, 8)),
            ("sort", ("avx2", "ttsort_avx2_int32_16", "ttsort_avx2_int32", 16, 4)),
            ("sort", ("avx2", "ttsort_avx2_int32_64", "ttsort_avx2_uint32", 64, 4, "uint_native")),
            ("sort", ("avx2", "ttsort_avx2_int32_64", "ttsort_avx2_float32", 64, 4, "float")),
            ("sort", ("avx2", "ttsort_avx2_int64_64", "ttsort_avx2_uint64", 64, 8, "uint_xor")),
            ("sort", ("avx2", "ttsort_avx2_int64_64", "ttsort_avx2_float64", 64, 8, "float")),
            ("sort", ("avx2", "ttsort_avx2_int32_16", "ttsort_avx2_uint32_down", 16, 4, "uint_native", True)),
            ("sort", ("avx2", "ttsort_avx2_int32_16", "ttsort_avx2_float32_down", 16, 4, "float", True)),
            ("sort", ("avx2", "ttsort_avx2_int64_16", "ttsort_avx2_float64_down", 16, 8, "float", True)),
            ("sort_z3", ("avx2", "ttsort_bitonic_16", "ttsort_avx2_int16", 16, 2, "sint", False)),
            ("sort_z3", ("avx2", "ttsort_bitonic_16", "ttsort_avx2_uint16", 16, 2, "uint_xor", False)),
            ("sort_z3", ("avx2", "ttsort_bitonic_32", "ttsort_avx2_int16", 32, 2, "sint", False)),
            ("sort_z3", ("avx2", "ttsort_bitonic_32", "ttsort_avx2_uint16", 32, 2, "uint_xor", False)),
        ])
        work.extend(_simd_ct_targets("avx2"))

    if want("avx512", args.obj_avx512):
        p_512 = angr.Project(args.obj_avx512, auto_load_libs=False)
        hooks_512 = patch_evex_vpshufd_mem(p_512)
        print(f"PASS [avx512-patch]: hooked {len(hooks_512)} EVEX vpshufd [mem] site(s) in {args.obj_avx512}")
        projs["avx512"] = (p_512, hooks_512)
        if not args.fast:
            work.extend([
                ("sort", ("avx512", "ttsort_avx512_int32_1024", "ttsort_avx512_int32", 1024, 4)),
                ("sort", ("avx512", "ttsort_avx512_int32_761", "ttsort_avx512_int32", 761, 4)),
            ])
        for n in (512, 256, 128, 64):
            work.append(("sort", ("avx512", f"ttsort_avx512_int32_{n}", "ttsort_avx512_int32", n, 4)))
        for n in (512, 256, 128, 64, 32, 16, 8):
            work.append(("sort", ("avx512", f"ttsort_avx512_int64_{n}", "ttsort_avx512_int64", n, 8)))
        work.extend([
            ("topk", ("avx512", "ttsort_avx512_int32_topk", 1024, 4, 8)),
            ("topk", ("avx512", "ttsort_avx512_int64_topk", 256, 8, 8)),
            ("topk_z3", ("avx512", "ttsort_avx512_int32_64", "ttsort_avx512_int32_topk", 64, 4, 8)),
            ("topk_z3", ("avx512", "ttsort_avx512_int64_64", "ttsort_avx512_int64_topk", 64, 8, 8)),
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_uint32", 256, 4, "uint_native")),
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_float32", 256, 4, "float")),
            ("sort", ("avx512", "ttsort_avx512_int64_64", "ttsort_avx512_uint64", 64, 8, "uint_native")),
            ("sort", ("avx512", "ttsort_avx512_int64_128", "ttsort_avx512_uint64", 128, 8, "uint_native")),
            ("sort", ("avx512", "ttsort_avx512_int64_64", "ttsort_avx512_float64", 64, 8, "float")),
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_uint32_down", 256, 4, "uint_native", True)),
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_float32_down", 256, 4, "float", True)),
            ("sort", ("avx512", "ttsort_avx512_int64_64", "ttsort_avx512_float64_down", 64, 8, "float", True)),
            ("sort_z3", ("avx512", "ttsort_bitonic_32", "ttsort_avx512_int16", 32, 2, "sint", False)),
            ("sort_z3", ("avx512", "ttsort_bitonic_32", "ttsort_avx512_uint16", 32, 2, "uint_xor", False)),
        ])
        work.extend(_simd_ct_targets("avx512", [("ttsort_avx512_topk_kv_f32_u32", 64, 8, 4, 4)]))

    if want("sse42", args.obj_sse42):
        projs["sse42"] = (angr.Project(args.obj_sse42, auto_load_libs=False), set())
        if not args.fast:
            work.append(("sort", ("sse42", "ttsort_neon_int32_1024", "ttsort_sse42_int32", 1024, 4)))
        work.extend([
            ("sort", ("sse42", "ttsort_neon_int32_512", "ttsort_sse42_int32", 512, 4)),
            ("sort", ("sse42", "ttsort_neon_int32_256", "ttsort_sse42_int32", 256, 4)),
            ("sort", ("sse42", "ttsort_neon_int32_256", "ttsort_sse42_uint32", 256, 4, "uint_native")),
            ("sort", ("sse42", "ttsort_neon_int32_256", "ttsort_sse42_float32", 256, 4, "float")),
            ("sort", ("sse42", "ttsort_neon_int32_256", "ttsort_sse42_uint32_down", 256, 4, "uint_native", True)),
            ("sort", ("sse42", "ttsort_neon_int32_256", "ttsort_sse42_float32_down", 256, 4, "float", True)),
            ("sort", ("sse42", "ttsort_neon_int64_128", "ttsort_sse42_int64", 128, 8)),
            ("sort", ("sse42", "ttsort_sse42_int64_64", "ttsort_sse42_int64", 64, 8)),
            ("sort", ("sse42", "ttsort_sse42_int64_64", "ttsort_sse42_uint64", 64, 8, "uint_xor")),
            ("sort", ("sse42", "ttsort_sse42_int64_64", "ttsort_sse42_float64", 64, 8, "float")),
            ("sort", ("sse42", "ttsort_sse42_int64_64", "ttsort_sse42_uint64_down", 64, 8, "uint_xor", True)),
            ("sort", ("sse42", "ttsort_sse42_int64_64", "ttsort_sse42_float64_down", 64, 8, "float", True)),
            ("topk", ("sse42", "ttsort_sse42_int32_topk", 256, 4, 8)),
            ("topk", ("sse42", "ttsort_sse42_int64_topk", 128, 8, 8)),
            ("topk_z3", ("sse42", "ttsort_neon_int64_64", "ttsort_sse42_int32_topk", 64, 4, 8)),
            ("topk_z3", ("sse42", "ttsort_neon_int64_64", "ttsort_sse42_int64_topk", 64, 8, 8)),
        ])

    if want("neon", args.obj_neon):
        projs["neon"] = (angr.Project(args.obj_neon, auto_load_libs=False), set())
        if not args.fast:
            work.append(("sort", ("neon", "ttsort_neon_int32_1024", "ttsort_neon_int32", 1024, 4)))
        work.extend([
            ("sort", ("neon", "ttsort_neon_int32_512", "ttsort_neon_int32", 512, 4)),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_int32", 256, 4)),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_uint32", 256, 4, "uint_native")),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_float32", 256, 4, "float")),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_uint32_down", 256, 4, "uint_native", True)),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_float32_down", 256, 4, "float", True)),
            ("sort", ("neon", "ttsort_neon_int64_128", "ttsort_neon_int64", 128, 8)),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_int64", 64, 8)),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_uint64", 64, 8, "uint_native")),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_float64", 64, 8, "float")),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_uint64_down", 64, 8, "uint_native", True)),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_float64_down", 64, 8, "float", True)),
            ("sort_z3", ("neon", "ttsort_bitonic_16", "ttsort_neon_int16", 16, 2, "sint", False)),
            ("sort_z3", ("neon", "ttsort_bitonic_16", "ttsort_neon_uint16", 16, 2, "uint_xor", False)),
            ("sort_z3", ("neon", "ttsort_bitonic_32", "ttsort_neon_int16", 32, 2, "sint", False)),
            ("sort_z3", ("neon", "ttsort_bitonic_32", "ttsort_neon_uint16", 32, 2, "uint_xor", False)),
            ("topk", ("neon", "ttsort_neon_int32_topk", 256, 4, 8)),
            ("topk", ("neon", "ttsort_neon_int64_topk", 128, 8, 8)),
            ("topk_z3", ("neon", "ttsort_neon_int64_64", "ttsort_neon_int32_topk", 64, 4, 8)),
            ("topk_z3", ("neon", "ttsort_neon_int64_64", "ttsort_neon_int64_topk", 64, 8, 8)),
        ])
        work.extend(_simd_ct_targets("neon"))

    if want("portable", args.obj_portable):
        projs["portable"] = (angr.Project(args.obj_portable, auto_load_libs=False), set())
        work.extend([
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_int32", 16, 4, "sint", False)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_uint32", 16, 4, "uint_xor", False)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_float32", 16, 4, "float", False)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_int32_down", 16, 4, "sint", True)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_int64", 16, 8, "sint", False)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_uint64", 16, 8, "uint_xor", False)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_float64", 16, 8, "float", False)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_int64_down", 16, 8, "sint", True)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_int16", 16, 2, "sint", False)),
            ("sort_z3", ("portable", "ttsort_bitonic_16", "ttsort_portable_uint16", 16, 2, "uint_xor", False)),
            ("topk_z3", ("portable", "ttsort_bitonic_32", "ttsort_portable_int32_topk", 32, 4, 8)),
            ("topk_z3", ("portable", "ttsort_bitonic_32", "ttsort_portable_int64_topk", 32, 8, 8)),
            ("func_compact", ("portable", "ttsort_portable_compact_u32", 8, 4)),
            ("func_compact", ("portable", "ttsort_portable_compact_u64", 8, 8)),
            ("func_sort128", ("portable", "ttsort_portable_int128", True)),
            ("func_sort128", ("portable", "ttsort_portable_uint128", False)),
            ("func_kv", ("portable", "ttsort_portable_kv_i32_u32", 4, 4, True)),
            ("func_kv", ("portable", "ttsort_portable_kv_u64_u64", 8, 8, False)),
            ("func_select16", ("portable", "ttsort_portable_int16_select", 2, 0)),
            ("func_select16", ("portable", "ttsort_portable_int16_select", 2, 1)),
            ("ct_sort", ("portable", "ttsort_portable_int128", 8, 16)),
            ("ct_sort", ("portable", "ttsort_portable_uint128", 8, 16)),
            ("ct_kv", ("portable", "ttsort_portable_kv_i32_u32", 16, 4, 4)),
            ("ct_kv", ("portable", "ttsort_portable_kv_u64_u64", 16, 8, 8)),
            ("ct_topk_kv", ("portable", "ttsort_portable_topk_kv_i32_u32", 32, 8, 4, 4)),
            ("ct_argtopk", ("portable", "ttsort_portable_argtopk_i32", 32, 8, 4)),
            ("ct_argtopk", ("portable", "ttsort_portable_argtopk_i32", 64, 33, 4)),
            ("ct_argtopk", ("portable", "ttsort_portable_argtopk_i64", 16, 8, 8)),
            ("ct_argsort", ("portable", "ttsort_portable_argsort_i32", 16, 4)),
            ("ct_argsort", ("portable", "ttsort_portable_argsort_i64", 16, 8)),
            ("ct_select", ("portable", "ttsort_portable_int32_select", 32, 16, 4, False)),
            ("ct_select", ("portable", "ttsort_portable_int64_select", 32, 16, 8, False)),
            ("ct_compact", ("portable", "ttsort_portable_compact_u32", 32, 4)),
            ("ct_compact", ("portable", "ttsort_portable_compact_u64", 32, 8)),
            ("ct_compact", ("portable", "ttsort_portable_compact_bytes", 16, 12)),
        ])

    return projs, work


def main() -> int:
    global _G_PROJS, _G_PLANS, _G_DIFF_RUNNERS
    ap = argparse.ArgumentParser(description="Binary-to-Lean translation validator for ttsort")
    ap.add_argument("--arch", choices=("sse42", "avx2", "avx512", "neon", "portable", "all"), default="all")
    ap.add_argument("--obj", default="build/ttsort_avx2.o")
    ap.add_argument("--obj-sse42", default="build/ttsort_sse42.o")
    ap.add_argument("--obj-avx512", default="build/ttsort_avx512.o")
    ap.add_argument("--obj-neon", default="build/ttsort_neon.o")
    ap.add_argument("--obj-portable", default="build/ttsort_portable.o")
    ap.add_argument("--emit-plans", default="proofs/.lake/build/bin/emit_plans")
    ap.add_argument("--fast", action="store_true", help="Skip N=761 and N=1024")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, min(os.cpu_count() or 1, 8)))
    args = ap.parse_args()

    install_irop_patches()
    t_all = time.time()
    check_rules_z3()

    emit_bin = pathlib.Path(args.emit_plans)
    if not emit_bin.is_file():
        raise SystemExit(f"FAIL: {emit_bin} not found. Build with: (cd proofs && lake build emit_plans)")
    lean_plans = load_lean_plans(emit_bin)
    print(f"PASS [lean-plans]: loaded {len(lean_plans)} Lean-proved circuits from {emit_bin}")

    projs, work = _build_work(args.arch, args)

    def _work_priority(item: tuple[str, tuple]) -> tuple[int, int]:
        """Schedule slowest targets first (761, 1024, portable select64, compact_u64, topk_z3) to minimize tail latency."""
        kind, spec = item
        n = spec[3] if kind in ("sort", "sort_z3", "topk_z3") else (2 if kind in ("func_sort128", "func_kv") else spec[2])
        if kind == "sort" and n == 761:
            return (0, -n)
        if kind == "ct_select4b":
            return (0, -n)
        if kind == "sort" and n >= 1024:
            return (1, -n)
        if kind == "ct_select" and spec[0] == "portable" and spec[4] == 8:
            return (2, -n)
        if kind in ("func_compact", "topk_z3"):
            return (3, -n)
        return (4, -n)

    work.sort(key=_work_priority)

    arch_objs = {
        "sse42": args.obj_sse42, "avx2": args.obj, "avx512": args.obj_avx512,
        "neon": args.obj_neon, "portable": args.obj_portable,
    }
    syms_by_arch: dict[str, list[tuple[str, int, bool]]] = {a: [] for a in projs}
    for kind, spec in work:
        if kind in ("sort", "sort_z3"):
            syms_by_arch[spec[0]].append((spec[2], spec[4], False))
        elif kind == "topk_z3":
            syms_by_arch[spec[0]].append((spec[2], spec[4], True))
        elif kind == "topk":
            syms_by_arch[spec[0]].append((spec[1], spec[3], True))

    with tempfile.TemporaryDirectory(prefix="ttsort_diff_") as td:
        td_path = pathlib.Path(td)
        diff_runners: dict[str, pathlib.Path | None] = {}
        diff_skipped: list[str] = []
        for arch in sorted(projs):
            if arch == "avx512" and not pathlib.Path(args.obj).is_file():
                diff_runners[arch] = None
                diff_skipped.append(f"{arch} (missing {args.obj})")
                continue
            if arch == "sse42" and not pathlib.Path(args.obj_portable).is_file():
                diff_runners[arch] = None
                diff_skipped.append(f"{arch} (missing {args.obj_portable})")
                continue
            extra = [args.obj] if arch == "avx512" else ([args.obj_portable] if arch == "sse42" else [])
            runner, reason = _build_diff_runner(arch, arch_objs[arch], syms_by_arch[arch], td_path, extra_objs=extra)
            diff_runners[arch] = runner
            if runner is None:
                diff_skipped.append(f"{arch} ({reason})")
        active_diff = [a for a, p in sorted(diff_runners.items()) if p is not None]
        print(
            f"PASS [diff-runners]: enabled={active_diff or ['none']}"
            + (f" | skipped=[{', '.join(diff_skipped)}]" if diff_skipped else "")
        )

        _G_PROJS, _G_PLANS, _G_DIFF_RUNNERS = projs, lean_plans, diff_runners
        workers = min(args.jobs, len(work))
        if workers > 1 and "fork" in multiprocessing.get_all_start_methods():
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                for line in pool.imap_unordered(_run_work_item, work):
                    print(line, flush=True)
        else:
            for item in work:
                print(_run_work_item(item), flush=True)

    print(f"ALL BINARY-TO-LEAN VERIFICATION GATES PASSED ({len(work)} targets, arch={args.arch}) in {time.time() - t_all:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
