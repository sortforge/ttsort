#!/usr/bin/env python3
"""Verify compiled ttsort ELF objects (AVX2, AVX-512, NEON, portable) against Lean 4."""
import argparse
import logging
import multiprocessing
import os
import pathlib
import subprocess
import sys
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

    # Avoid claripy pushing 32<->64 extracts through unmemoized shared sorting DAGs.
    orig_64to32 = vex_irop.operations["Iop_64to32"]._calculate
    orig_64hi32 = vex_irop.operations["Iop_64HIto32"]._calculate
    orig_32hl64 = vex_irop.operations["Iop_32HLto64"]._calculate

    def fast_32u64(args):
        a = args[0]
        return claripy.BVV(a.args[0] & 0xFFFFFFFF, 64) if a.op == "BVV" else claripy.BV("ZeroExt", (32, a))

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
        if a.op in ("__xor__", "__and__"):
            return claripy.BV("Extract", (31, 0, a))
        return orig_64to32(args)

    def fast_64hi32(args):
        a = args[0]
        if a.op == "BVV":
            return claripy.BVV((a.args[0] >> 32) & 0xFFFFFFFF, 32)
        if a.op == "Concat" and a.args[0].size() == 32:
            return a.args[0]
        if a.op in ("__xor__", "__and__"):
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

    vex_irop.operations["Iop_32Uto64"]._calculate = fast_32u64
    vex_irop.operations["Iop_64to32"]._calculate = fast_64to32
    vex_irop.operations["Iop_64HIto32"]._calculate = fast_64hi32
    vex_irop.operations["Iop_32HLto64"]._calculate = fast_32hl64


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
            old = claripy.BVV(0, vec_bits) if zeroing else state.registers.load(dst_reg)
            masked = []
            for i in range(4 * n_lanes):
                bit = kval[i : i]
                new_d = res[(i + 1) * 32 - 1 : i * 32]
                old_d = old[(i + 1) * 32 - 1 : i * 32]
                masked.append((new_d if bit.concrete_value == 1 else old_d) if bit.concrete else claripy.If(bit == 1, new_d, old_d))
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
            (f"uint_flip_invol_{bits}", (a ^ sign) ^ sign, a),
            (f"uint_flip_order_{bits}", z3.ULE(a, b), (a ^ sign) <= (b ^ sign)),
        ]
        if bits in (32, 64):
            sgt_m = z3.If(a > b, all_ones, zero)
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

    sym_addrs: list[tuple[str, object]] = []
    state.inspect.b(
        "mem_read", when=angr.BP_BEFORE,
        action=lambda s: sym_addrs.append(("R", s.inspect.attrs.mem_read_address))
        if isinstance(s.inspect.attrs.mem_read_address, claripy.ast.Base) and s.inspect.attrs.mem_read_address.symbolic else None,
    )
    state.inspect.b(
        "mem_write", when=angr.BP_BEFORE,
        action=lambda s: sym_addrs.append(("W", s.inspect.attrs.mem_write_address))
        if isinstance(s.inspect.attrs.mem_write_address, claripy.ast.Base) and s.inspect.attrs.mem_write_address.symbolic else None,
    )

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
            if getattr(proc, "display_name", "") not in ("memcpy", "memmove", "memset"):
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
    return final, blocks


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
    top_val = (1 << (bits - 1)) - 1
    sign_val = 1 << (bits - 1)
    out_n, base = (k, out_addr) if is_topk else (n, buf_addr)
    raw_outs = [final.memory.load(base + elem_bytes * i, elem_bytes, endness=proj.arch.memory_endness) for i in range(out_n)]

    dag = CanonDag(n)
    memo: dict[int, int] = {}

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
        if inner.op == "If":
            cond, t, f = inner.args
            if (
                cond.op == "SGT" and t.op == "BVV" and f.op == "BVV"
                and t.args[0] == (1 << bits) - 1 and f.args[0] == 0
            ):
                return cond.args[0], cond.args[1], neg
        return None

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
            return node

    sign_bvv = claripy.BVV(sign_val, bits)
    outs = []
    for idx, o in enumerate(raw_outs):
        o = peel(o)
        if domain == "uint_xor":
            if o.op == "__xor__" and len(o.args) == 2:
                a0, a1 = o.args
                if a0.op == "BVV" and a0.args[0] == sign_val:
                    outs.append(a1)
                    continue
                if a1.op == "BVV" and a1.args[0] == sign_val:
                    outs.append(a0)
                    continue
            outs.append(claripy.BV("__xor__", (o, sign_bvv)))
        elif domain == "float":
            if o.op != "__xor__":
                raise AssertionError(f"{sym_name} N={n}: float output[{idx}] missing post-flip XOR")
            o_bag = xor_bag(o)
            found = next(
                (inner for arg in o.args if (inner := _match_float_flip_mask(arg, bits)) is not None and xor_bag(inner) == (o_bag ^ {xor_key(arg)})),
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
        if domain in ("sint", "uint_native") and node.op == "BVS":
            if not node.args[0].startswith("x"):
                raise AssertionError(f"Unexpected symbolic variable {node.args[0]}")
            return ("in", int(node.args[0].split("_")[0][1:]))
        if domain == "uint_xor" and node.op == "__xor__" and len(node.args) == 2:
            for bvs_c, cnst in (node.args, (node.args[1], node.args[0])):
                if cnst.op == "BVV" and cnst.args[0] == sign_val and bvs_c.op == "BVS" and bvs_c.args[0].startswith("x"):
                    return ("in", int(bvs_c.args[0].split("_")[0][1:]))
        if domain == "float" and node.op == "__xor__" and len(node.args) == 2:
            for bvs_c, m_c in (node.args, (node.args[1], node.args[0])):
                if bvs_c.op == "BVS" and bvs_c.args[0].startswith("x"):
                    inner = _match_float_flip_mask(m_c, bits)
                    if inner is not None and id(inner) == id(bvs_c):
                        return ("in", int(bvs_c.args[0].split("_")[0][1:]))

        if node.op == "BVV" and node.args[0] == top_val and domain != "uint_native":
            return ("top",)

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
                if id(ca) == id(t) and id(cb) == id(f):
                    return ("min" if is_lt else "max", ca, cb)
                if id(ca) == id(f) and id(cb) == id(t):
                    return ("max" if is_lt else "min", ca, cb)

        if node.op == "__xor__" and domain != "uint_native":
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

        raise AssertionError(
            f"{sym_name} N={n} ({domain}): unrecognized AST node op={node.op} n_args={len(node.args)}"
        )

    for root in outs:
        stack = [(root, False)]
        while stack:
            node, visited = stack.pop()
            nid = id(node)
            if nid in memo:
                continue
            m = match_node(node)
            if m[0] == "in":
                memo[nid] = m[1]
            elif m[0] == "top":
                memo[nid] = dag.top
            else:
                op_kind, ca, cb = m
                if not visited:
                    stack.append((node, True))
                    if id(ca) not in memo:
                        stack.append((ca, False))
                    if id(cb) not in memo:
                        stack.append((cb, False))
                else:
                    memo[nid] = dag.op(op_kind, memo[id(ca)], memo[id(cb)])

    return dag, [memo[id(o)] for o in outs], blocks


def assert_z3_miter_lean(
    label: str, bin_dag: CanonDag, bin_outs: list[int],
    plan_dag: CanonDag, plan_outs: list[int], descending: bool = False,
) -> None:
    """Prove pure min/max DAG matches a Lean sorting circuit on all {0,1}^n via SAT miter."""
    n = bin_dag.num_inputs
    if plan_dag.num_inputs != n or len(bin_outs) != n or len(plan_outs) != n:
        raise AssertionError(f"{label}: dimension mismatch")
    bv = [z3.Bool(f"b{i}") for i in range(n)]

    def eval_bool(dag: CanonDag, outs: list[int]) -> list[z3.BoolRef]:
        wires: list[z3.BoolRef] = list(bv) + [z3.BoolVal(True)]
        for kind, a, b in dag.gates:
            wires.append(z3.And(wires[a], wires[b]) if kind == "min" else z3.Or(wires[a], wires[b]))
        return [wires[w] for w in outs]

    got_b = eval_bool(bin_dag, bin_outs)
    ref_b = eval_bool(plan_dag, list(reversed(plan_outs)) if descending else plan_outs)
    s = z3.Solver()
    s.add(z3.Or([got_b[i] != ref_b[i] for i in range(n)]))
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


def _ret_reg(fin, proj: angr.Project, eb: int, is_float: bool = False):
    reg = (fin.regs.q0 if is_float else fin.regs.x0) if proj.arch.name == "AARCH64" else (
        fin.regs.xmm0 if is_float else fin.regs.rax
    )
    return reg[eb * 8 - 1 : 0]


def _run_ct_target(kind: str, spec: tuple) -> str:
    arch, sym_name = spec[0], spec[1]
    proj, hooks = _G_PROJS[arch]
    a0, a1, o0, o1, scr = 0x200000, 0x210000, 0x300000, 0x310000, 0x400000
    t0 = time.time()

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
        call_args = (a0, a1, n, k, o0, o1, 0, 0, 0)
        init_fn = lambda st, p: (_store_sym(st, p, a0, n, kb, "k"), _store_sym(st, p, a1, n, vb, "v"))
        check_fn = lambda fin, p: (
            fin.memory.load(o0, kb, endness=p.arch.memory_endness).symbolic
            and fin.memory.load(o1, vb, endness=p.arch.memory_endness).symbolic
        )
        tag = f"N={n:<3d} k={k:<2d}"
    elif kind == "ct_argtopk":
        n, k, kb = spec[2], spec[3], spec[4]
        call_args = (a0, n, k, o0, 0, scr, 4096)
        init_fn = lambda st, p: _store_sym(st, p, a0, n, kb, "k")
        check_fn = lambda fin, p: fin.memory.load(o0, 8, endness=p.arch.memory_endness).symbolic
        tag = f"N={n:<3d} k={k:<2d}"
    elif kind == "ct_argsort":
        n, kb = spec[2], spec[3]
        call_args = (a0, n, o0, 0, scr, 4096)
        init_fn = lambda st, p: _store_sym(st, p, a0, n, kb, "k")
        check_fn = lambda fin, p: fin.memory.load(o0, 8, endness=p.arch.memory_endness).symbolic
        tag = f"N={n:<4d}"
    elif kind == "ct_select":
        n, k, eb, is_float = spec[2], spec[3], spec[4], spec[5]
        call_args = (a0, n, k)
        init_fn = lambda st, p: _store_sym(st, p, a0, n, eb)
        check_fn = lambda fin, p: _ret_reg(fin, p, eb, is_float).symbolic
        tag = f"N={n:<3d} k={k:<2d}"
    elif kind == "ct_compact":
        n, eb = spec[2], spec[3]
        call_args = (a0, a1, n, eb) if sym_name.endswith("_bytes") else (a0, a1, n)

        def init_fn(st, p):
            _store_sym(st, p, a0, n, eb)
            for i in range(n):
                st.memory.store(a1 + i, claripy.Concat(claripy.BVV(0, 7), claripy.BVS(f"m{i}", 1)))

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
    return (
        f"PASS [angr CT             ] {sym_name:28s} {tag}: {time.time() - t0:5.2f}s | "
        f"{blocks:3d} blks | 0 forks | 0 constraints | 0 sym-addrs"
    )


def _run_work_item(item: tuple[str, tuple]):
    kind, spec = item
    if kind == "sort":
        arch, plan_key, sym_name, n, eb = spec[:5]
        domain = spec[5] if len(spec) > 5 else "sint"
        descending = spec[6] if len(spec) > 6 else False
        proj, hooks = _G_PROJS[arch]
        t0 = time.time()
        bin_dag, bin_outs, blocks = unroll_and_extract(proj, sym_name, n, eb, allowed_hooks=hooks, domain=domain)
        plan_dag, plan_outs = _G_PLANS[plan_key]
        label = f"{sym_name}_{n}" if domain != "sint" or descending else plan_key
        assert_exact_dag_iso(label, bin_dag, bin_outs, plan_dag, list(reversed(plan_outs)) if descending else plan_outs)
        tag = "angr->Lean4" if domain == "sint" and not descending else f"angr->Lean4+{domain}"
        return (
            f"PASS [{tag:20s}] {label:28s}: {time.time() - t0:5.2f}s | {blocks:3d} blks | "
            f"0 forks | 0 sym-addrs | {len(bin_dag.gates):5d} gates == Lean4 ({n}/{n} outputs exact)"
        )
    if kind == "sort_z3":
        arch, plan_key, sym_name, n, eb, domain, descending = spec
        proj, hooks = _G_PROJS[arch]
        t0 = time.time()
        bin_dag, bin_outs, blocks = unroll_and_extract(proj, sym_name, n, eb, allowed_hooks=hooks, domain=domain)
        return (f"{sym_name}_{n}", plan_key, time.time() - t0, blocks, bin_dag, bin_outs, descending)
    if kind == "topk":
        arch, sym_name, n, eb, k = spec
        proj, hooks = _G_PROJS[arch]
        t0 = time.time()
        bin_dag, _, blocks = unroll_and_extract(proj, sym_name, n, eb, is_topk=True, k=k, allowed_hooks=hooks)
        return (
            f"PASS [angr CT+DAG         ] {sym_name:24s} N={n:<4d} k={k}: {time.time() - t0:5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | {len(bin_dag.gates):5d} pure min/max gates"
        )
    return _run_ct_target(kind, spec)


def _simd_ct_targets(arch: str, extra_topk_kv: list[tuple] | None = None) -> list[tuple[str, tuple]]:
    p = f"ttsort_{arch}"
    items: list[tuple[str, tuple]] = [
        ("ct_sort", (arch, f"{p}_int128", 8, 16)),
        ("ct_sort", (arch, f"{p}_uint128", 8, 16)),
        ("ct_kv", (arch, f"{p}_kv_i32_u32", 16, 4, 4)),
        ("ct_kv", (arch, f"{p}_kv_u64_u64", 16, 8, 8)),
        ("ct_kv", (arch, f"{p}_kv_f64_u64", 16, 8, 8)),
        ("ct_topk_kv", (arch, f"{p}_topk_kv_i32_u32", 64, 8, 4, 4)),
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
            ])
        work.extend([
            ("topk", ("avx2", "ttsort_avx2_int32_topk", 1024, 4, 8)),
            ("topk", ("avx2", "ttsort_avx2_int32_topk", 256, 4, 8)),
            ("sort", ("avx2", "ttsort_avx2_int64_128", "ttsort_avx2_int64", 128, 8)),
            ("sort", ("avx2", "ttsort_avx2_int64_64", "ttsort_avx2_int64", 64, 8)),
            ("sort", ("avx2", "ttsort_avx2_int32_64", "ttsort_avx2_int32", 64, 4)),
            ("sort", ("avx2", "ttsort_avx2_int64_16", "ttsort_avx2_int64", 16, 8)),
            ("sort", ("avx2", "ttsort_avx2_int32_16", "ttsort_avx2_int32", 16, 4)),
            ("sort", ("avx2", "ttsort_avx2_int32_64", "ttsort_avx2_uint32", 64, 4, "uint_xor")),
            ("sort", ("avx2", "ttsort_avx2_int32_64", "ttsort_avx2_float32", 64, 4, "float")),
            ("sort", ("avx2", "ttsort_avx2_int64_64", "ttsort_avx2_uint64", 64, 8, "uint_xor")),
            ("sort", ("avx2", "ttsort_avx2_int64_64", "ttsort_avx2_float64", 64, 8, "float")),
            ("sort", ("avx2", "ttsort_avx2_int32_16", "ttsort_avx2_uint32_down", 16, 4, "uint_xor", True)),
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
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_uint32", 256, 4, "uint_xor")),
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_float32", 256, 4, "float")),
            ("sort", ("avx512", "ttsort_avx512_int64_64", "ttsort_avx512_uint64", 64, 8, "uint_xor")),
            ("sort", ("avx512", "ttsort_avx512_int64_128", "ttsort_avx512_uint64", 128, 8, "uint_native")),
            ("sort", ("avx512", "ttsort_avx512_int64_64", "ttsort_avx512_float64", 64, 8, "float")),
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_uint32_down", 256, 4, "uint_xor", True)),
            ("sort", ("avx512", "ttsort_avx512_int32_256", "ttsort_avx512_float32_down", 256, 4, "float", True)),
            ("sort", ("avx512", "ttsort_avx512_int64_64", "ttsort_avx512_float64_down", 64, 8, "float", True)),
            ("sort_z3", ("avx512", "ttsort_bitonic_32", "ttsort_avx512_int16", 32, 2, "sint", False)),
            ("sort_z3", ("avx512", "ttsort_bitonic_32", "ttsort_avx512_uint16", 32, 2, "uint_xor", False)),
        ])
        work.extend(_simd_ct_targets("avx512", [("ttsort_avx512_topk_kv_f32_u32", 64, 8, 4, 4)]))

    if want("neon", args.obj_neon):
        projs["neon"] = (angr.Project(args.obj_neon, auto_load_libs=False), set())
        if not args.fast:
            work.append(("sort", ("neon", "ttsort_neon_int32_1024", "ttsort_neon_int32", 1024, 4)))
        work.extend([
            ("sort", ("neon", "ttsort_neon_int32_512", "ttsort_neon_int32", 512, 4)),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_int32", 256, 4)),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_uint32", 256, 4, "uint_xor")),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_float32", 256, 4, "float")),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_uint32_down", 256, 4, "uint_xor", True)),
            ("sort", ("neon", "ttsort_neon_int32_256", "ttsort_neon_float32_down", 256, 4, "float", True)),
            ("sort", ("neon", "ttsort_neon_int64_128", "ttsort_neon_int64", 128, 8)),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_int64", 64, 8)),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_uint64", 64, 8, "uint_xor")),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_float64", 64, 8, "float")),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_uint64_down", 64, 8, "uint_xor", True)),
            ("sort", ("neon", "ttsort_neon_int64_64", "ttsort_neon_float64_down", 64, 8, "float", True)),
            ("sort_z3", ("neon", "ttsort_bitonic_16", "ttsort_neon_int16", 16, 2, "sint", False)),
            ("sort_z3", ("neon", "ttsort_bitonic_16", "ttsort_neon_uint16", 16, 2, "uint_xor", False)),
            ("sort_z3", ("neon", "ttsort_bitonic_32", "ttsort_neon_int16", 32, 2, "sint", False)),
            ("sort_z3", ("neon", "ttsort_bitonic_32", "ttsort_neon_uint16", 32, 2, "uint_xor", False)),
            ("topk", ("neon", "ttsort_neon_int32_topk", 256, 4, 8)),
            ("topk", ("neon", "ttsort_neon_int64_topk", 128, 8, 8)),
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
            ("ct_sort", ("portable", "ttsort_portable_int128", 8, 16)),
            ("ct_sort", ("portable", "ttsort_portable_uint128", 8, 16)),
            ("ct_kv", ("portable", "ttsort_portable_kv_i32_u32", 16, 4, 4)),
            ("ct_kv", ("portable", "ttsort_portable_kv_u64_u64", 16, 8, 8)),
            ("ct_topk_kv", ("portable", "ttsort_portable_topk_kv_i32_u32", 32, 8, 4, 4)),
            ("ct_argtopk", ("portable", "ttsort_portable_argtopk_i32", 32, 8, 4)),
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
    global _G_PROJS, _G_PLANS
    ap = argparse.ArgumentParser(description="Binary-to-Lean translation validator for ttsort")
    ap.add_argument("--arch", choices=("avx2", "avx512", "neon", "portable", "all"), default="all")
    ap.add_argument("--obj", default="build/ttsort_avx2.o")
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
    work.sort(key=lambda item: (-(item[1][3] if item[0] in ("sort", "sort_z3") else item[1][2]), 0 if item[0] == "sort" else 1))

    def handle_result(res) -> None:
        if isinstance(res, str):
            print(res, flush=True)
            return
        label, plan_key, dt_angr, blocks, bin_dag, bin_outs, descending = res
        plan_dag, plan_outs = lean_plans[plan_key]
        t_z3 = time.time()
        assert_z3_miter_lean(label, bin_dag, bin_outs, plan_dag, plan_outs, descending=descending)
        print(
            f"PASS [angr->Z3==Lean4     ] {label:28s}: {dt_angr + (time.time() - t_z3):5.2f}s | "
            f"{blocks:3d} blks | 0 forks | 0 sym-addrs | {len(bin_dag.gates):5d} gates == Lean4 (0-1 SAT miter)",
            flush=True,
        )

    _G_PROJS, _G_PLANS = projs, lean_plans
    workers = min(args.jobs, len(work))
    if workers > 1 and "fork" in multiprocessing.get_all_start_methods():
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            for res in pool.imap_unordered(_run_work_item, work):
                handle_result(res)
    else:
        for item in work:
            handle_result(_run_work_item(item))

    print(f"ALL BINARY-TO-LEAN VERIFICATION GATES PASSED ({len(work)} targets, arch={args.arch}) in {time.time() - t_all:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
