"""Unit tests for the A64InstructionTranslator per-instruction AArch64 lift.

The translator decodes real AArch64 instructions from a live workspace using
capstone's A64Disasm (deterministic, emulation-free) and lifts them into our
IR. These tests exercise operand conversion, mnemonic->IR mapping and the
block-building / edge-wiring logic with a scripted fake workspace + fake
disassembler so they are deterministic and always run (capstone-only dep).

Also includes real cross-compiled AArch64 binary end-to-end coverage, skipped
when the binary or capstone is absent.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

capstone = pytest.importorskip("capstone")

from viv_decomp.a64_translator import (A64InstructionTranslator,
                                       A64TranslatorError, _reg_name)
from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                            ReturnInstruction, SideEffect)
from dec_engine.dec_impl.ir.expression import Var, Const, MemRef, BinOp, OpType
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph


# ── fake operands mimicking capstone.arm64 operands ──

class FakeOper:
    def __init__(self, type, reg=None, imm=None, mem=None):
        self.type = type
        self.reg = reg
        self.imm = imm
        self.mem = mem


ARM64_OP_REG = 1
ARM64_OP_IMM = 2
ARM64_OP_MEM = 3


def make_reg_oper(regid):
    return FakeOper(ARM64_OP_REG, reg=regid)


def make_imm_oper(val):
    return FakeOper(ARM64_OP_IMM, imm=val)


def make_mem_oper(base, index=None, disp=0):
    return FakeOper(ARM64_OP_MEM, mem=type("M", (), {})())


# ── fake insn mimicking a capstone CsInsn ──

class FakeInsn:
    def __init__(self, mnemonic, operands, groups=(), size=4):
        self.mnemonic = mnemonic
        self.operands = operands
        self._groups = groups
        self.size = size
        self.va = 0

    @property
    def groups(self):
        return self._groups

    @property
    def op_count(self):
        return len(self.operands)


# ── fake workspace ──
class FakeVw:
    def __init__(self, code_blocks, arch="a64"):
        self._blocks = code_blocks
        self._mem = {}
        for (start, size, data) in code_blocks:
            self._mem[start] = data
        self.arch = arch

    def getMeta(self, key):
        return self.arch if key == "Architecture" else None

    def readMemory(self, va, size):
        for (start, size_b, data) in self._blocks:
            if start <= va < start + size_b:
                off = va - start
                return data[off:off + size]
        return b""

    def getFunctionBlocks(self, fva):
        return [(start, size, fva) for (start, size, _d) in self._blocks]

    def getName(self, va):
        return ""


class FakeDisasm:
    def __init__(self, decoded):
        self._decoded = {va: op for (va, op) in decoded}

    def disasm(self, data, va):
        return self._decoded[va]


def make_translator(vw, decoded_ops):
    tr = A64InstructionTranslator(vw, arch=vw.arch)

    def fake_disasm():
        return FakeDisasm(decoded_ops)
    tr._disasm = fake_disasm
    # replace _decode too
    def fake_decode(start, size):
        for (va, op) in decoded_ops:
            if start <= va < start + size:
                yield va, op
    tr._decode = fake_decode
    return tr


# ── tests ──

class TestRegName:
    def test_special_regs(self):
        assert _reg_name(2) == "fp"      # x29
        assert _reg_name(3) == "lr"      # x30
        assert _reg_name(5) == "sp"      # stack pointer
        assert _reg_name(16) == "pc"     # program counter

    def test_x_wide_regs(self):
        assert _reg_name(218) == "x0"
        assert _reg_name(218 + 28) == "x28"

    def test_w_narrow_regs(self):
        assert _reg_name(187) == "w0"
        assert _reg_name(187 + 5) == "w5"


class TestOperandConversion:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = A64InstructionTranslator(self.vw, arch="a64")

    def test_register_x(self):
        expr = self.tr._expr_for_oper(None, make_reg_oper(218))  # x0
        assert isinstance(expr, Var)
        assert expr.name == "x0"

    def test_register_w(self):
        expr = self.tr._expr_for_oper(None, make_reg_oper(187))  # w0
        assert isinstance(expr, Var)
        assert expr.name == "w0"

    def test_register_sp(self):
        expr = self.tr._expr_for_oper(None, make_reg_oper(5))
        assert isinstance(expr, Var)
        assert expr.name == "sp"

    def test_immediate(self):
        expr = self.tr._expr_for_oper(None, make_imm_oper(0x10))
        assert isinstance(expr, Const)
        assert expr.value == 0x10


class TestInstructionLift:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = A64InstructionTranslator(self.vw, arch="a64")
        # mem operand with base sp
        self.sp_mem = FakeOper(ARM64_OP_MEM,
                               mem=type("M", (), {"base": 5, "index": 0,
                                                  "disp": 12})())

    def test_call_bl(self):
        op = FakeInsn("bl", [make_imm_oper(0x10338)], groups=(2, 1, 7))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Call)
        assert isinstance(ir.callee, Const)
        assert ir.callee.value == 0x10338

    def test_return_ret(self):
        op = FakeInsn("ret", [], groups=(3,))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_br_lr_is_return(self):
        # br x30 (lr) is the other return idiom
        op = FakeInsn("br", [make_reg_oper(3)], groups=(1,))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_br_other_side_effect(self):
        # br x16 (indirect jump) stays a side-effect
        op = FakeInsn("br", [make_reg_oper(16)], groups=(1,))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)

    def test_mov_imm(self):
        op = FakeInsn("mov", [make_reg_oper(187), make_imm_oper(4)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, Const)

    def test_mov_reg_reg(self):
        op = FakeInsn("mov", [make_reg_oper(218), make_reg_oper(3)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, Var)

    def test_add_arithmetic(self):
        op = FakeInsn("add", [make_reg_oper(218), make_reg_oper(218),
                              make_imm_oper(0x828)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, BinOp)
        assert ir.source.op == OpType.ADD

    def test_sub_arithmetic(self):
        op = FakeInsn("sub", [make_reg_oper(5), make_reg_oper(5),
                              make_imm_oper(0x10)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert ir.source.op == OpType.SUB

    def test_ldr_mem(self):
        op = FakeInsn("ldr", [make_reg_oper(187), self.sp_mem])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, MemRef)

    def test_str_mem(self):
        op = FakeInsn("str", [make_reg_oper(187), self.sp_mem])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.destination, MemRef)

    def test_cmp_side_effect(self):
        op = FakeInsn("cmp", [make_reg_oper(218), make_reg_oper(5)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)

    def test_branch_side_effect_preserved(self):
        # conditional/indirect branches stay visible (edges wired separately)
        op = FakeInsn("b.eq", [make_imm_oper(0x1070c)], groups=(1, 7))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)

    def test_unknown_kept_visible(self):
        op = FakeInsn("foo", [make_reg_oper(218)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)


class TestBlockBuilding:
    def _build(self, decoded_ops):
        code = b"\x00" * max((va + 4 for (va, _o) in decoded_ops), default=4)
        vw = FakeVw([(0x1000, len(code), code)])
        return make_translator(vw, decoded_ops)

    def test_entry_has_instructions(self):
        ops = [
            (0x1000, FakeInsn("mov", [make_reg_oper(218), make_imm_oper(0)])),
            (0x1004, FakeInsn("ret", [], groups=(3,))),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000, name="f")
        assert g.entry_block.addr == 0x1000
        assert len(g.blocks[0x1000].instructions) >= 1

    def test_call_terminates_block(self):
        # bl terminates; next address starts a new block; landing exists
        ops = [
            (0x1000, FakeInsn("bl", [make_imm_oper(0x1020)], groups=(2, 1, 7))),
            (0x1004, FakeInsn("ret", [], groups=(3,))),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        assert 0x1020 in g.blocks          # call target landing block
        assert 0x1004 in g.blocks          # after-call fallthrough block
        assert any(b.addr == 0x1020 for b in g.blocks[0x1000].successors)

    def test_branch_target_landing(self):
        # b.eq with absolute target 0x1030 adds a landing block + edge
        ops = [
            (0x1000, FakeInsn("b.eq", [make_imm_oper(0x1030)], groups=(1, 7))),
            (0x1004, FakeInsn("ret", [], groups=(3,))),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        assert 0x1030 in g.blocks
        assert any(b.addr == 0x1030 for b in g.blocks[0x1000].successors)


# ── real cross-compiled AArch64 binary end-to-end ──
A64_BIN = "/tmp/a64test_dyn"


@pytest.mark.skipif(
    not os.path.exists(A64_BIN), reason="no cross-compiled AArch64 ELF"
)
class TestRealA64PerInstructionLift:
    """Real AArch64 function must lift to multi-block per-instruction IR."""

    def _load_vw(self):
        import vivisect
        vw = vivisect.VivWorkspace()
        vw.loadFromFile(A64_BIN)
        try:
            vw.analyze()
        except Exception:
            pass
        return vw

    def test_workspace_builder_produces_multi_instruction_graph(self):
        from viv_decomp.workspace_builder import WorkspaceGraphBuilder

        vw = self._load_vw()
        funcs = sorted(vw.getFunctions())
        assert funcs, "no AArch64 functions detected"
        builder = WorkspaceGraphBuilder("<ws>", arch="a64")
        builder.set_workspace(vw)
        results = []
        for fva in funcs[:10]:
            try:
                graph = builder.get_graph(fva)
            except Exception:
                continue
            n_instr = sum(len(b.instructions) for b in graph.blocks.values())
            results.append((fva, len(graph.blocks), n_instr))
        # At least one function must yield real per-instruction IR (>= a few
        # instructions across blocks), not a single code-block skeleton.
        assert any(n_instr >= 3 for (_f, _b, n_instr) in results), \
            f"no AArch64 function produced per-instruction IR: {results}"

    def test_decompile_a64_function_end_to_end(self):
        from viv_decomp.decompiler import VivisectDecompiler

        vw = self._load_vw()
        funcs = [f for f in sorted(vw.getFunctions())
                 if "main" in (vw.getName(f) or "").lower() or
                 "helper" in (vw.getName(f) or "").lower()]
        assert funcs, "no main/helper AArch64 function"
        d = VivisectDecompiler.from_workspace(vw)
        out = d.decompile_address(funcs[0])
        assert out.success is True
        assert out.error is None
        assert "{" in out.text
