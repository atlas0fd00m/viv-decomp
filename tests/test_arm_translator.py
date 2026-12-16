"""Unit tests for the ArmInstructionTranslator per-instruction ARM lift.

The translator decodes real ARM instructions from a live workspace using
envi's ArmDisasm (deterministic, emulation-free) and lifts them into our IR.
These tests exercise operand conversion, mnemonic->IR mapping and the
block-building / edge-wiring logic with a scripted fake workspace + fake
disassembler so they are deterministic and always run.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from viv_decomp.arm_translator import ArmInstructionTranslator
from dec_engine.dec_impl.ir.effects import Assignment, Call, ReturnInstruction, SideEffect
from dec_engine.dec_impl.ir.expression import Var, Const, MemRef, BinOp, OpType
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph


# ── fake operand objects mimicking envi.archs.arm operands ──

class FakeOper:
    cname = ""
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def make_reg_oper(idx):
    return FakeOper(cname="ArmRegOper", reg=idx, val=None)


def make_imm_offset(offset, base_reg=None):
    return FakeOper(cname="ArmImmOffsetOper", base_reg=base_reg, offset=offset,
                    pubwl=0)


def make_imm(val):
    return FakeOper(cname="ArmImmOper", val=val, shtype=0, shval=0, size=1)


def make_pc_offset(val, va):
    return FakeOper(cname="ArmPcOffsetOper", val=val, va=va)


def make_reg_list(val):
    return FakeOper(cname="ArmRegListOper", val=val, oflags=0)


# ── fake opcode ──

class FakeOp:
    def __init__(self, mnem, opers, isReturn=False, branches=None):
        self.mnem = mnem
        self.opers = opers
        self._isReturn = isReturn
        self._branches = branches or []
        self.size = 4
        self.va = 0

    def isReturn(self):
        return self._isReturn

    def getBranches(self):
        return self._branches


# ── fake workspace: returns code bytes for a function ──
class FakeVw:
    def __init__(self, code_blocks, arch="arm"):
        # code_blocks: list of (start, size) with code bytes
        self._blocks = code_blocks
        self._mem = {}
        for (start, size, data) in code_blocks:
            self._mem[start] = data
        self.arch = arch

    def getMeta(self, key):
        return self.arch if key == "Architecture" else None

    def readMemory(self, va, size):
        # find block containing va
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
        # decoded: list of (va, op) in address order
        self._decoded = {va: op for (va, op) in decoded}

    def disasm(self, data, offset, va):
        return self._decoded[va]


# ── helper to build a translator with fake decoder ──
def make_translator(vw, decoded_ops):
    tr = ArmInstructionTranslator(vw, arch=vw.arch)

    original_disasm = tr._disasm

    def fake_disasm():
        return FakeDisasm(decoded_ops)

    tr._disasm = fake_disasm
    return tr


# ── tests ──

class TestOperandConversion:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = ArmInstructionTranslator(self.vw, arch="arm")

    def test_register_operand(self):
        expr = self.tr._expr_for_oper(make_reg_oper(3), 0x1000)
        assert isinstance(expr, Var)
        assert expr.name == "r3"

    def test_immediate_operand(self):
        expr = self.tr._expr_for_oper(make_imm(0x10), 0x1000)
        assert isinstance(expr, Const)
        assert expr.value == 0x10

    def test_imm_offset_memref(self):
        expr = self.tr._expr_for_oper(make_imm_offset(0x8, base_reg=13), 0x1000)
        assert isinstance(expr, MemRef)
        assert isinstance(expr.base, Var) and expr.base.name == "sp"

    def test_reg_list(self):
        expr = self.tr._expr_for_oper(make_reg_list(0x4008), 0x1000)
        assert isinstance(expr, Const)


class TestInstructionLift:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = ArmInstructionTranslator(self.vw, arch="arm")

    def test_call_bl_targets_proc(self):
        op = FakeOp("bl", [make_pc_offset(0x7c, 0x102bc)],
                    branches=[(0x1004, 0x10), (0x10338, 0x1)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Call)
        assert isinstance(ir.callee, Const)
        assert ir.callee.value == 0x10338

    def test_return_pop(self):
        op = FakeOp("pop", [make_reg_list(0x8008)], isReturn=True)
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_mov_pc_lr_is_return(self):
        # `mov pc, lr` is the canonical ARM return idiom: writing to PC (r15)
        # is control flow, not a data move. Must lift to a Return, not pc = lr.
        op = FakeOp("mov", [make_reg_oper(15), make_reg_oper(14)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_movs_pc_lr_is_return(self):
        op = FakeOp("movs", [make_reg_oper(15), make_reg_oper(14)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_mov_r0_lr_still_assignment(self):
        # A normal move that does NOT write PC remains a data assignment.
        op = FakeOp("mov", [make_reg_oper(0), make_reg_oper(14)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)

    def test_load_ldr(self):
        op = FakeOp("ldr", [make_reg_oper(1), make_imm_offset(0x10, base_reg=13)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, MemRef)

    def test_store_str(self):
        op = FakeOp("str", [make_imm_offset(0x10, base_reg=13), make_reg_oper(1)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.destination, MemRef)

    def test_mov_arithmetic(self):
        op = FakeOp("mov", [make_reg_oper(3), make_imm(0x10)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, Const)

    def test_add_arithmetic(self):
        op = FakeOp("add", [make_reg_oper(0), make_reg_oper(0), make_imm(4)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, BinOp)
        assert ir.source.op == OpType.ADD

    def test_unknown_kept_visible(self):
        op = FakeOp("foo", [make_reg_oper(0)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)


class TestBlockBuilding:
    def _build(self, decoded_ops):
        """decoded_ops: list of (va, FakeOp) for one function."""
        code = b"\x00" * max((va + 4 for (va, _o) in decoded_ops), default=4)
        vw = FakeVw([(0x1000, len(code), code)])
        tr = ArmInstructionTranslator(vw, arch="arm")

        def fake_disasm():
            return FakeDisasm(decoded_ops)
        tr._disasm = fake_disasm

        # replace vw._decode to use our mapping
        def fake_decode(start, size):
            for (va, op) in decoded_ops:
                if start <= va < start + size:
                    yield va, op
        tr._decode = fake_decode
        return tr

    def test_two_block_terminated_by_call(self):
        # push; bl <target>; pop  with bl PROC target 0x1010
        ops = [
            (0x1000, FakeOp("push", [make_reg_list(0x4008)])),
            (0x1004, FakeOp("bl", [make_pc_offset(0x10, 0x1010)],
                            branches=[(0x1008, 0x10), (0x1010, 0x1)])),
            (0x1008, FakeOp("pop", [make_reg_list(0x8008)], isReturn=True)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000, name="f")
        assert g.entry_block.addr == 0x1000
        # entry + landing (call target) must exist
        assert 0x1010 in g.blocks
        # entry has 2 instr (push, bl)
        assert len(g.blocks[0x1000].instructions) == 2
        # edge entry -> landing exists
        assert any(b.addr == 0x1010 for b in g.blocks[0x1000].successors)

    def test_all_blocks_wired_at_entry(self):
        ops = [
            (0x1000, FakeOp("bl", [make_pc_offset(0x10, 0x1020)],
                            branches=[(0x1004, 0x10), (0x1020, 0x1)])),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        # bl terminates -> next instr starts a block; landing exists
        assert 0x1004 in g.blocks
        assert 0x1020 in g.blocks
        assert any(b.addr == 0x1020 for b in g.blocks[0x1000].successors)


# ── real cross-compiled ARM binary end-to-end ──
ARM_BIN = "/tmp/armtest_dyn"


@pytest.mark.skipif(
    not os.path.exists(ARM_BIN), reason="no cross-compiled ARM ELF"
)
class TestRealArmPerInstructionLift:
    """Real ARM function must lift to multi-block per-instruction IR."""

    def _load_vw(self):
        import vivisect
        vw = vivisect.VivWorkspace()
        vw.loadFromFile(ARM_BIN)
        try:
            vw.analyze()
        except Exception:
            pass
        return vw

    def test_workspace_builder_produces_multi_instruction_graph(self):
        from viv_decomp.workspace_builder import WorkspaceGraphBuilder

        vw = self._load_vw()
        funcs = sorted(vw.getFunctions())
        assert funcs, "no ARM functions detected"
        builder = WorkspaceGraphBuilder("<ws>", arch="arm")
        builder.set_workspace(vw)
        results = []
        for fva in funcs[:8]:
            try:
                graph = builder.get_graph(fva)
            except Exception:
                continue
            n_instr = sum(len(b.instructions) for b in graph.blocks.values())
            results.append((fva, len(graph.blocks), n_instr))
        # At least one function must yield real per-instruction IR (>= a few
        # instructions across blocks), not a single code-block skeleton.
        assert any(n_instr >= 3 for (_f, _b, n_instr) in results), \
            f"no ARM function produced per-instruction IR: {results}"

    def test_decompile_arm_function_end_to_end(self):
        from viv_decomp.decompiler import VivisectDecompiler

        vw = self._load_vw()
        funcs = sorted(vw.getFunctions())
        d = VivisectDecompiler.from_workspace(vw)
        out = d.decompile_address(funcs[0])
        assert out.success is True
        assert out.error is None
        assert "{" in out.text
