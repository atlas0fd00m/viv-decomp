"""
Tests for original-assembly mnemonic annotations (// 0x...: mnemonic) on
decompiled output. Backlog #4 (Naming & Comments): each emitted statement maps
back to the original machine instruction mnemonic it came from.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from dec_engine.dec_impl.output.pretty import PrettyPrinter
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph
from dec_engine.dec_impl.ir.effects import Assignment, Call
from dec_engine.dec_impl.ir.expression import Var, Const
from dec_engine.dec_impl.ssa.construct import SsaState


class _FakeVw:
    """Minimal live-workspace stand-in exposing parseOpcode mnemonic resolution."""

    def __init__(self, table):
        self._table = table  # addr -> mnemonic str

    def parseOpcode(self, addr):
        class _Op:
            pass
        op = _Op()
        op.mnem = self._table.get(addr, "")
        return op


def _single_block_graph(instrs):
    entry = BasicBlock(addr=0x1000, is_entry=True)
    entry.instructions = list(instrs)
    exitb = BasicBlock(addr=0x9000)
    entry.successors = [exitb]
    g = BlockGraph(entry_block=entry, blocks={0x1000: entry, 0x9000: exitb})
    return g


def _ssa():
    return SsaState()


class TestAsmComments:
    def test_assignment_gets_mnemonic_comment(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1), address=0x1040)
        vw = _FakeVw({0x1040: "movl"})
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa(), workspace=vw)
        out = pp.generate()
        assert "// 0x1040: movl" in out

    def test_call_gets_mnemonic_comment(self):
        callee = Var("func")
        instr = Call(callee=callee, args=[], address=0x1080)
        vw = _FakeVw({0x1080: "call"})
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa(), workspace=vw)
        out = pp.generate()
        assert "// 0x1080: call" in out

    def test_no_workspace_omits_mnemonic_but_keeps_address(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1), address=0x1040)
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa())
        out = pp.generate()
        assert "// 0x1040" in out
        assert ": movl" not in out

    def test_unknown_address_omits_mnemonic(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1), address=0x1040)
        vw = _FakeVw({})  # nothing maps -> mnem ""
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa(), workspace=vw)
        out = pp.generate()
        assert "// 0x1040" in out
        assert ": " not in out.split("// 0x1040")[1]

    def test_parse_opcode_raise_is_ignored(self):
        class _RaisesVw:
            def parseOpcode(self, addr):
                raise Exception("boom")
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1), address=0x1040)
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa(),
                           workspace=_RaisesVw())
        out = pp.generate()
        assert "// 0x1040" in out  # address still present, no crash

    def test_asm_comments_disabled_omits_mnemonic(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1), address=0x1040)
        vw = _FakeVw({0x1040: "movl"})
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa(), workspace=vw)
        pp.asm_comments = False
        out = pp.generate()
        assert "// 0x1040" in out
        assert ": movl" not in out

    def test_instr_without_address_no_comment(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1))  # address=0
        vw = _FakeVw({0x0: "movl"})
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa(), workspace=vw)
        out = pp.generate()
        assert "// 0x0" not in out
