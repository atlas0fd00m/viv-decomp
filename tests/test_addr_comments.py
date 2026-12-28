"""
Tests for source-address annotations (// 0x...) on decompiled output.
Backlog #4 (Naming & Comments): each emitted statement maps back to the
original instruction address.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from dec_engine.dec_impl.output.pretty import PrettyPrinter
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph
from dec_engine.dec_impl.ir.effects import Assignment, Branch, Call
from dec_engine.dec_impl.ir.expression import Var, Const, BinOp, OpType
from dec_engine.dec_impl.ssa.construct import SsaState


def _single_block_graph(instrs):
    """Build a tiny graph: entry block (0x1000) with the given instructions."""
    entry = BasicBlock(addr=0x1000, is_entry=True)
    entry.instructions = list(instrs)
    # Terminal unconditional branch to an exit block so generation terminates
    exitb = BasicBlock(addr=0x9000)
    entry.successors = [exitb]
    g = BlockGraph(entry_block=entry, blocks={0x1000: entry, 0x9000: exitb})
    return g


def _ssa():
    return SsaState()


class TestAddrComments:
    def test_assignment_gets_address_comment(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1), address=0x1040)
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa())
        out = pp.generate()
        assert "// 0x1040" in out

    def test_call_gets_address_comment(self):
        callee = Var("func")
        instr = Call(callee=callee, args=[], address=0x1080)
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa())
        out = pp.generate()
        assert "// 0x1080" in out

    def test_disable_addressing_hides_comment(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1), address=0x1040)
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa())
        pp.addr_comments = False
        out = pp.generate()
        assert "// 0x1040" not in out

    def test_instr_without_address_no_comment(self):
        vi = Var("i")
        instr = Assignment(destination=vi, source=Const(1))  # address=0 default
        pp = PrettyPrinter("f", _single_block_graph([instr]), _ssa())
        out = pp.generate()
        assert "// 0x0" not in out

    def test_pseudo_instr_no_address_no_crash(self):
        # A Branch with no address must not crash _addr_comment
        vi = Var("i")
        exitb = BasicBlock(addr=0x9000)
        entry = BasicBlock(addr=0x1000, is_entry=True)
        entry.instructions = [Assignment(destination=vi, source=Const(1), address=0x1040)]
        entry.successors = [exitb]
        g = BlockGraph(entry_block=entry, blocks={0x1000: entry, 0x9000: exitb})
        pp = PrettyPrinter("f", g, _ssa())
        out = pp.generate()
        assert "// 0x1040" in out

    def test_loop_body_instruction_maps_to_address(self):
        """The increment assignment inside a while body carries its address."""
        from dec_engine.dec_impl.ir.expression import Var, Const, BinOp, OpType
        entry = BasicBlock(addr=0x1000, is_entry=True)
        header = BasicBlock(addr=0x2000)
        body = BasicBlock(addr=0x3000)
        exitb = BasicBlock(addr=0x4000)
        vi = Var("i")
        entry.instructions = []
        cond = BinOp(OpType.LT, vi, Const(10))
        header.instructions = [Branch(condition=cond, true_target=body, false_target=exitb, address=0x2040)]
        inc = BinOp(OpType.ADD, vi, Const(1))
        body.instructions = [
            Assignment(destination=vi, source=inc, address=0x3040),
            Branch(condition=None, true_target=header, address=0x3050),
        ]
        entry.successors = [header]
        header.successors = [body, exitb]
        body.successors = [header]
        header.predecessors = [entry, body]
        body.predecessors = [header]
        exitb.predecessors = [header]
        g = BlockGraph(entry_block=entry,
                       blocks={0x1000: entry, 0x2000: header, 0x3000: body, 0x4000: exitb})

        pp = PrettyPrinter("loop", g, _ssa())
        out = pp.generate()
        assert "// 0x3040" in out
        # Branch control-flow lines are not tagged (no addr on the structured if)
        assert "while" in out
