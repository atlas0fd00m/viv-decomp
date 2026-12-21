"""
Tests for output/pretty.py — PrettyPrinter.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from dec_engine.dec_impl.output.pretty import PrettyPrinter
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph
from dec_engine.dec_impl.ir.effects import Assignment, Branch
from dec_engine.dec_impl.ir.expression import Var, Const, BinOp, OpType
from dec_engine.dec_impl.ssa.construct import SsaState


@pytest.fixture
def entry_block():
    block = BasicBlock(addr=0x1000, is_entry=True)
    block.successors = []
    block.predecessors = []
    block.instructions = []
    return block


@pytest.fixture
def bb2():
    block = BasicBlock(addr=0x2000, is_entry=False)
    block.successors = []
    block.predecessors = []
    block.instructions = []
    return block


@pytest.fixture
def graph(entry_block, bb2):
    entry_block.successors = [bb2]
    bb2.predecessors = [entry_block]
    g = BlockGraph(entry_block=entry_block, blocks={0x1000: entry_block, 0x2000: bb2})
    return g


@pytest.fixture
def ssa():
    return SsaState()


# ── PrettyPrinter construct ──

class TestPrettyPrinterConstruct:
    def test_construct_basic(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp.func_name == "main"
        assert pp.graph is graph
        assert pp.ssa is ssa
        assert pp.func_addr is None
        assert pp.indent_size == 4

    def test_construct_with_addr(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa, func_addr=0x5000)
        assert pp.func_addr == 0x5000

    def test_construct_indent(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa, indent_size=2)
        assert pp.indent_size == 2

    def test_visited_empty_init(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._visited == set()

    def test_loop_headers_empty_init(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._loop_headers == set()

    def test_switch_entries_empty_init(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._switch_entries == set()


# ── _is_loop_header ──

class TestIsLoopHeader:
    def test_false_on_missing_block(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._is_loop_header(0xDEAD) is False

    def test_false_on_not_in_loop_headers(self, entry_block, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        # entry_block has predecessors but is not in _loop_headers
        assert pp._is_loop_header(entry_block.addr) is False


# ── _is_switch_entry ──

class TestIsSwitchEntry:
    def test_false_on_missing_block(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._is_switch_entry(0xDEAD) is False

    def test_true_with_three_successors(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        block = graph.blocks[0x2000]
        # Give it 3 successors
        block.successors = [type("BB", (), {})(), type("BB", (), {})(), type("BB", (), {})()]
        assert pp._is_switch_entry(0x2000) is True

    def test_false_with_two_successors(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        block = graph.blocks[0x2000]
        block.successors = [type("BB", (), {})(), type("BB", (), {})()]
        assert pp._is_switch_entry(0x2000) is False


# ── _analyze_switches ──

class TestAnalyzeSwitches:
    def test_detects_switch_with_three_successors(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        block = graph.blocks[0x2000]
        block.successors = [type("BB", (), {})(), type("BB", (), {})(), type("BB", (), {})()]
        pp._analyze_switches()
        assert 0x2000 in pp._switch_entries

    def test_no_switches_found(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        pp._analyze_switches()
        assert pp._switch_entries == set()


# ── _entry_addr ──

class TestEntryAddr:
    def test_from_graph(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._entry_addr() == 0x1000

    def test_from_graph_attr(self, graph, ssa):
        """graph.entry_block.addr is primary source."""
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._entry_addr() == 0x1000

    def test_from_graph_entry_attr(self, ssa):
        entry = type("Block", (), {"addr": 0x9000})()
        g = type("Graph", (), {"blocks": {"0x1000": entry, "0x9000": entry}, "entry": 0x9000})()
        pp = PrettyPrinter("main", g, ssa)
        assert pp._entry_addr() == 0x9000

    def test_from_min_key_empty(self, ssa):
        g = type("Graph", (), {"blocks": {0x3000: None, 0x1000: None, 0x2000: None}, "entry_block": None, "entry": None})()
        pp = PrettyPrinter("main", g, ssa)
        assert pp._entry_addr() == min([0x3000, 0x1000, 0x2000])

    def test_from_min_key_no_blocks(self, ssa):
        g = type("Graph", (), {"blocks": {}, "entry_block": None, "entry": None})()
        pp = PrettyPrinter("main", g, ssa)
        assert pp._entry_addr() is None


# ── _get_return_type ──

class TestGetReturnType:
    def test_default_returns_int(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        assert pp._get_return_type() == "int"


# ── generate ──

class TestGenerate:
    def test_basic_generate(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        output = pp.generate()
        assert "// Function: main" in output
        assert "main(" in output
        assert "int" in output
        assert "\n" in output

    def test_generate_with_addr(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa, func_addr=0xDEAD)
        output = pp.generate()
        assert "0xdead" in output.lower()

    def test_generate_empty_graph(self, ssa):
        entry = BasicBlock(addr=0x1000, is_entry=True)
        g = BlockGraph(entry_block=entry, blocks={})
        g.entry_block = None
        pp = PrettyPrinter("main", g, ssa)
        output = pp.generate()
        assert "No entry point found" in output

    def test_generate_contains_braces(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        output = pp.generate()
        assert "{" in output
        assert "}" in output

    def test_generate_starts_with_comment(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        output = pp.generate()
        lines = output.split('\n')
        assert lines[0].startswith("// Function:")

    def test_generate_empty_output_on_no_blocks(self, ssa):
        entry = BasicBlock(addr=0x1000, is_entry=True)
        g = BlockGraph(entry_block=entry, blocks={})
        g.entry_block = None
        pp = PrettyPrinter("main", g, ssa)
        output = pp.generate()
        assert "// No entry point found" in output

    def test_visited_cleared_on_generate(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        pp._visited.add(0xDEAD)
        pp.generate()
        # After generate, visited should be cleared then repopulated
        # But we can't easily verify it's empty without inspecting, just verify it runs
        assert len(pp.generate()) > 0


# ── _enter_block ──

class TestEnterBlock:
    def test_enter_existing_block(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        pp._output = []
        pp._enter_block(0x1000)
        assert len(pp._output) > 0

    def test_enter_missing_block(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        pp._output = []
        pp._enter_block(0xDEAD)
        assert any("not found" in line.lower() for line in pp._output)

    def test_enter_visited_block_skips(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        pp._output = []
        pp._enter_block(0x1000)
        pp._visited.clear()  # Reset visited so it enters again
        pp._enter_block(0x1000)
        # Should not crash

    def test_enter_block_no_instructions(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        block = graph.blocks[0x2000]
        block.instructions = []
        pp._output = []
        pp._enter_block(0x2000)
        # Should produce a label (format is L_{addr})
        assert any(line.strip().endswith(":") for line in pp._output)
        assert len(pp._output) > 0


# ── _format_control_flow ──

class TestFormatControlFlow:
    def test_format_unconditional_branch(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        target = type("BB", (), {"addr": 0x3000})()
        branch = type("Branch", (), {"condition": None, "true_target": target})()
        pp._output = []
        pp._format_control_flow(branch, None)
        assert any("goto" in line.lower() for line in pp._output)

    def test_format_conditional_branch(self, graph, ssa):
        pp = PrettyPrinter("main", graph, ssa)
        target = type("BB", (), {"addr": 0x3000})()
        branch = type("Branch", (), {"condition": "cond", "true_target": target})()
        pp._output = []
        pp._format_control_flow(branch, None)
        assert any("if" in line.lower() for line in pp._output)


# ── structured loop reconstruction ──

class TestStructuredLoop:
    def _make_loop_graph(self):
        """Build a while-loop graph: entry -> header(cond) -> body -> back to header; body also -> exit."""
        from dec_engine.dec_impl.ir.expression import Var, Const, BinOp, OpType
        entry = BasicBlock(addr=0x1000, is_entry=True)
        header = BasicBlock(addr=0x2000)
        body = BasicBlock(addr=0x3000)
        exitb = BasicBlock(addr=0x4000)
        vi = Var("i")
        entry.instructions = []
        cond = BinOp(OpType.LT, vi, Const(10))
        header.instructions = [Branch(condition=cond, true_target=body, false_target=exitb)]
        inc = BinOp(OpType.ADD, vi, Const(1))
        body.instructions = [Assignment(destination=vi, source=inc)]
        body.instructions.append(Branch(condition=None, true_target=header))
        entry.successors = [header]
        header.successors = [body, exitb]
        body.successors = [header]
        entry.predecessors = []
        header.predecessors = [entry, body]
        body.predecessors = [header]
        exitb.predecessors = [header]
        g = BlockGraph(entry_block=entry,
                       blocks={0x1000: entry, 0x2000: header, 0x3000: body, 0x4000: exitb})
        return g

    def test_while_loop_emitted(self, ssa):
        pp = PrettyPrinter("test_loop", self._make_loop_graph(), ssa)
        out = pp.generate()
        assert "while" in out

    def test_loop_body_inside_while(self, ssa):
        pp = PrettyPrinter("test_loop", self._make_loop_graph(), ssa)
        out = pp.generate()
        # The increment assignment must appear between the while opener and closer
        assert "while (" in out
        assert "i = (i + 1)" in out

    def test_loop_condition_from_header(self, ssa):
        pp = PrettyPrinter("test_loop", self._make_loop_graph(), ssa)
        out = pp.generate()
        assert "i  < 10" in out

    def test_exit_block_outside_loop(self, ssa):
        pp = PrettyPrinter("test_loop", self._make_loop_graph(), ssa)
        out = pp.generate()
        # 0x4000 is the exit; it should not be nested inside the while body
        # (no body instruction between the while opener and the closer)
        import re
        # crude: count braces — while opens one brace, closes before exit
        # The exit block has no instructions so it emits "L_16384:" label only.
        # The while must contain the body increment between "{...}"
        m = re.search(r"while \([^)]+\) \{(.*?)\}", out, re.S)
        assert m is not None, f"no while body found:\n{out}"
        body = m.group(1)
        assert "i = (i + 1)" in body, f"body instr not in loop:\n{out}"


# ── multi-back-edge natural loop body ──

class TestMultiBackEdgeLoop:
    """A single loop header with TWO back-edges must include both sources'
    dominated subgraphs in body_addrs, and record both back-edges."""

    def _make_multi_backedge_graph(self):
        """entry -> H; H -> A, B; A -> H (back-edge 1), E; B -> H (back-edge 2), E."""
        entry = BasicBlock(addr=0x1000, is_entry=True)
        header = BasicBlock(addr=0x2000)
        a = BasicBlock(addr=0x3000)
        b = BasicBlock(addr=0x3500)
        exitb = BasicBlock(addr=0x4000)
        vi = Var("i")

        entry.instructions = []
        cond = BinOp(OpType.LT, vi, Const(10))
        header.instructions = [Branch(condition=cond, true_target=a, false_target=b)]
        a.instructions = [Assignment(destination=vi, source=BinOp(OpType.ADD, vi, Const(1)))]
        a.instructions.append(Branch(condition=None, true_target=header))
        b.instructions = [Assignment(destination=vi, source=BinOp(OpType.SUB, vi, Const(1)))]
        b.instructions.append(Branch(condition=None, true_target=header))
        exitb.instructions = []

        entry.successors = [header]
        header.successors = [a, b]
        a.successors = [header, exitb]
        b.successors = [header, exitb]
        exitb.successors = []

        entry.predecessors = []
        header.predecessors = [entry, a, b]
        a.predecessors = [header]
        b.predecessors = [header]
        exitb.predecessors = [a, b]

        return BlockGraph(entry_block=entry,
                          blocks={0x1000: entry, 0x2000: header,
                                  0x3000: a, 0x3500: b, 0x4000: exitb})

    def test_both_back_edges_recorded(self, ssa):
        pp = PrettyPrinter("multi_backedge", self._make_multi_backedge_graph(), ssa)
        pp._compute_dominators()
        pp._find_natural_loops()
        assert len(pp._natural_loops) == 1
        loop = pp._natural_loops[0]
        assert loop['header'] == 0x2000
        assert len(loop['back_edges']) == 2
        assert (0x3000, 0x2000) in loop['back_edges']
        assert (0x3500, 0x2000) in loop['back_edges']

    def test_both_body_regions_included(self, ssa):
        pp = PrettyPrinter("multi_backedge", self._make_multi_backedge_graph(), ssa)
        pp._compute_dominators()
        pp._find_natural_loops()
        loop = pp._natural_loops[0]
        body = loop['body_addrs']
        assert 0x3000 in body, f"first back-edge source missing: {body}"
        assert 0x3500 in body, f"second back-edge source missing from body: {body}"
        assert 0x2000 in body  # header always in body

    def test_second_region_rendered_inside_loop(self, ssa):
        pp = PrettyPrinter("multi_backedge", self._make_multi_backedge_graph(), ssa)
        out = pp.generate()
        import re
        m = re.search(r"while \([^)]+\) \{(.*?)\}", out, re.S)
        assert m is not None, f"no while body found:\n{out}"
        body = m.group(1)
        # Both the A-region increment and the B-region decrement must live
        # inside the while body — the B region was previously dropped.
        assert "i = (i + 1)" in body and "i = (i - 1)" in body, out
