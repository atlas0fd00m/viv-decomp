"""Multi-architecture support tests.

Validates that the decompiler pipeline handles non-x86 architectures:

1. ARM/aarch64 register names flow through the full SSA → type-inference →
   pretty-print pipeline as ordinary IR Vars (the IR is arch-agnostic).
2. The arch selector returns *no* symbolik context for architectures that
   Vivisect does not bundle (arm/aarch64 here), so the workspace builder
   correctly falls back to the structural CFG path instead of silently
   instantiating a mismatched (amd64) context.
3. When a real cross-compiled ARM binary is present, decompile a function
   from its workspace end-to-end (structural path).

The IR pipeline test is deterministic and always runs; the real-binary test
is skipped when the cross-compiled ARM ELF is unavailable.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest
from dec_engine.dec_impl.ir.expression import Var, Const, MemRef, BinOp, OpType
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph
from dec_engine.dec_impl.ir.effects import Assignment, Call
from dec_engine.dec_impl.ssa.construct import SsaTransform, SsaState
from dec_engine.dec_impl.type_inference.analyze import TypeAnalyzer
from dec_engine.dec_impl.output.pretty import PrettyPrinter
from dec_engine.dec_impl.structuring import collapse_unconditional_jumps
from dec_engine.dec_impl.arch.selector import ArchSelector, symbolik_context_for_arch


def _run_pipeline(blocks, name):
    """Run the full decompile pipeline (collapse → SSA → types → pretty)."""
    graph = BlockGraph(entry_block=blocks[0],
                       blocks={b.addr: b for b in blocks}, name=name)
    graph = collapse_unconditional_jumps(graph)
    ssa = SsaTransform(graph)
    graph = ssa.analyze_graph()
    TypeAnalyzer().analyze_graph(graph)
    pp = PrettyPrinter(func_name=name, graph=graph, ssa=SsaState(),
                       workspace=None)
    return pp.generate()


def _make_arm_graph():
    """ARM Thumb/ARM function with AAPCS register names (r0-r3, sp, lr)."""
    b1 = BasicBlock(addr=0x1000, is_entry=True, label="L_1000")
    b2 = BasicBlock(addr=0x1010, label="L_1010")
    b1.successors = [b2]
    b2.predecessors = [b1]
    # sp -= 8  ; r1 = r0 ; str lr,[sp,#0] ; blx r0(function pointer)
    b1.instructions = [
        Assignment(destination=Var("sp"),
                   source=BinOp(OpType.SUB, Var("sp"), Const(8)),
                   address=0x1000),
        Assignment(destination=Var("r1"), source=Var("r0"), address=0x1004),
        Assignment(destination=MemRef(Var("sp"), Const(0)),
                   source=Var("lr"), address=0x1008),
        Call(callee=Var("r0"), args=[], address=0x100c),
    ]
    b2.instructions = [
        Assignment(destination=Var("lr"),
                   source=MemRef(Var("sp"), Const(0)), address=0x1010),
        Assignment(destination=Var("sp"),
                   source=BinOp(OpType.ADD, Var("sp"), Const(8)), address=0x1014),
    ]
    return [b1, b2]


class TestArmRegisterIRPipeline:
    """ARM registers must decompile cleanly through the whole pipeline."""

    def test_arm_regs_flow_through(self):
        out = _run_pipeline(_make_arm_graph(), "armfn")
        # ARM AAPCS registers survive as named vars
        assert "sp" in out
        assert "r1" in out
        assert "r0" in out
        assert "lr" in out

    def test_arm_stack_frame_restored(self):
        out = _run_pipeline(_make_arm_graph(), "armfn")
        # stack frame alloc + restore both emitted
        assert "(sp - 8)" in out or "(sp - 8);" in out
        assert "(sp + 8)" in out or "(sp + 8);" in out

    def test_arm_regs_are_typed_as_metadata_not_functions(self):
        # regression: r0() must not be confused with a memory read
        out = _run_pipeline(_make_arm_graph(), "armfn")
        assert "r0()" in out  # function-pointer call preserved


class TestAarch64RegisterPipeline:
    """AArch64 registers (x0-x30, sp, xzr) decompile cleanly."""

    def _make_graph(self):
        b1 = BasicBlock(addr=0x400000, is_entry=True, label="L_400000")
        b2 = BasicBlock(addr=0x400010, label="L_400010")
        b1.successors = [b2]
        b2.predecessors = [b1]
        b1.instructions = [
            Assignment(destination=Var("x29"),
                       source=Var("sp"), address=0x400000),  # mov x29, sp
            Assignment(destination=Var("x0"),
                       source=BinOp(OpType.MUL, Var("x0"), Const(2)), address=0x400004),
            Assignment(destination=Var("x30"),
                       source=Var("x0"), address=0x400008),  # lr = result
            Call(callee=Var("x1"), args=[Var("x0"), Var("x2")], address=0x40000c),
        ]
        b2.instructions = [
            Assignment(destination=Var("x0"), source=Var("x30"), address=0x400010),
        ]
        return [b1, b2]

    def test_aarch64_regs_flow_through(self):
        out = _run_pipeline(self._make_graph(), "a64fn")
        for reg in ("x29", "x30", "x1", "x2"):
            assert reg in out, f"{reg} missing from output"

    def test_aarch64_call_args(self):
        out = _run_pipeline(self._make_graph(), "a64fn")
        assert "x1(" in out  # indirect call retained


class TestArchSelectorMultiArch:
    """Non-x86 archs must not silently resolve to amd64 contexts."""

    def _arm_vw(self):
        class FakeVw:
            def getMeta(self, key):
                return "arm" if key == "Architecture" else None
        return FakeVw()

    def test_arm_has_no_symbolik_context(self):
        assert symbolik_context_for_arch("arm") is None  # vivisect bundling

    def test_arm_workspace_selector_returns_none(self):
        sel = ArchSelector()
        assert sel.context_class(self._arm_vw()) is None

    def test_arm_workspace_does_not_instantiate_amd64(self):
        sel = ArchSelector()
        inst = sel.instantiate(self._arm_vw())
        assert inst is None  # no mismatched amd64 context on ARM

    def test_arm_workspace_structural_fallback(self):
        """Workspace builder should fall back to structural CFG, not amd64 lift."""
        import viv_decomp.workspace_builder as wb
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        class FakeCtx:
            def getSymbolikGraph(self, fva):
                return sym_graph

        entry = BasicBlock(addr=0x1000, is_entry=True)
        sym_graph = BlockGraph(entry_block=entry, blocks={0x1000: entry})

        class FakeSelector:
            def __init__(self, arch=None):
                pass
            def instantiate(self, vw):
                return None  # ARM: no context -> structural

        # Workspace API surface needed for the structural path.
        class EmptyFG:
            def getNodes(self):
                return []
            def getEdges(self):
                return []

        def fake_vw():
            return {
                "getFunctionGraph": lambda fva: EmptyFG(),
                "getFunctions": lambda: [0x1000],
                "getName": lambda va: "",
                "vprint": lambda s: None,
                "getFunctionMeta": lambda fva, key, d=None: None,
                "getFunctionMetaDict": lambda fva: {},
                "getFunctionBlocks": lambda fva: [],
                "getCodeBlock": lambda va: (va, 0x10, 0x1000),
                "getLocation": lambda va: (va, 1, 0, 1),
                "getFunctionApi": lambda fva: None,
            }

        class VW:
            def __init__(self):
                self._m = fake_vw()
            def getMeta(self, key):
                return self._m.get(key)
            def __getattr__(self, name):
                if name in self._m:
                    return self._m[name]
                raise AttributeError(name)

        import dec_engine.dec_impl.arch.selector as selmod
        orig = selmod.ArchSelector
        selmod.ArchSelector = FakeSelector
        try:
            builder = wb.WorkspaceGraphBuilder("<ws>")
            builder.set_workspace(VW())
            graph = builder.get_graph(0x1000)
            assert graph.entry_block.addr == 0x1000
        finally:
            selmod.ArchSelector = orig

    def test_explicit_override_still_falls_back(self):
        # Explicit bogus override keeps old behavior (fallback to amd64).
        sel = ArchSelector(arch="bogus")
        assert sel.context_class() == symbolik_context_for_arch("amd64")


# A small, dynamically-linked ARM ELF compiled with arm-linux-gnueabi-gcc
# (analyzes in ~1s). Skipped when the cross-compiled binary is not present.
ARM_BIN = "/tmp/armtest_dyn"



@pytest.mark.skipif(
    not os.path.exists(ARM_BIN), reason="no cross-compiled ARM ELF"
)
class TestRealArmBinary:
    """Decompile a real cross-compiled ARM binary (structural path)."""

    def _load_vw(self):
        import vivisect
        vw = vivisect.VivWorkspace()
        vw.loadFromFile(ARM_BIN)
        try:
            vw.analyze()
        except Exception:
            pass
        return vw

    def test_arch_detected_arm(self):
        from dec_engine.dec_impl.arch.selector import arch_name_for_workspace
        vw = self._load_vw()
        assert arch_name_for_workspace(vw) == "arm"

    def test_decompile_arm_function(self):
        from viv_decomp.decompiler import VivisectDecompiler
        vw = self._load_vw()
        funcs = sorted(vw.getFunctions())
        assert funcs, "no ARM functions detected"
        d = VivisectDecompiler.from_workspace(vw)
        out = d.decompile_address(funcs[0])
        assert out.success is True
        assert "{" in out.text
        assert out.error is None
