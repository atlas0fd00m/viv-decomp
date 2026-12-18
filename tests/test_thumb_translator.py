"""Unit tests for the ThumbInstructionTranslator per-instruction Thumb lift.

The translator decodes real ARM Thumb (16/32-bit) instructions from a live
workspace using Vivisect's native ``envi.archs.thumb16.Thumb16Disasm`` against
fixed bytes, so the tests are deterministic and always run. They exercise
operand conversion, mnemonic->IR mapping, conditional-branch fall-through CFG
wiring and return detection.

Per the project mandate this is ENVI/Symboliks-based — no capstone here.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

from viv_decomp.thumb_translator import ThumbInstructionTranslator, \
    _looks_like_thumb
from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                            ReturnInstruction, SideEffect)
from dec_engine.dec_impl.ir.expression import Var, Const, BinOp, OpType
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

pytest.importorskip("envi.archs.thumb16.disasm")


# ── fake workspace: holds raw bytes for a function ──
class FakeVw:
    def __init__(self, code_blocks, arch="thumb"):
        # code_blocks: list of (start, size, data)
        self._blocks = code_blocks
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


# Assemble the fixed Thumb function body deterministically (little-endian
# 16-bit instructions; 32-bit Thumb-2 bl handled on its own below).
_THUMB_FN = (
    # push {r7, lr}        B570
    b"\x70\xb5"
    # mov r0, r1           4608
    b"\x08\x46"
    # add r2, r0, r1       18AA  (3-operand add -> BinOp)
    b"\xaa\x18"
    # ldr r3, [r4]         6863
    b"\x63\x68"
    # str r5, [r6]         6075
    b"\x75\x60"
    # b (cond) +2          D001
    b"\x01\xd0"
    # bx lr               4770
    b"\x70\x47"
    # add r0, r0, #4      3004
    b"\x04\x30"
)


def _assemble_thumb(src_lines, out="/tmp/thumbtest_real"):
    """Assemble Thumb source to an ELF for the real-binary test."""
    import subprocess
    src = "\n".join([
        ".syntax unified", ".thumb",
        ".section .text", ".globl main", ".type main,%function", "main:",
        *src_lines, "bx lr", ".size main, .-main",
    ]) + "\n"
    cc = "arm-linux-gnueabihf-gcc"
    if not os.path.exists("/usr/bin/" + cc):
        return None
    srcf = out + ".s"
    with open(srcf, "w") as f:
        f.write(src)
    try:
        subprocess.run([cc, "-mthumb", "-c", srcf, "-o", out + ".o"],
                       capture_output=True, check=True)
        subprocess.run([cc, "-mthumb", out + ".o", "-o", out, "-nostdlib",
                        "-Wl,-e,main"],
                       capture_output=True, check=True)
        os.remove(srcf)
        os.remove(out + ".o")
        return out
    except Exception:
        return None


# ── operand / lift tests (real ENVI decode of the fixed bytes) ──

def make_translator(vw):
    return ThumbInstructionTranslator(vw, arch=vw.arch)


class TestLiftRealBytes:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 32, _THUMB_FN)])
        self.tr = make_translator(self.vw)

    def decoded(self):
        return list(self.tr._decode(0x1000, len(_THUMB_FN)))

    def test_thumb2_bl_is_call(self):
        # 4-byte Thumb-2 bl: F000 F8xx -> bl; the decoder reports isCall.
        data = b"\x00\xf0\x18\xf8"  # bl (32-bit thumb2)
        vw = FakeVw([(0x1000, 8, data)])
        tr = make_translator(vw)
        for va, op in tr._decode(0x1000, 8):
            assert op.mnem == "bl", op.mnem
            ir = tr._lift(va, op)
            assert isinstance(ir, Call)

    def test_push_kept_visible(self):
        for va, op in self.decoded():
            if op.mnem == "push":
                ir = self.tr._lift(va, op)
                assert isinstance(ir, SideEffect)
                return
        assert False, "no push in test data"

    def test_mov_lifts_assignment(self):
        for va, op in self.decoded():
            if op.mnem == "mov":
                ir = self.tr._lift(va, op)
                assert isinstance(ir, Assignment)
                return
        assert False, "no mov in test data"

    def test_ldr_lifts_load(self):
        for va, op in self.decoded():
            if op.mnem == "ldr":
                ir = self.tr._lift(va, op)
                assert isinstance(ir, Assignment)
                assert type(ir.source).__name__ == "MemRef"
                return
        assert False, "no ldr in test data"

    def test_add_lifts_binop(self):
        for va, op in self.decoded():
            # the 3-operand add r2,r0,r1 lifts to dst = r0 + r1 (BinOp)
            if op.mnem == "add" and len(op.getOperands()) >= 3:
                ir = self.tr._lift(va, op)
                assert isinstance(ir, Assignment)
                assert type(ir.source).__name__ == "BinOp"
                return
        assert False, "no 3-operand add in test data"

    def test_bx_lr_is_return(self):
        for va, op in self.decoded():
            if op.mnem == "bx":
                assert self.tr._is_ret(op) is True
                ir = self.tr._lift(va, op)
                assert isinstance(ir, ReturnInstruction)
                return
        assert False, "no bx lr in test data"

    def test_pop_without_pc_is_not_return(self):
        # pop {r0, r1} (0xBC03, register-list mask 0x3 — NO bit 15 / PC) is a
        # mid-function stack restore, NOT a return.  ENVI's op.isReturn() is
        # False; the translator must not blind-match the `pop` mnemonic.
        data = b"\x03\xbc"  # pop {r0,r1}
        vw = FakeVw([(0x1000, 2, data)])
        tr = make_translator(vw)
        (va, op), = list(tr._decode(0x1000, 2))
        assert op.mnem == "pop"
        assert op.isReturn() is False
        assert tr._is_ret(op) is False
        assert not isinstance(tr._lift(va, op), ReturnInstruction)

    def test_pop_with_pc_is_return(self):
        # pop {r7, r15(PC)} (0xBDF0, register-list mask bit 15 set) IS the
        # Thumb return idiom — must terminate the function.
        data = b"\xf0\xbd"
        vw = FakeVw([(0x1000, 2, data)])
        tr = make_translator(vw)
        (va, op), = list(tr._decode(0x1000, 2))
        assert op.mnem == "pop"
        assert op.isReturn() is True
        assert tr._is_ret(op) is True
        assert isinstance(tr._lift(va, op), ReturnInstruction)

    def test_blx_reg_call_not_return(self):
        # blx r4 (0x47BC — the Thumb16 decoder reports this under the generic
        # `bx` mnemonic) is an indirect CALL, not a return.  ENVI's isReturn()
        # is False; blind mnem matching must not turn it into an early return.
        data = b"\xbc\x47"  # blx r4
        vw = FakeVw([(0x1000, 2, data)])
        tr = make_translator(vw)
        (va, op), = list(tr._decode(0x1000, 2))
        assert tr._is_ret(op) is False
        assert not isinstance(tr._lift(va, op), ReturnInstruction)

    def test_reg_names_from_real_decode(self):
        # The ENVI Thumb16Disasm yields ARM operand classes; register names
        # must survive the ARM register-context mapping.
        seen = []
        for _va, op in self.decoded():
            for o in op.getOperands():
                cname = getattr(o, "cname", None) or o.__class__.__name__
                if cname == "ArmRegOper" and getattr(o, "reg", None) is not None:
                    nm = self.tr._reg_name(o.reg)
                    if nm not in seen:
                        seen.append(nm)
        assert "r0" in seen
        assert any(n in ("r1", "r2", "lr") for n in seen)


# ── CFG / block building with real bytes ──

def _build_graph(code, start=0x1000):
    vw = FakeVw([(start, len(code), code)])
    tr = make_translator(vw)
    return tr.translate(start, name="f")


class TestBlockBuilding:
    def test_conditional_branch_has_taken_and_fallthrough(self):
        # beq +target; bx lr ; <target>: bx lr
        #   movs r0, r0   0000
        #   beq +2         (D001 -> beq to next-next)
        #   bx lr         4770
        code = b"\x00\x00" + b"\x01\xd0" + b"\x70\x47" + b"\x70\x47"
        g = _build_graph(code)
        entry = g.entry_block
        assert len(entry.successors) >= 2, \
            f"expected taken+fallthrough, got {len(entry.successors)} succs"
        succ_addrs = {b.addr for b in entry.successors}
        # beq at 0x1002 (2 bytes) -> taken target from op.getBranches();
        # fall-through is the next decoded instruction 0x1004.
        assert 0x1004 in succ_addrs, succ_addrs
        assert 0x1004 in g.blocks

    def test_entry_plus_return_terminated(self):
        code = b"\x70\xb5" + b"\x70\x47"  # push; bx lr
        g = _build_graph(code)
        assert g.entry_block.addr == 0x1000
        assert len(g.blocks[0x1000].instructions) == 2

    def test_call_return_site_edge_wired(self):
        # bl +target; bx lr ; <target>: bx lr
        # 4-byte thumb2 bl 0xf000 0xf800 then bx lr.
        code = b"\x00\xf0\x08\xf8" + b"\x70\x47" + b"\x70\x47"  # bl; bx lr; bx lr
        g = _build_graph(code)
        entry = g.entry_block
        succ_addrs = {b.addr for b in entry.successors}
        # return site after bl (4-byte bl -> next decoded at 0x1004)
        assert 0x1004 in succ_addrs, succ_addrs
        assert 0x1004 in g.blocks


# ── real cross-compiled Thumb ELF end-to-end ──
ARMHF_BIN = "/tmp/thumbtest_real"


@pytest.mark.skipif(
    not os.path.exists(ARMHF_BIN), reason="no cross-compiled Thumb ELF"
)
class TestRealThumbPerInstructionLift:
    """A real -mthumb ARM ELF must lift to multi-block per-instruction IR."""

    @pytest.fixture(scope="class")
    def vw(self):
        import vivisect
        vw = vivisect.VivWorkspace()
        vw.loadFromFile(ARMHF_BIN)
        try:
            vw.analyze()
        except Exception:
            pass
        return vw

    def test_workspace_builder_thumb_lift(self, vw):
        from viv_decomp.thumb_translator import ThumbInstructionTranslator

        funcs = sorted(vw.getFunctions())
        assert funcs, "no Thumb functions detected"
        results = []
        for fva in funcs[:8]:
            try:
                tr = ThumbInstructionTranslator(vw, arch=vw.getMeta("Architecture"))
                g = tr.translate(fva)
            except Exception:
                continue
            n_instr = sum(len(b.instructions) for b in g.blocks.values())
            results.append((fva, len(g.blocks), n_instr))
        assert any(n_instr >= 3 for (_f, _b, n_instr) in results), \
            f"no Thumb function produced per-instruction IR: {results}"

    def test_decompile_thumb_end_to_end(self, vw):
        from viv_decomp.decompiler import VivisectDecompiler

        funcs = sorted(vw.getFunctions())
        d = VivisectDecompiler.from_workspace(vw)
        out = d.decompile_address(funcs[0])
        assert out.success is True
        assert out.error is None
        assert "{" in out.text

    def test_auto_routes_arm_to_thumb_lift(self, vw):
        """A real -mthumb ELF (arch='arm') must auto-route to the Thumb lift.

        The A32 ArmDisasm cannot decode 16/32-bit Thumb, so the entry-Thumb
        heuristic must route arch='arm' functions through the Thumb translator
        and produce real per-instruction IR (push/mov/add..., bx return).
        """
        from viv_decomp.workspace_builder import WorkspaceGraphBuilder

        funcs = sorted(vw.getFunctions())
        assert funcs
        # arch='arm' (ambiguous) — the builder must still pick the Thumb lift.
        gb = WorkspaceGraphBuilder(vw, arch="arm")
        gb.set_workspace(vw)
        g = gb.get_graph(funcs[0])
        assert g.blocks, "no blocks"
        n_instr = sum(len(b.instructions) for b in g.blocks.values())
        assert n_instr >= 3, f"expected per-instr Thumb IR, got {n_instr} instr"
        mnems = {type(i).__name__ for b in g.blocks.values() for i in b.instructions}
        assert "ReturnInstruction" in mnems, f"no return lifted: {mnems}"
        assert "SideEffect" in mnems, f"push/branch should be side effects: {mnems}"
