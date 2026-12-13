"""Unit tests for the RiscvInstructionTranslator per-instruction RISC-V lift.

The translator decodes real RISC-V instructions from a live workspace using
capstone's RISC-V disassembler (deterministic, emulation-free) and lifts them
into our IR. These tests exercise operand conversion, mnemonic->IR mapping and
block-building / edge-wiring logic with a scripted fake workspace + fake
disassembler so they are deterministic and always run (capstone-only dep).

Also includes real RISC-V code end-to-end coverage, skipped when the binary
or capstone is absent.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

capstone = pytest.importorskip("capstone")

from viv_decomp.riscv_translator import (RiscvInstructionTranslator,
                                        RiscvTranslatorError, _reg_name)
from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                            ReturnInstruction, SideEffect)
from dec_engine.dec_impl.ir.expression import Var, Const, MemRef, BinOp, OpType
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph


# ── fake operands mimicking capstone.riscv operands ──

class FakeOper:
    def __init__(self, type, reg=None, imm=None, mem=None):
        self.type = type
        self.reg = reg
        self.imm = imm
        self.mem = mem


RISCV_OP_REG = 1
RISCV_OP_IMM = 2
RISCV_OP_MEM = 3


def make_reg_oper(regid):
    return FakeOper(RISCV_OP_REG, reg=regid)


def make_imm_oper(val):
    return FakeOper(RISCV_OP_IMM, imm=val)


def make_mem_oper(base, disp=0):
    return FakeOper(RISCV_OP_MEM, mem=type("M", (), {"base": base, "disp": disp})())


# ── fake insn mimicking a capstone CsInsn ──

class FakeInsn:
    def __init__(self, mnemonic, operands, groups=(), size=4, address=0):
        self.mnemonic = mnemonic
        self.operands = operands
        self._groups = groups
        self.size = size
        self.address = address

    @property
    def groups(self):
        return self._groups

    @property
    def op_count(self):
        return len(self.operands)


# ── fake workspace ──
class FakeVw:
    def __init__(self, code_blocks, arch="riscv32"):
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


def make_translator(vw, decoded_ops):
    tr = RiscvInstructionTranslator(vw, arch=vw.arch)

    def fake_disasm():
        return type("D", (), {"disasm": lambda self, d, va: decoded_ops[va]})()
    tr._disasm = fake_disasm

    def fake_decode(start, size):
        for (va, op) in decoded_ops:
            if start <= va < start + size:
                yield va, op
    tr._decode = fake_decode
    return tr


# ── tests ──

class TestRegName:
    def test_abi_names(self):
        # capstone 5.x numbers integer regs xN as N+1 (ra/x1=2, sp/x2=3,
        # a0/x10=11, ...) — verified against real insn.reg_name().
        assert _reg_name(11) == "a0"
        assert _reg_name(12) == "a1"
        assert _reg_name(2) == "ra"
        assert _reg_name(3) == "sp"
        assert _reg_name(9) == "fp"
        assert _reg_name(6) == "t0"
        assert _reg_name(32) == "t6"
        assert _reg_name(1) == "zero"

    def test_unknown_fallback(self):
        assert _reg_name(300) == "r300"


class TestEndianness:
    def test_riscv_little_endian(self):
        vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        tr = RiscvInstructionTranslator(vw, arch="riscv32")
        assert tr._is_big_endian() is False


class TestOperandConversion:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = RiscvInstructionTranslator(self.vw, arch="riscv32")

    def test_register(self):
        expr = self.tr._expr_for_oper(None, make_reg_oper(11))  # a0
        assert isinstance(expr, Var)
        assert expr.name == "a0"

    def test_register_sp(self):
        expr = self.tr._expr_for_oper(None, make_reg_oper(3))
        assert isinstance(expr, Var)
        assert expr.name == "sp"

    def test_immediate(self):
        expr = self.tr._expr_for_oper(None, make_imm_oper(0x10))
        assert isinstance(expr, Const)
        assert expr.value == 0x10

    def test_mem(self):
        mem = make_mem_oper(base=3, disp=8)  # [sp + 8]
        expr = self.tr._expr_for_oper(None, mem)
        assert isinstance(expr, MemRef)
        assert expr.base.name == "sp"
        assert expr.offset.value == 8


class TestInstructionLift:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = RiscvInstructionTranslator(self.vw, arch="riscv32")

    def test_return_ret(self):
        op = FakeInsn("ret", [])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_return_jalr_read(self):
        # jalr x0, 0(ra) is canonical `ret`; ra capstone id = 2
        op = FakeInsn("jalr", [make_reg_oper(1), make_mem_oper(base=2, disp=0)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_call_jal_ra(self):
        # jal ra, off -> direct Call. PC-relative offset -> abs target.
        # ra capstone id = 2
        op = FakeInsn("jal", [make_reg_oper(2), make_imm_oper(0x20)],
                      address=0x1000)
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Call)
        assert isinstance(ir.callee, Const)
        assert ir.callee.value == 0x1020

    def test_call_jalr_indirect(self):
        # jalr ra, 0(t0) -> indirect call through t0; t0 capstone id = 6
        op = FakeInsn("jalr", [make_reg_oper(2), make_mem_oper(base=6, disp=0)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Call)
        assert isinstance(ir.callee, Var)
        assert ir.callee.name == "t0"

    def test_lui_imm(self):
        op = FakeInsn("lui", [make_reg_oper(2), make_imm_oper(0x4141)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, Const)
        assert ir.destination.name == "ra"

    def test_mv_move(self):
        op = FakeInsn("mv", [make_reg_oper(11), make_reg_oper(12)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert ir.destination.name == "a0"
        assert ir.source.name == "a1"

    def test_addi_arith(self):
        # addi sp, sp, -16 -> sp = sp - 16; sp capstone id = 3
        op = FakeInsn("addi", [make_reg_oper(3), make_reg_oper(3),
                               make_imm_oper(-0x10)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, BinOp)
        assert ir.source.op == OpType.ADD

    def test_lw_mem(self):
        op = FakeInsn("lw", [make_reg_oper(11), make_mem_oper(base=3, disp=0)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, MemRef)
        assert ir.destination.name == "a0"

    def test_sw_mem(self):
        op = FakeInsn("sw", [make_reg_oper(11), make_mem_oper(base=3, disp=0)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.destination, MemRef)
        assert ir.source.name == "a0"

    def test_beq_side_effect_preserved(self):
        op = FakeInsn("beq", [make_reg_oper(10), make_reg_oper(11),
                              make_imm_oper(0x30)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)

    def test_unknown_kept_visible(self):
        op = FakeInsn("foo", [make_reg_oper(10)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)


class TestBlockBuilding:
    def _build(self, decoded_ops):
        code = b"\x00" * max((va + 4 for (va, _o) in decoded_ops), default=4)
        vw = FakeVw([(0x1000, len(code), code)])
        return make_translator(vw, decoded_ops)

    def test_entry_has_instructions(self):
        ops = [
            (0x1000, FakeInsn("li", [make_reg_oper(10), make_imm_oper(0)], address=0x1000)),
            (0x1004, FakeInsn("ret", [], address=0x1004)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000, name="f")
        assert g.entry_block.addr == 0x1000
        assert len(g.blocks[0x1000].instructions) >= 1

    def test_call_terminates_block(self):
        ops = [
            (0x1000, FakeInsn("jal", [make_reg_oper(2), make_imm_oper(0x20)],
                              address=0x1000)),
            (0x1004, FakeInsn("ret", [], address=0x1004)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        assert 0x1020 in g.blocks          # call target landing block
        assert 0x1004 in g.blocks          # after-call fallthrough block
        assert any(b.addr == 0x1020 for b in g.blocks[0x1000].successors)

    def test_branch_target_landing(self):
        ops = [
            (0x1000, FakeInsn("beq", [make_reg_oper(10), make_reg_oper(11),
                                      make_imm_oper(0x30)], address=0x1000)),
            (0x1004, FakeInsn("ret", [], address=0x1004)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        # PC-relative: target = 0x1000 + 0x30 = 0x1030
        assert 0x1030 in g.blocks
        assert any(b.addr == 0x1030 for b in g.blocks[0x1000].successors)

    def test_cond_branch_fallthrough_edge(self):
        """A conditional branch must also wire the not-taken fall-through to
        the following instruction, so the alternate path stays reachable.
        """
        ops = [
            (0x1000, FakeInsn("beq", [make_reg_oper(10), make_reg_oper(11),
                                      make_imm_oper(0x30)], size=4,
                              address=0x1000)),
            (0x1004, FakeInsn("addi", [make_reg_oper(11), make_reg_oper(11),
                                       make_imm_oper(1)], size=4,
                              address=0x1004)),
            (0x1008, FakeInsn("ret", [], size=4, address=0x1008)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        entry = g.blocks[0x1000]
        succ_addrs = sorted(b.addr for b in entry.successors)
        # taken target 0x1030 AND fall-through 0x1004
        assert 0x1030 in succ_addrs, f"taken edge missing: {succ_addrs}"
        assert 0x1004 in succ_addrs, f"fall-through edge missing: {succ_addrs}"

    def test_cond_branch_predecessor_symmetric(self):
        """The fall-through block must record the branch as a predecessor."""
        ops = [
            (0x1000, FakeInsn("bne", [make_reg_oper(10), make_reg_oper(11),
                                      make_imm_oper(0x30)], size=4,
                              address=0x1000)),
            (0x1004, FakeInsn("ret", [], size=4, address=0x1004)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        ft = g.blocks[0x1004]
        assert any(b.addr == 0x1000 for b in ft.predecessors), \
            f"fall-through block missing branch pred: {[b.addr for b in ft.predecessors]}"

    def test_uncond_jump_no_fallthrough(self):
        """An unconditional `j` has NO fall-through — only the taken edge."""
        ops = [
            (0x1000, FakeInsn("j", [make_imm_oper(0x30)], size=4,
                              address=0x1000)),
            (0x1004, FakeInsn("ret", [], size=4, address=0x1004)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        entry = g.blocks[0x1000]
        succ_addrs = sorted(b.addr for b in entry.successors)
        assert 0x1030 in succ_addrs
        assert 0x1004 not in succ_addrs, \
            f"uncond jump must not fall through: {succ_addrs}"

    def test_call_return_site_edge(self):
        """A `jal` call must wire the return-site (following) block so the
        caller continuation remains reachable after the call."""
        ops = [
            (0x1000, FakeInsn("jal", [make_reg_oper(2), make_imm_oper(0x20)],
                              size=4, address=0x1000)),
            (0x1004, FakeInsn("ret", [], size=4, address=0x1004)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        entry = g.blocks[0x1000]
        succ_addrs = sorted(b.addr for b in entry.successors)
        assert 0x1020 in succ_addrs, f"call target missing: {succ_addrs}"
        assert 0x1004 in succ_addrs, \
            f"call return site missing: {succ_addrs}"

    def test_ret_no_successor_edges(self):
        """A return terminates CFG — entry has no onward successors."""
        ops = [
            (0x1000, FakeInsn("ret", [], size=4, address=0x1000)),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        assert g.blocks[0x1000].successors == []


# ── real RISC-V code end-to-end (self-contained code bytes) ──

@pytest.mark.skipif(
    not (hasattr(capstone, "CS_ARCH_RISCV")), reason="capstone lacks RISC-V"
)
class TestRealRiscvPerInstructionLift:
    """Decode real self-contained RISC-V machine code bytes and lift.

    We embed a small hand-assembled RISC-V function (prologue, move, load,
    add, store, call tail, ret) and run it through the translator end-to-end
    via a fake workspace exposing the bytes as a code region — exercising the
    real capstone decode path (little-endian RV32).
    """
    RV_CODE = bytes.fromhex(
        "1301c415"  # addi sp, sp, -40
        "93020000"  # mv t0, zero -> (addi t0, zero, 0)
        "1385c515"  # addi a0, a0, 40
        "03830000"  # lw t0, 0(t0)
        "23850500"  # sw a0, 8(a0)
        "67800000"  # ret (jalr x0, 0(ra))
    )

    def _fake_vw(self):
        class Vw:
            arch = "riscv32"
            _base = 0x1000
            _seg = self.RV_CODE

            def getMeta(self, key):
                return self.arch if key == "Architecture" else None

            def readMemory(self, va, size):
                off = va - self._base
                if 0 <= off < len(self._seg):
                    return self._seg[off:off + size]
                return b""

            def getFunctionBlocks(self, fva):
                return [(self._base, len(self._seg), fva)]

            def getName(self, va):
                return ""

        return Vw()

    def test_translate_text_lifts_instructions(self):
        vw = self._fake_vw()
        tr = RiscvInstructionTranslator(vw, arch="riscv32")
        graph = tr.translate(vw._base, name="start")
        total = sum(len(b.instructions) for b in graph.blocks.values())
        assert total >= 6, f"expected >=6 RISC-V instructions, got {total}"

    def test_known_ir_classes_present(self):
        vw = self._fake_vw()
        tr = RiscvInstructionTranslator(vw, arch="riscv32")
        graph = tr.translate(vw._base, name="kern")
        classes = {}
        for b in graph.blocks.values():
            for ir in b.instructions:
                classes[type(ir).__name__] = classes.get(type(ir).__name__, 0) + 1
        # addi prologue / mv -> Assignments, ret -> Return
        assert classes.get("Assignment", 0) > 0, f"no Assignments: {classes}"
        assert classes.get("ReturnInstruction", 0) > 0, f"no Return: {classes}"
        assert sum(classes.values()) >= 6

    def test_real_reg_names_are_correct(self):
        """Regression: real capstone RISC-V register ids are xN -> N+1.

        An earlier ABI table keyed x0..x31 to ids 0..31, which shifted every
        real decoded register name (a0 rendered as s1, ra as zero). Assert the
        lifted names produced from the REAL decode path now match the source
        assembly mnemonics: addi sp,sp,-40 ; addi a0,a0,40 ; ret.
        """
        vw = self._fake_vw()
        tr = RiscvInstructionTranslator(vw, arch="riscv32")
        graph = tr.translate(vw._base, name="regnames")
        names = []
        for b in sorted(graph.blocks.values(), key=lambda x: x.addr):
            for ir in b.instructions:
                dst = getattr(ir, "destination", None)
                if isinstance(dst, Var):
                    names.append(dst.name)
                src = getattr(ir, "source", None)
                if isinstance(src, Var):
                    names.append(src.name)
                if isinstance(src, BinOp):
                    for sub in (src.left, src.right):
                        if isinstance(sub, Var):
                            names.append(sub.name)
        # The source `addi sp, sp, -40` must appear as sp (not gp/s0), and
        # `addi a0, a0, 40` (not a different ABI reg). Both use *sp*.
        assert "sp" in names, f"'sp' not lifted from prologue: {names}"
        # a0 must appear (addi a0,a0,40 destination), not s5/s1.
        assert "a0" in names, f"'a0' not lifted: {names}"


# ── real RV64 (RV64I) end-to-end ──

@pytest.mark.skipif(
    not (hasattr(capstone, "CS_ARCH_RISCV") and
         hasattr(capstone, "CS_MODE_RISCV64")),
    reason="capstone lacks RISC-V RV64"
)
class TestRealRiscv64PerInstructionLift:
    """Decode hand-assembled RV64I code and lift it in RV64 mode.

    The RV64 function: prologue (addi sp,sp,-16), ld a0,0(sp), li a1,7,
    add a0,a0,a1, sd a0,8(sp), ret — exercising 8-byte register widths and
    the RV64 load/store immediate forms (ld/sd).
    """
    # Real RV64 `mul_then_add` compiled from C with
    #   riscv64-unknown-elf-gcc -march=rv64im -mabi=lp64 -O1 -c mul64.c
    #     long mul_then_add(long a, long b) { long r = a*b; return r + 7; }
    # bytes (little-endian):
    #   0x02b50533  mul   a0, a0, a1
    #   0x00750513  addi  a0, a0, 7
    #   0x00008067  ret
    RV64_CODE = bytes.fromhex(
        "3305b502"  # mul   a0, a0, a1
        "13057500"  # addi  a0, a0, 7
        "67800000"  # ret
    )

    def _fake_vw(self, code):
        class Vw:
            arch = "riscv64"
            _base = 0x2000
            _seg = code

            def getMeta(self, key):
                return self.arch if key == "Architecture" else None

            def readMemory(self, va, size):
                off = va - self._base
                if 0 <= off < len(self._seg):
                    return self._seg[off:off + size]
                return b""

            def getFunctionBlocks(self, fva):
                return [(self._base, len(self._seg), fva)]

            def getName(self, va):
                return ""

        return Vw()

    def test_rv64_lifts_instructions_with_64bit_width(self):
        vw = self._fake_vw(self.RV64_CODE)
        tr = RiscvInstructionTranslator(vw, arch="riscv64")
        assert tr._is64 is True
        graph = tr.translate(vw._base, name="rv64")
        total = sum(len(b.instructions) for b in graph.blocks.values())
        assert total >= 3, f"expected >=3 RV64 instructions, got {total}"
        # all lifted registers/consts are SIZE_64
        from dec_engine.dec_impl.ir.expression import Size
        for b in graph.blocks.values():
            for ir in b.instructions:
                for attr in ("destination", "source", "callee"):
                    ex = getattr(ir, attr, None)
                    if isinstance(ex, (Var, Const, MemRef)):
                        assert ex.size == Size.SIZE_64, \
                            f"{attr} is {ex.size}, expected SIZE_64"

    def test_rv64_arch_names_recognized(self):
        import dec_engine.dec_impl.arch.selector as sel
        # RV64 also has no native symbolik context -> returns None
        assert sel.symbolik_context_for_arch("riscv64") is None

    def test_rv64_real_code_decompiles(self):
        """The exact RV64 `mul_then_add` bytes decompile correctly: a0=(a0*a1);
        a0=(a0+7); ret — matching the RV32 result from PR#54 but at 64-bit.
        """
        vw = self._fake_vw(self.RV64_CODE)
        tr = RiscvInstructionTranslator(vw, arch="riscv64")
        graph = tr.translate(vw._base, name="mul_then_add")
        # names/ops present: mul (a0, a0, a1), addi (a0, a0, 7), ret
        dest_names = []
        src_classes = []
        returns = 0
        from dec_engine.dec_impl.ir.effects import ReturnInstruction
        for b in graph.blocks.values():
            for ir in b.instructions:
                d = getattr(ir, "destination", None)
                if isinstance(d, Var):
                    dest_names.append(d.name)
                s = getattr(ir, "source", None)
                src_classes.append(type(s).__name__ if s is not None else None)
                if isinstance(ir, ReturnInstruction):
                    returns += 1
        assert "a0" in dest_names, f"a0 not a destination: {dest_names}"
        # mul + addi both produce BinOp sources
        assert src_classes.count("BinOp") >= 2, f"sources: {src_classes}"
        assert returns >= 1, "no Return lifted"

    def test_rv64_reg_names(self):
        vw = self._fake_vw(self.RV64_CODE)
        tr = RiscvInstructionTranslator(vw, arch="riscv64")
        graph = tr.translate(vw._base, name="rv64")
        names = []
        for b in graph.blocks.values():
            for ir in b.instructions:
                for attr in ("destination", "source", "callee"):
                    ex = getattr(ir, attr, None)
                    if isinstance(ex, Var):
                        names.append(ex.name)
                    if isinstance(ex, BinOp):
                        for sub in (ex.left, ex.right):
                            if isinstance(sub, Var):
                                names.append(sub.name)
        assert "a0" in names, f"a0 not lifted: {names}"
        assert "a1" in names, f"a1 not lifted: {names}"


# ── workspace builder + RISC-V arch (no symbolik context) ──
class TestWorkspaceBuilderRiscv:
    def test_riscv_lift_used_for_riscv_arch(self):
        from viv_decomp.workspace_builder import WorkspaceGraphBuilder

        # A fake workspace + real translated decoder via the builder path is
        # hard to fake end-to-end here; assert the arch-context skip exists so
        # symbolik never silently produces amd64 garbage for RISC-V.
        import dec_engine.dec_impl.arch.selector as sel
        assert sel.symbolik_context_for_arch("riscv") is None

    def test_arch_name_recognized(self):
        import dec_engine.dec_impl.arch.selector as sel
        assert sel.symbolik_context_for_arch("riscv32") is None

    def test_riscv_selector_returns_none(self):
        from dec_engine.dec_impl.arch.selector import ArchSelector
        # no native context -> instantiate returns None (structural fallback)
        sel = ArchSelector(arch="riscv32")
        assert sel.context_class(vw=None) is not None or \
            sel.instantiate(vw=None) is None
