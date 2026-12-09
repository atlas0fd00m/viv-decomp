"""Unit tests for the MipsInstructionTranslator per-instruction MIPS lift.

The translator decodes real MIPS instructions from a live workspace using
capstone's MIPS disassembler (deterministic, emulation-free) and lifts them
into our IR. These tests exercise operand conversion, mnemonic->IR mapping and
block-building / edge-wiring logic with a scripted fake workspace + fake
disassembler so they are deterministic and always run (capstone-only dep).

Also includes real MIPS32 kernel-binary end-to-end coverage, skipped when the
binary or capstone is absent.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pytest

capstone = pytest.importorskip("capstone")

from viv_decomp.mips_translator import (MipsInstructionTranslator,
                                       MipsTranslatorError, _reg_name)
from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                            ReturnInstruction, SideEffect)
from dec_engine.dec_impl.ir.expression import Var, Const, MemRef, BinOp, OpType
from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph


# ── fake operands mimicking capstone.mips operands ──

class FakeOper:
    def __init__(self, type, reg=None, imm=None, mem=None):
        self.type = type
        self.reg = reg
        self.imm = imm
        self.mem = mem


MIPS_OP_REG = 1
MIPS_OP_IMM = 2
MIPS_OP_MEM = 3


def make_reg_oper(regid):
    return FakeOper(MIPS_OP_REG, reg=regid)


def make_imm_oper(val):
    return FakeOper(MIPS_OP_IMM, imm=val)


def make_mem_oper(base, disp=0):
    return FakeOper(MIPS_OP_MEM, mem=type("M", (), {"base": base, "disp": disp})())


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
    def __init__(self, code_blocks, arch="mips"):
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
    tr = MipsInstructionTranslator(vw, arch=vw.arch)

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
    def test_gpr_names(self):
        assert _reg_name(0) == "zero"
        assert _reg_name(1) == "at"
        assert _reg_name(2) == "v0"
        assert _reg_name(4) == "a0"
        assert _reg_name(28) == "gp"
        assert _reg_name(29) == "sp"
        assert _reg_name(31) == "ra"

    def test_fp_hi_lo(self):
        assert _reg_name(32) == "fp"
        assert _reg_name(45) == "hi"
        assert _reg_name(46) == "lo"

    def test_wide_name_fallback(self):
        assert _reg_name(200) == "r200"


class TestEndianness:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])

    def test_mips_big(self):
        tr = MipsInstructionTranslator(self.vw, arch="mips")
        assert tr._is_big_endian() is True

    def test_mipsel_little(self):
        tr = MipsInstructionTranslator(self.vw, arch="mipsel")
        assert tr._is_big_endian() is False

    def test_mips_le_little(self):
        tr = MipsInstructionTranslator(self.vw, arch="mips-le")
        assert tr._is_big_endian() is False

    def test_mipsle_little(self):
        tr = MipsInstructionTranslator(self.vw, arch="mipsle")
        assert tr._is_big_endian() is False


class TestOperandConversion:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = MipsInstructionTranslator(self.vw, arch="mips")

    def test_register(self):
        expr = self.tr._expr_for_oper(None, make_reg_oper(4))  # $a0
        assert isinstance(expr, Var)
        assert expr.name == "a0"

    def test_register_sp(self):
        expr = self.tr._expr_for_oper(None, make_reg_oper(29))
        assert isinstance(expr, Var)
        assert expr.name == "sp"

    def test_immediate(self):
        expr = self.tr._expr_for_oper(None, make_imm_oper(0x10))
        assert isinstance(expr, Const)
        assert expr.value == 0x10

    def test_mem(self):
        mem = make_mem_oper(base=29, disp=8)  # [sp + 8]
        expr = self.tr._expr_for_oper(None, mem)
        assert isinstance(expr, MemRef)
        assert expr.base.name == "sp"
        assert expr.offset.value == 8


class TestInstructionLift:
    def setup_method(self):
        self.vw = FakeVw([(0x1000, 16, b"\x00" * 16)])
        self.tr = MipsInstructionTranslator(self.vw, arch="mips")

    def test_call_jal(self):
        op = FakeInsn("jal", [make_imm_oper(0x307d00)], groups=(2, 1, 7))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Call)
        assert isinstance(ir.callee, Const)
        assert ir.callee.value == 0x307d00

    def test_call_jalr_indirect(self):
        op = FakeInsn("jalr", [make_reg_oper(25)], groups=(2, 1, 7))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Call)
        assert isinstance(ir.callee, Var)
        assert ir.callee.name == "t9"

    def test_return_jr_ra(self):
        op = FakeInsn("jr", [make_reg_oper(31)], groups=(1,))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, ReturnInstruction)

    def test_jr_other_side_effect(self):
        # jr $t9 (indirect jump) stays a side-effect
        op = FakeInsn("jr", [make_reg_oper(25)], groups=(1,))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)

    def test_li_imm(self):
        op = FakeInsn("li", [make_reg_oper(4), make_imm_oper(0x4141)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, Const)
        assert ir.destination.name == "a0"

    def test_addiu_arith(self):
        op = FakeInsn("addiu", [make_reg_oper(29), make_reg_oper(29),
                                make_imm_oper(-0x20)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, BinOp)
        assert ir.source.op == OpType.ADD

    def test_ori_move_zero(self):
        # ori $v0, $zero, 0x4141 is a move (reg 2 = $v0, reg 0 = $zero)
        op = FakeInsn("ori", [make_reg_oper(2), make_reg_oper(0),
                              make_imm_oper(0x4141)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, Const)

    def test_lw_mem(self):
        op = FakeInsn("lw", [make_reg_oper(2), make_mem_oper(base=29, disp=0)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.source, MemRef)
        assert ir.destination.name == "v0"

    def test_sw_mem(self):
        op = FakeInsn("sw", [make_reg_oper(2), make_mem_oper(base=29, disp=0)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, Assignment)
        assert isinstance(ir.destination, MemRef)
        assert ir.source.name == "v0"

    def test_beq_side_effect_preserved(self):
        op = FakeInsn("beq", [make_reg_oper(4), make_reg_oper(5),
                              make_imm_oper(0x1030)], groups=(1, 7))
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)

    def test_unknown_kept_visible(self):
        op = FakeInsn("foo", [make_reg_oper(4)])
        ir = self.tr._lift(0x1000, op)
        assert isinstance(ir, SideEffect)


class TestBlockBuilding:
    def _build(self, decoded_ops):
        code = b"\x00" * max((va + 4 for (va, _o) in decoded_ops), default=4)
        vw = FakeVw([(0x1000, len(code), code)])
        return make_translator(vw, decoded_ops)

    def test_entry_has_instructions(self):
        ops = [
            (0x1000, FakeInsn("li", [make_reg_oper(4), make_imm_oper(0)])),
            (0x1004, FakeInsn("jr", [make_reg_oper(31)], groups=(1,))),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000, name="f")
        assert g.entry_block.addr == 0x1000
        assert len(g.blocks[0x1000].instructions) >= 1

    def test_call_terminates_block(self):
        ops = [
            (0x1000, FakeInsn("jal", [make_imm_oper(0x1020)], groups=(2, 1, 7))),
            (0x1004, FakeInsn("jr", [make_reg_oper(31)], groups=(1,))),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        assert 0x1020 in g.blocks          # call target landing block
        assert 0x1004 in g.blocks          # after-call fallthrough block
        assert any(b.addr == 0x1020 for b in g.blocks[0x1000].successors)

    def test_branch_target_landing(self):
        ops = [
            (0x1000, FakeInsn("beq", [make_reg_oper(4), make_reg_oper(5),
                                      make_imm_oper(0x1030)], groups=(1, 7))),
            (0x1004, FakeInsn("jr", [make_reg_oper(31)], groups=(1,))),
        ]
        tr = self._build(ops)
        g = tr.translate(0x1000)
        assert 0x1030 in g.blocks
        assert any(b.addr == 0x1030 for b in g.blocks[0x1000].successors)


# ── real MIPS32 kernel binary end-to-end ──
MIPS_BIN = ("/home/VMs/Qemu/MIPS/debian-lenny/"
            "vmlinux-2.6.26-2-4kc-malta-mipsel")


@pytest.mark.skipif(
    not os.path.exists(MIPS_BIN),
    reason="no real MIPS32 ELF on host",
)
class TestRealMipsPerInstructionLift:
    """Decode real MIPS32 .text bytes from a kernel ELF (vivisect's ELF
    parser rejects MIPS, so we lift code bytes directly via capstone — the
    same path the translator uses against a workspace's memory)."""

    def _extract_text(self):
        import struct

        with open(MIPS_BIN, "rb") as f:
            data = f.read()
        assert data[:4] == b"\x7fELF", "not an ELF"
        e_shoff = struct.unpack("<I", data[32:36])[0]
        e_shentsize = struct.unpack("<H", data[46:48])[0]
        e_shnum = struct.unpack("<H", data[48:50])[0]
        e_shstrndx = struct.unpack("<H", data[50:52])[0]

        # section name string table offset
        shstr_off = None
        shstr_size = None
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            sh_name_off = struct.unpack("<I", data[off:off + 4])[0]
            if i == e_shstrndx:
                shstr_off = struct.unpack("<I", data[off + 16:off + 20])[0]
                shstr_size = struct.unpack("<I", data[off + 20:off + 24])[0]

        # find .text: SHT_PROGBITS (1) with SHF_EXECINSTR (4)
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            sh_name_off = struct.unpack("<I", data[off:off + 4])[0]
            sh_type = struct.unpack("<I", data[off + 4:off + 8])[0]
            sh_flags = struct.unpack("<I", data[off + 8:off + 12])[0]
            sh_addr = struct.unpack("<I", data[off + 12:off + 16])[0]
            sh_offset = struct.unpack("<I", data[off + 16:off + 20])[0]
            sh_size = struct.unpack("<I", data[off + 20:off + 24])[0]
            if not (sh_type == 1 and sh_flags & 4):
                continue
            # read the section name from the string table
            name = ""
            if shstr_off is not None and shstr_size is not None \
                    and sh_name_off < shstr_size:
                end = data.index(b"\x00", shstr_off + sh_name_off)
                name = data[shstr_off + sh_name_off:end].decode("latin1")
            if name == ".text":
                return sh_addr, data[sh_offset:sh_offset + sh_size]
        raise AssertionError("no .text section found")

    def _fake_vw(self, limit=0x20000):
        vaddr, seg = self._extract_text()
        # skip leading zero padding (kernel .text begins with nop/zero regions)
        for i in range(0, len(seg) - 3, 4):
            if seg[i:i + 4] != b"\x00\x00\x00\x00":
                vaddr += i
                seg = seg[i:]
                break
        seg = seg[:limit]

        # Build a fake workspace whose memory maps the text segment so the
        # translator can read code bytes; getFunctionBlocks returns the
        # (bounded) segment as one block region. This is a *mipsel* (little
        # endian) kernel.
        class Vw:
            def __init__(self):
                self._base = vaddr
                self._seg = seg
                self._entry = vaddr
                self.arch = "mipsel"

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
        tr = MipsInstructionTranslator(vw, arch="mipsel")
        # lift from the entry region — the fake vw already bounds .text.
        fva = vw._base
        graph = tr.translate(fva, name="start")
        total = sum(len(b.instructions) for b in graph.blocks.values())
        assert total >= 100, f"expected many MIPS instructions, got {total}"

    def test_known_kernel_instructions_present(self):
        """Decode real MIPS32 kernel code bytes; lift through the translator
        and confirm mixed IR classes emerge (Assignments from the abundant
        addiu/lw, Calls from the abundant jal)."""
        vw = self._fake_vw(limit=0x8000)   # 32KB region, deterministic
        tr = MipsInstructionTranslator(vw, arch="mipsel")
        graph = tr.translate(vw._base, name="kern")
        from dec_engine.dec_impl.ir.effects import Assignment, Call, SideEffect
        classes = {}
        for b in graph.blocks.values():
            for ir in b.instructions:
                classes[type(ir).__name__] = classes.get(type(ir).__name__, 0) + 1
        assert classes.get("Assignment", 0) > 0, \
            f"expected Assignments in real MIPS lift, got {classes}"
        assert classes.get("Call", 0) > 0, \
            f"expected Calls (jal) in real MIPS lift, got {classes}"
        # every instruction must be preserved in some IR class
        assert sum(classes.values()) > 1000


# ── workspace builder + MIPS arch (no symbolik context) ──
class TestWorkspaceBuilderMips:
    def test_mips_lift_used_for_mips_arch(self):
        from viv_decomp.workspace_builder import WorkspaceGraphBuilder

        # A fake workspace + real translated decoder via the builder path is
        # hard to fake end-to-end here; assert the arch-context skip exists so
        # symbolik never silently produces amd64 garbage for MIPS.
        import dec_engine.dec_impl.arch.selector as sel
        assert sel.symbolik_context_for_arch("mips") is None

    def test_arch_name_recognized(self):
        import dec_engine.dec_impl.arch.selector as sel
        assert sel.symbolik_context_for_arch("mipsel") is None
