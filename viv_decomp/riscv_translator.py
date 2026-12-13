"""Per-instruction RISC-V (RV32) lift from a live Vivisect workspace.

Vivisect bundles SymbolikAnalysisContext modules only for amd64/i386 and does
not ship an ``envi.archs.riscv`` disassembler at all (its ELF parser rejects
``e_machine == 243`` / RISC-V as "Unsupported Architecture"). To decompile
real RISC-V code we therefore use **capstone** (already a dependency) directly
against the workspace's live memory:

    vw.readMemory(va, n)        -> raw bytes (little-endian on RV32)
    capstone.Cs(CS_ARCH_RISCV, CS_MODE_RISCV32)
                                -> CsInsn with mnemonics + operands

Each decoded 4-byte instruction is lifted into our IR (``Assignment`` /
``Call`` / ``ReturnInstruction`` / ``SideEffect``) and grouped into basic
blocks terminated by control flow. The result is a multi-block per-instruction
``BlockGraph`` that flows through the existing SSA -> types -> pretty-print
pipeline.

RISC-V calling convention (ABI): x10-x17 (a0-a7) argument regs, x1 (ra) link
register, x2 (sp) stack pointer, x8 (fp/s0) frame pointer. Capstone's register
IDs map 1:1 to the x0..x31 integer registers; we emit the ABI mnemonic names
(a0..a7 / ra / sp / fp / t0..t6 / s0..s11) for legibility.

RISC-V specifics handled here:

* **Call/return detected by mnemonic + operands, not capstone groups** —
  capstone 5.x's RISC-V "group" tagging is unreliable (``ret`` lands in the
  *call* group, conditions vary). We classify explicitly:
    - ``ret`` (no operands) -> ``ReturnInstruction``
    - ``jalr`` whose target register is ``ra`` (x1) -> ``ReturnInstruction``
      (that is the canonical ``ret`` encoding), otherwise -> indirect Call
    - ``jal`` / ``jalr`` -> ``Call`` (jal has an immediate target)
    - ``j`` / unconditional -> branch (CFG edge wired separately)
* **Branch immediates are PC-relative offsets** — unlike MIPS, capstone does
  NOT resolve RISC-V branch/call targets to absolute addresses; the IMM
  operand is a signed offset from the instruction address. The absolute
  target is ``insn.address + imm``.
* Immediates: ``li``/``lui``/``auipc`` load immediates; ``mv rd, rs1`` (alias
  for ``addi rd, rs1, 0``) is a register move; ``addi``/``add``/``sub``/
  ``mul``/``and``/``or``/``xor``/shift binops; ``lw``/``lb``/``lh`` loads and
  ``sw``/``sb``/``sh`` stores via ``base + disp`` MemRef (capstone's RISC-V
  memory operand carries a base register and an immediate displacement).
* Any instruction not lifted cleanly — including branch-condition /
  compare (``beq``/``bne``/``blt``/``bge``/...), CSR/multiply-divide side
  effects, fences, system calls — is emitted as a ``SideEffect`` (never
  dropped) so a decompiled function always reflects every real instruction.

The translator is conservative by construction: unmapped mnemonics become
``SideEffect`` ops, preserving instruction count and visible side effects.

Requires: capstone (``pip install capstone``).

Supported arch names (normalized lower): riscv, riscv32, riscv64, rv32,
rv64, riscv32le, riscv64le. Endianness is always little-endian for RV32/RV64
(the standard base ISA is little-endian; big-endian RV is exotic and not
covered).
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# capstone operand types / groups (same numbering across all arch modules).
RISCV_OP_REG = 1
RISCV_OP_IMM = 2
RISCV_OP_MEM = 3
CS_GRP_JUMP = 1
CS_GRP_CALL = 2
CS_GRP_RET = 3

# RISC-V GPR ABI names by capstone integer-register id.
#
# NOTE: capstone numbers the integer registers xN as ``N+1`` (so ra/x1 has
# id 2, sp/x2 id 3, a0/x10 id 11, ...). An earlier version of this table used
# ``x0..x31 -> ids 0..31`` which, on the REAL capstone decode path, shifted
# every register name one position (a0 rendered as s1, ra as zero, etc.).
# The table below matches the ids yielded by capstone 5.x for both RV32 and
# RV64 modes (verified exhaustively against insn.reg_name()).
_RISCV_GPR_ABI = {
    1: "zero",  2: "ra",   3: "sp",   4: "gp",
    5: "tp",    6: "t0",   7: "t1",   8: "t2",
    9: "fp",    10: "s1",  11: "a0",  12: "a1",
    13: "a2",   14: "a3",  15: "a4",  16: "a5",
    17: "a6",   18: "a7",  19: "s2",  20: "s3",
    21: "s4",   22: "s5",  23: "s6",  24: "s7",
    25: "s8",   26: "s9",  27: "s10", 28: "s11",
    29: "t3",   30: "t4",  31: "t5",  32: "t6",
}

# The ra / link-register capstone id (x1 -> id 2).
_RISCV_RA_ID = 2
# Width (bytes) of RV32 GPRs; RV64 uses 8. Set per-arch below.
_RISCV_WIDTH = 4


def _reg_name(regid: int) -> str:
    """Map a capstone RISC-V register id to a stable ABI name.

    Integer registers x0..x31 have capstone ids 1..32 and map to the ABI
    names (ra/sp/tp/a0..a7/t0..t6/s0..s11). Anything else falls back to a
    generic ``r<id>`` (floating-point regs are not targeted by this lift).
    """
    return _RISCV_GPR_ABI.get(regid, f"r{regid}")


class RiscvTranslatorError(Exception):
    """Raised when a RISC-V function cannot be lifted at all."""


class RiscvInstructionTranslator:
    """Lift real RISC-V instructions from a workspace into a per-instruction
    BlockGraph using capstone against the workspace's live memory.

    The arch name selects the capstone mode and operand width:
    - ``riscv32`` / ``riscv`` / ``rv32`` -> CS_MODE_RISCV32 (4-byte GPRs)
    - ``riscv64`` / ``rv64`` -> CS_MODE_RISCV64 (8-byte GPRs)
    Both are little-endian.
    """

    def __init__(self, vw, arch: Optional[str] = None):
        self.vw = vw
        self.arch = arch
        self._is64 = self._arch_is_64bit(arch)

    # ── arch / width ──

    def _arch_is_64bit(self, arch) -> bool:
        """True when the arch name denotes RV64 (8-byte GPRs)."""
        if arch is None:
            return False
        a = str(arch).lower().replace("_", "").replace("-", "")
        return a in ("riscv64", "rv64", "riscv64le")

    def _width(self):
        from dec_engine.dec_impl.ir.expression import Size
        return Size.SIZE_64 if self._is64 else Size.SIZE_32

    def _mask(self):
        return 0xFFFFFFFFFFFFFFFF if self._is64 else 0xFFFFFFFF

    # ── endianness ──

    def _is_big_endian(self) -> bool:
        """RISC-V base ISA is little-endian (RV32/RV64).

        Big-endian RV (``*-be`` / ``big``) is exotic and unsupported; return
        False for everything. Kept as a method so arch aliases can override.
        """
        return False

    # ── decoding ──

    def _disasm(self):
        import capstone

        mode = (capstone.CS_MODE_RISCV64 if self._is64
                else capstone.CS_MODE_RISCV32)
        try:
            md = capstone.Cs(capstone.CS_ARCH_RISCV, mode)
            md.detail = True
            return md
        except Exception as exc:  # pragma: no cover
            raise RiscvTranslatorError(
                f"no capstone RISC-V disassembler: {exc}")

    def _decode(self, start: int, size: int):
        """Decode instructions in [start, start+size); yield (va, insn)."""
        dis = self._disasm()
        va = start
        end = start + size
        safe = max((end - start) // 4, 1) * 4
        n = 0
        while va < end and n < safe:
            try:
                raw = self.vw.readMemory(va, 4)
            except Exception:
                break
            if len(raw) < 4:
                break
            try:
                insn = next(dis.disasm(raw, va))
            except Exception:
                break
            if insn.size <= 0:
                break
            yield va, insn
            va += insn.size
            n += 1

    # ── operand -> IR expression ──

    def _expr_for_oper(self, insn, oper):
        """Convert a capstone RISC-V operand into an IR expr (or None)."""
        from dec_engine.dec_impl.ir.expression import Const, Var, MemRef, Size

        otype = getattr(oper, "type", -1)
        width = self._width()
        mask = self._mask()
        if otype == RISCV_OP_REG:
            regid = getattr(oper, "reg", None)
            if regid is None:
                return None
            return Var(_reg_name(regid), size=width)

        if otype == RISCV_OP_IMM:
            val = getattr(oper, "imm", None)
            if val is None:
                return None
            return Const(int(val) & mask, size=width)

        if otype == RISCV_OP_MEM:
            mem = getattr(oper, "mem", None)
            if mem is None:
                return None
            # capstone RISC-V memory operand: base register + immediate disp
            base_regid = getattr(mem, "base", 0) or None
            disp = getattr(mem, "disp", 0) or 0

            if base_regid is not None:
                base = Var(_reg_name(base_regid), size=width)
            else:
                base = Const(0, size=width)
            off_expr = Const(int(disp) & mask, size=width)
            return MemRef(base, off_expr, 1, width)

        return None

    def _binop_for(self, mnem: str):
        from dec_engine.dec_impl.ir.expression import OpType

        return {
            "add": OpType.ADD, "addi": OpType.ADD, "addw": OpType.ADD,
            "addiw": OpType.ADD,
            "sub": OpType.SUB, "subw": OpType.SUB,
            "mul": OpType.MUL, "mulw": OpType.MUL,
            "and": OpType.AND, "andi": OpType.AND,
            "or": OpType.OR, "ori": OpType.OR,
            "xor": OpType.XOR, "xori": OpType.XOR,
            "sll": OpType.SHL, "slli": OpType.SHL, "sllw": OpType.SHL,
            "srl": OpType.SHR, "srli": OpType.SHR, "srlw": OpType.SHR,
            "sra": OpType.SAR, "srai": OpType.SAR, "sraw": OpType.SAR,
            "not": OpType.NOT,
        }.get(mnem)

    def _oper_reg_id(self, oper) -> Optional[int]:
        """Return the register id for a REG operand (or None)."""
        if getattr(oper, "type", None) == RISCV_OP_REG:
            return getattr(oper, "reg", None)
        return None

    def _oper_imm(self, oper) -> Optional[int]:
        """Return the immediate value for an IMM operand (or None)."""
        if getattr(oper, "type", None) == RISCV_OP_IMM:
            return getattr(oper, "imm", None)
        return None

    # ── mnemonic / operand classification ──

    def _is_ret_insn(self, insn, mnem: str, opers) -> bool:
        """A RISC-V return: `ret`, `jalr`/`jalr x0, 0(ra)` (canonical ret)."""
        if mnem == "ret":
            return True
        if mnem == "jalr":
            # jalr x0, 0(ra) / jalr zero, 0(ra): return via the link register.
            # Operands are [rd, rs1(base), imm]. If the base reg is ra → ret.
            for oper in opers:
                if getattr(oper, "type", None) == RISCV_OP_MEM:
                    base = getattr(getattr(oper, "mem", None), "base", None)
                    if base == _RISCV_RA_ID:
                        return True
            # jalr ra, 0(rs) is a jump/call; jalr x0, off(ra) is return.
            return False
        return False

    def _is_call_insn(self, insn, mnem: str, opers) -> bool:
        """A RISC-V call: `jal`/`jal` with a link-register target -> Call.

        Direct calls are ``jal rd, off``; capstone's op_str shows `jal ra, ...`
        when rd == ra (x1). Everything else (jal with rd != ra, plain `j`)
        is a branch-like jump wired as an edge.
        """
        # jal with the link register as destination is a call.
        if mnem == "jal" and opers:
            dst = self._oper_reg_id(opers[0])
            # rd == ra (x1) → leaf/regular call; rd == x0 → `j` (plain jump)
            return dst == _RISCV_RA_ID
        if mnem == "jalr":
            # jalr ra, off(rs) -> indirect call through rs. Returns (jump
            # through ra) are excluded above.
            for oper in opers:
                if getattr(oper, "type", None) == RISCV_OP_MEM:
                    base = getattr(getattr(oper, "mem", None), "base", None)
                    if base != _RISCV_RA_ID:
                        return True
            return False
        return False

    # ── instruction lift ──

    def _lift(self, va: int, insn) -> object:
        """Emit the IR instruction for one capstone RISC-V instruction."""
        from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                                    SideEffect,
                                                    ReturnInstruction)

        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        opers = list(getattr(insn, "operands", []) or [])

        # Return: `ret` / jalr-zero-ra.
        if self._is_ret_insn(insn, mnem, opers):
            return ReturnInstruction(address=va, mnemonic=mnem)

        # Calls: jal ra / jalr ra -> Call(callee=target).
        # jal imm target: resolve PC-relative offset to absolute.
        if self._is_call_insn(insn, mnem, opers):
            if mnem == "jal":
                target = None
                for oper in opers:
                    off = self._oper_imm(oper)
                    if off is not None:
                        target = (va + int(off)) & self._mask()
                        break
                if target is not None:
                    from dec_engine.dec_impl.ir.expression import Const, Size
                    return Call(callee=Const(target, size=self._width()),
                                args=[], address=va, mnemonic=mnem)
                return self._side_effect(va, mnem, opers)
            # jalr ra, off(rs): indirect call through the base register.
            # The callee is the base *register* (a Var), not the memory slot.
            indirect = None
            for oper in opers:
                if getattr(oper, "type", None) == RISCV_OP_MEM:
                    base_id = getattr(getattr(oper, "mem", None), "base", None)
                    if base_id is not None and base_id != _RISCV_RA_ID:
                        from dec_engine.dec_impl.ir.expression import Var
                        indirect = Var(_reg_name(base_id), size=self._width())
                        break
            if indirect is None:
                return self._side_effect(va, mnem, opers)
            return Call(callee=indirect, args=[], address=va, mnemonic=mnem)

        # Immediates: li / lui / auipc dst, imm -> dst = imm
        if mnem in ("li", "lui", "auipc") and len(opers) >= 2:
            dst = self._expr_for_oper(insn, opers[0])
            src = self._expr_for_oper(insn, opers[1])
            if dst is None or src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=src, address=va,
                              mnemonic=mnem)

        # Move idiom: `mv rd, rs` (addi rd, rs, 0) -> rd = rs.
        if mnem == "mv" and len(opers) >= 2:
            dst = self._expr_for_oper(insn, opers[0])
            src = self._expr_for_oper(insn, opers[1])
            if dst is None or src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=src, address=va,
                              mnemonic=mnem)

        # General 3-operand arithmetic: op dst, a, b -> dst = a <op> b
        binop_mnems = ("add", "addi", "addw", "addiw", "sub", "subw", "mul",
                       "mulw", "and", "andi", "or", "ori", "xor", "xori",
                       "sll", "slli", "sllw", "srl", "srli", "srlw", "sra",
                       "srai", "sraw")
        if mnem in binop_mnems and len(opers) >= 3:
            from dec_engine.dec_impl.ir.expression import BinOp
            dst = self._expr_for_oper(insn, opers[0])
            a = self._expr_for_oper(insn, opers[1])
            b = self._expr_for_oper(insn, opers[2])
            if dst is None or a is None or b is None:
                return self._side_effect(va, mnem, opers)
            bop = self._binop_for(mnem)
            if bop is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=BinOp(bop, a, b),
                              address=va, mnemonic=mnem)

        # Loads: lw/lb/lh/lbu/lhu/lwu dst, disp(rs) -> dst = mem
        load_mnems = ("lw", "lb", "lh", "lbu", "lhu", "lwu", "ld", "lrd")
        if mnem in load_mnems and opers:
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == RISCV_OP_MEM:
                    mem_oper = oper
                    break
            dsts = [oper for oper in opers
                    if getattr(oper, "type", None) == RISCV_OP_REG]
            if mem_oper is None or not dsts:
                return self._side_effect(va, mnem, opers)
            mem = self._expr_for_oper(insn, mem_oper)
            dst = self._expr_for_oper(insn, dsts[0])
            if dst is None or mem is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=mem, address=va,
                              mnemonic=mnem)

        # Stores: sw/sb/sh/sd src, disp(rs) -> mem = src
        store_mnems = ("sw", "sb", "sh", "sd")
        if mnem in store_mnems and opers:
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == RISCV_OP_MEM:
                    mem_oper = oper
                    break
            srcs = [oper for oper in opers
                    if getattr(oper, "type", None) == RISCV_OP_REG]
            if mem_oper is None or not srcs:
                return self._side_effect(va, mnem, opers)
            mem = self._expr_for_oper(insn, mem_oper)
            src = self._expr_for_oper(insn, srcs[0])
            if mem is None or src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=mem, source=src, address=va,
                              mnemonic=mnem)

        # nop -> benign side-effect so instruction count is preserved.
        if mnem in ("nop",):
            return self._side_effect(va, mnem, opers)

        # Everything else stays visible (branches/compare/CSR/syscall/FPU).
        return self._side_effect(va, mnem, opers)

    def _side_effect(self, va: int, mnem: str, opers):
        from dec_engine.dec_impl.ir.effects import SideEffect
        from dec_engine.dec_impl.ir.expression import Var

        return SideEffect(
            operands=[Var(f"<{getattr(o, 'reg', getattr(o, 'imm', o))}>")
                      for o in opers],
            address=va, mnemonic=mnem)

    def _terminates(self, ir) -> bool:
        from dec_engine.dec_impl.ir.effects import Call, ReturnInstruction
        return isinstance(ir, (Call, ReturnInstruction))

    def _is_branch_mnem(self, mnem: str) -> bool:
        """RISC-V branch-like mnemonics (conditional + unconditional).

        Includes the call mnemonics ``jal``/``jalr`` so their resolved target
        becomes a landing block and a CFG edge (matching the PPC translator,
        where call targets are wired as edges too). ``ret`` is excluded
        (return, no onward edge).
        """
        first = mnem.split(".")[0]
        return first in (
            "j",        # jal x0, off (unconditional jump)
            "jal", "jalr",
            "beq", "bne", "blt", "bge", "bltu", "bgeu",
            "bnez", "beqz", "blez", "bgez", "bltz", "bgtz",
        )

    def _is_cond_branch(self, mnem: str) -> bool:
        """True for RISC-V *conditional* branch mnemonics (those with a
        fall-through / not-taken next instruction).

        Unconditional jumps (``j``), calls and returns are excluded — a call's
        onward edge is its return site, an unconditional jump has no fall-through.
        """
        first = mnem.split(".")[0]
        return first in (
            "beq", "bne", "blt", "bge", "bltu", "bgeu",
            "bnez", "beqz", "blez", "bgez", "bltz", "bgtz",
        )

    def _op_branches(self, insn):
        """For branch-like insns, return [(target_va, 'cond'|'uncond'), ...].

        RISC-V branch immediates are PC-relative signed offsets. capstone
        reports them as an IMM operand; the absolute target is
        ``insn.address + imm``. Conditional branches are tagged ``'cond'`` so
        the caller also wires the fall-through (not-taken) edge; unconditional
        jumps / calls are tagged ``'uncond'`` (no fall-through — a call's
        continuation is its return site, handled separately).
        """
        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        if not self._is_branch_mnem(mnem):
            return []
        off = None
        for oper in getattr(insn, "operands", []) or []:
            if getattr(oper, "type", None) == RISCV_OP_IMM:
                off = getattr(oper, "imm", None)
                break
        if off is None:
            return []  # indirect jalr — dynamic target, wired as Call only
        target = (insn.address + int(off)) & self._mask()
        tag = "cond" if self._is_cond_branch(mnem) else "uncond"
        return [(target, tag)]

    # ── block building ──

    def translate(self, funcva: int, name: str = ""):
        """Lift a whole RISC-V function into a per-instruction BlockGraph."""
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        try:
            fblocks = self.vw.getFunctionBlocks(funcva)
        except Exception as exc:
            raise RiscvTranslatorError(
                f"getFunctionBlocks({funcva:x}) failed: {exc}")
        if not fblocks:
            raise RiscvTranslatorError(
                f"no code blocks for function {funcva:x}")

        # Decode all instructions from the function's code regions.
        ir_seq = []
        for (start, size, _fva) in sorted(fblocks):
            for va, insn in self._decode(start, size):
                ir_seq.append((va, self._lift(va, insn), insn))

        if not ir_seq:
            raise RiscvTranslatorError(
                f"no RISC-V instructions decoded for {funcva:x}")

        # Determine block boundary addresses: entry + after every terminating
        # instruction (call/return), plus every resolved branch target, plus the
        # fall-through (not-taken) destination of every conditional branch —
        # without it the alternate path has no distinct block to sink the edge.
        starts = {funcva}
        for i in range(len(ir_seq) - 1):
            if self._terminates(ir_seq[i][1]):  # call/return
                starts.add(ir_seq[i + 1][0])
        branch_targets = set()
        cond_fallthroughs = set()
        for (_va, _ir, insn) in ir_seq:
            mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
            for (tva, tag) in self._op_branches(insn):
                branch_targets.add(tva)
                if tag == "cond":
                    cond_fallthroughs.add(
                        _va + (getattr(insn, "size", 4) or 4))
        starts = sorted({s for s in starts | branch_targets | cond_fallthroughs
                         if s >= funcva})

        blocks: Dict[int, BasicBlock] = {}
        for sva in starts:
            blocks[sva] = BasicBlock(addr=sva, label=f"bb_{sva:x}",
                                     is_entry=(sva == funcva))

        first = starts[0]
        cur = first
        owner_of: Dict[int, "BasicBlock"] = {}
        for (va, ir, _insn) in ir_seq:
            owner = max([s for s in starts if s <= va], default=first)
            if owner != cur:
                cur = owner
            blocks[cur].instructions.append(ir)
            owner_of[va] = blocks[cur]

        from dec_engine.dec_impl.ir.effects import ReturnInstruction as _RI

        def _add_edge(src_bb, tgt_bb):
            """Wire a control-flow edge src_bb -> tgt_bb (dedup)."""
            if src_bb is None or tgt_bb is None or src_bb is tgt_bb:
                return
            if tgt_bb not in src_bb.successors:
                src_bb.successors.append(tgt_bb)
            if src_bb not in tgt_bb.predecessors:
                tgt_bb.predecessors.append(src_bb)

        for (va, ir, insn) in ir_seq:
            src_bb = owner_of.get(va)
            if src_bb is None:
                continue
            # Taken-target edge(s): unconditional jump / call target or the
            # branch's jump-through edge.
            for (tva, tag) in self._op_branches(insn):
                _add_edge(src_bb, blocks.get(tva))
                # Conditional branch ALSO falls through to the not-taken
                # next instruction → wire that fall-through edge so the
                # if/else alternate path is reachable.
                if tag == "cond":
                    nxt_va = va + (getattr(insn, "size", 4) or 4)
                    _add_edge(src_bb, owner_of.get(nxt_va))
            # A Call's continuation (return site) is the next instruction —
            # wire it so the caller path after `jal` stays reachable.
            if self._terminates(ir) and not isinstance(ir, _RI):
                nxt_va = va + (getattr(insn, "size", 4) or 4)
                _add_edge(src_bb, owner_of.get(nxt_va))

        entry_bb = blocks.get(funcva) or min(blocks.values(),
                                             key=lambda b: b.addr)
        return BlockGraph(entry_block=entry_bb, blocks=blocks,
                          name=name or f"func_{funcva:x}")
