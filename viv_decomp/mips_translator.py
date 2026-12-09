"""Per-instruction MIPS (32-bit) lift from a live Vivisect workspace.

Vivisect bundles SymbolikAnalysisContext modules only for amd64/i386 and does
not ship an ``envi.archs.mips`` disassembler at all (its ELF parser rejects
``e_machine == 8`` / MIPS as "Unsupported Architecture"). To decompile real
MIPS code we therefore use **capstone** (already a dependency, the standard
MIPS disassembler) directly against the workspace's live memory:

    vw.readMemory(va, n)        -> raw bytes (endianness set by the arch)
    capstone.Cs(CS_ARCH_MIPS, CS_MODE_<MIPS32> | CS_MODE_<BIG|LITTLE>_ENDIAN)
                                -> CsInsn with mnemonics + operands

Each decoded 4-byte instruction is lifted into our IR (``Assignment`` /
``Call`` / ``ReturnInstruction`` / ``SideEffect``) and grouped into basic
blocks terminated by control flow. The result is a multi-block per-instruction
``BlockGraph`` that flows through the existing SSA -> types -> pretty-print
pipeline.

MIPS calling convention (o32 ABI): $a0..$a3 argument regs, $v0/$v1 return
regs, $ra link register, $sp stack pointer, $gp global pointer. Capstone's
register IDs match the ISA names (``$zero`` = 0, ``$at`` = 1, ... ``$sp`` = 29,
``$ra`` = 31) so we map them directly.

The translator is deliberately conservative: any instruction it cannot lift
cleanly (including branch-condition / cmp side effects) is emitted as a
``SideEffect`` -- never dropped -- so a decompiled function always reflects
every real instruction.

Requires: capstone (``pip install capstone``).

Supported arch names (normalized lower): mips, mipsel, mips-be, mips-le.
The endianness of the encoded bytes is derived from the arch name
(documented Vivisect alias convention): *-be / plain mips -> big-endian,
*-le / mipsel -> little-endian.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# capstone MIPS operand types / groups (same CS_OP_* / CS_GRP_* numbering).
MIPS_OP_REG = 1
MIPS_OP_IMM = 2
MIPS_OP_MEM = 3
CS_GRP_JUMP = 1
CS_GRP_CALL = 2
CS_GRP_RET = 3


class MipsTranslatorError(Exception):
    """Raised when a MIPS function cannot be lifted at all."""


# MIPS general-purpose register names by ISA index (capstone uses this exact
# numbering: reg 0 = $zero ... reg 31 = $ra).
_MIPS_GPR = [
    "zero", "at", "v0", "v1", "a0", "a1", "a2", "a3",
    "t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7",
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7",
    "t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra",
]

# Special / named regs capstone reports (they overlap GPR indices for the
# same names; keep explicit aliases for clarity).
_REG_ALIAS = {
    1: "at",
    31: "ra",
    32: "fp",      # $fp / $s8 (frame pointer)
    45: "hi",
    46: "lo",
}


def _reg_name(regid: int) -> str:
    """Map a capstone MIPS register id to a stable IR name.

    GPR ids 0..31 map to the ISA names ($zero..$ra). The frame pointer
    ($fp/$s8) is capstone reg 32; hi/lo are 45/46.
    """
    if regid == 1:
        return "at"
    if 0 <= regid <= 31:
        return _MIPS_GPR[regid]
    if regid == 32:
        return "fp"
    if regid == 45:
        return "hi"
    if regid == 46:
        return "lo"
    return f"r{regid}"


# Width of MIPS32 GPRs.
_MIPS_WIDTH = 4


class MipsInstructionTranslator:
    """Lift real MIPS instructions from a workspace into a per-instruction
    BlockGraph using capstone against the workspace's live memory."""

    def __init__(self, vw, arch: Optional[str] = None):
        self.vw = vw
        self.arch = arch

    # ── endianness ──

    def _is_big_endian(self) -> bool:
        """Derive endianness from the arch name (default big-endian).

        Little-endian aliases: ``mipsel`` (suffix "el"), ``mips-le``,
        ``mipsle``, ``little``. Note "mipsel" ends in "el", NOT "le".
        """
        arch = (self.arch or "").lower()
        if "little" in arch:
            return False
        if arch in ("mipsel", "mipsle", "mips-little", "le", "mips-le"):
            return False
        return True

    # ── decoding ──

    def _disasm(self):
        import capstone

        mode = capstone.CS_MODE_MIPS32
        if self._is_big_endian():
            mode |= capstone.CS_MODE_BIG_ENDIAN
        else:
            mode |= capstone.CS_MODE_LITTLE_ENDIAN
        try:
            md = capstone.Cs(capstone.CS_ARCH_MIPS, mode)
            md.detail = True
            return md
        except Exception as exc:  # pragma: no cover
            raise MipsTranslatorError(f"no capstone MIPS disassembler: {exc}")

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

    def _expr_for_oper(self, insn, oper) -> Optional["Expression"]:
        """Convert a capstone MIPS operand into an IR expr (or None)."""
        from dec_engine.dec_impl.ir.expression import Const, Var, MemRef, Size

        otype = getattr(oper, "type", -1)
        if otype == MIPS_OP_REG:
            regid = getattr(oper, "reg", None)
            if regid is None:
                return None
            return Var(_reg_name(regid), size=Size.SIZE_32)

        if otype == MIPS_OP_IMM:
            val = getattr(oper, "imm", None)
            if val is None:
                return None
            return Const(int(val) & 0xFFFFFFFF, size=Size.SIZE_32)

        if otype == MIPS_OP_MEM:
            mem = getattr(oper, "mem", None)
            if mem is None:
                return None
            base_regid = getattr(mem, "base", 0) or None
            disp = getattr(mem, "disp", 0) or 0

            if base_regid is not None:
                base = Var(_reg_name(base_regid), size=Size.SIZE_32)
            else:
                base = Const(0, size=Size.SIZE_32)
            off_expr = Const(int(disp) & 0xFFFFFFFF, size=Size.SIZE_32)
            return MemRef(base, off_expr, 1, Size.SIZE_32)

        return None

    def _binop_for(self, mnem: str):
        from dec_engine.dec_impl.ir.expression import OpType

        return {
            "add": OpType.ADD, "addiu": OpType.ADD, "addu": OpType.ADD,
            "sub": OpType.SUB, "subu": OpType.SUB,
            "mul": OpType.MUL, "mult": OpType.MUL,
            "and": OpType.AND, "andi": OpType.AND,
            "or": OpType.OR, "ori": OpType.OR,
            "xor": OpType.XOR, "xori": OpType.XOR,
            "nor": OpType.NOT,
            "sll": OpType.SHL, "sllv": OpType.SHL,
            "srl": OpType.SHR, "srlv": OpType.SHR,
            "sra": OpType.SAR, "srav": OpType.SAR,
            "neg": OpType.SUB, "negu": OpType.SUB,
        }.get(mnem)

    def _is_ret_group(self, insn) -> bool:
        try:
            return CS_GRP_RET in insn.groups
        except Exception:
            return False

    def _is_call_group(self, insn) -> bool:
        try:
            return CS_GRP_CALL in insn.groups
        except Exception:
            return False

    def _is_jump_group(self, insn) -> bool:
        try:
            return CS_GRP_JUMP in insn.groups
        except Exception:
            return False

    def _lift(self, va: int, insn) -> object:
        """Emit the IR instruction for one capstone MIPS instruction."""
        from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                                    SideEffect,
                                                    ReturnInstruction)

        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        opers = list(getattr(insn, "operands", []) or [])

        # Return: jr $ra / jr $31 -> ReturnInstruction (canonical MIPS return).
        # capstone marks `jr` in the JUMP group; if its target is $ra it's a
        # return, otherwise it's an indirect jump (kept as side-effect).
        if self._is_ret_group(insn):
            return ReturnInstruction(address=va, mnemonic=mnem)
        if mnem in ("jr", "jr.hb"):
            if opers and getattr(opers[0], "type", None) == MIPS_OP_REG and \
                    getattr(opers[0], "reg", None) in (31, 32):  # $ra / $fp
                return ReturnInstruction(address=va, mnemonic=mnem)

        # Calls: jal/jalr -> Call(callee=target). jal has an immediate
        # absolute target; jalr uses a register (resolved indirectly).
        if self._is_call_group(insn) or mnem in ("jal", "jalr", "jalr.hb"):
            target = None
            for oper in opers:
                if getattr(oper, "type", None) == MIPS_OP_IMM:
                    target = getattr(oper, "imm", None)
                    break
            if target is None:
                # jalr $reg: indirect call — target is the register operand.
                indirect = None
                for oper in opers:
                    if getattr(oper, "type", None) == MIPS_OP_REG:
                        indirect = self._expr_for_oper(insn, oper)
                        break
                if indirect is None:
                    return self._side_effect(va, mnem, opers)
                return Call(callee=indirect, args=[], address=va, mnemonic=mnem)
            from dec_engine.dec_impl.ir.expression import Const, Size
            return Call(callee=Const(int(target) & 0xFFFFFFFF,
                                     size=Size.SIZE_32),
                        args=[], address=va, mnemonic=mnem)

        # Data-processing with 2 operands: mov dst, src -> dst = src
        # MIPS uses `or $dst, $zero, $src` or `addu $dst, $zero, $src` for
        # register moves; `li`/`lui` load immediates.
        if mnem in ("li", "la", "lui") and opers:
            if len(opers) >= 2:
                dst = self._expr_for_oper(insn, opers[0])
                src = self._expr_for_oper(insn, opers[1])
                if dst is None or src is None:
                    return self._side_effect(va, mnem, opers)
                return Assignment(destination=dst, source=src, address=va,
                                  mnemonic=mnem)
            return self._side_effect(va, mnem, opers)

        # Move idiom: or $dst, $zero, $src / addu $dst, $zero, $src /
        # ori/andi/xori $dst, $zero, imm.
        if mnem in ("or", "addu", "addiu", "add", "xor", "nor", "and",
                    "ori", "andi", "xori") and len(opers) >= 3:
            dst = self._expr_for_oper(insn, opers[0])
            a = self._expr_for_oper(insn, opers[1])
            b = self._expr_for_oper(insn, opers[2])
            # register move: dst = $zero <op> src  -> dst = src
            if a is not None and getattr(a, "name", "") == "zero":
                if dst is None or b is None:
                    return self._side_effect(va, mnem, opers)
                return Assignment(destination=dst, source=b, address=va,
                                  mnemonic=mnem)
            if b is not None and getattr(b, "name", "") == "zero":
                if dst is None or a is None:
                    return self._side_effect(va, mnem, opers)
                return Assignment(destination=dst, source=a, address=va,
                                  mnemonic=mnem)

        # General 3-operand arithmetic: op dst, a, b -> dst = a <op> b
        if len(opers) >= 3:
            binop_mnems = ("add", "addiu", "addu", "sub", "subu", "mul",
                           "and", "andi", "or", "ori", "xor", "xori",
                           "nor", "sll", "sllv", "srl", "srlv", "sra",
                           "srav")
            if mnem in binop_mnems:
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

        # Loads: lw/lb/lh/lbu/lhu/lwl/lwr/lwu dst, [mem] -> dst = mem
        if mnem in ("lw", "lb", "lh", "lbu", "lhu", "lwl", "lwr", "lwu",
                    "ld", "lwu", "lrd") and opers:
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == MIPS_OP_MEM:
                    mem_oper = oper
                    break
            if mem_oper is None:
                return self._side_effect(va, mnem, opers)
            dsts = [oper for oper in opers
                    if getattr(oper, "type", None) == MIPS_OP_REG]
            mem = self._expr_for_oper(insn, mem_oper)
            if not dsts or mem is None:
                return self._side_effect(va, mnem, opers)
            dst = self._expr_for_oper(insn, dsts[0])
            if dst is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=mem, address=va,
                              mnemonic=mnem)

        # Stores: sw/sb/sh/swl/swr dst, [mem] -> [mem] = dst
        if mnem in ("sw", "sb", "sh", "swl", "swr", "sd") and opers:
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == MIPS_OP_MEM:
                    mem_oper = oper
                    break
            if mem_oper is None:
                return self._side_effect(va, mnem, opers)
            srcs = [oper for oper in opers
                    if getattr(oper, "type", None) == MIPS_OP_REG]
            mem = self._expr_for_oper(insn, mem_oper)
            if not mem is None and srcs:
                src = self._expr_for_oper(insn, srcs[0])
                if src is None:
                    return self._side_effect(va, mnem, opers)
                return Assignment(destination=mem, source=src, address=va,
                                  mnemonic=mnem)
            return self._side_effect(va, mnem, opers)

        # nop -> preserve as a benign side-effect? nop is a no-op: emit it
        # so instruction count is preserved.
        if mnem in ("nop", "break"):
            return self._side_effect(va, mnem, opers)

        # Anything else stays visible (branches kept as side-effects; the CFG
        # edges are wired separately below).
        return self._side_effect(va, mnem, opers)

    def _side_effect(self, va: int, mnem: str, opers):
        from dec_engine.dec_impl.ir.effects import SideEffect
        from dec_engine.dec_impl.ir.expression import Var

        return SideEffect(
            operands=[Var(f"<{getattr(o, 'reg', getattr(o, 'imm', o))}>")
                      for o in opers],
            address=va, mnemonic=mnem)

    def _terminates(self, ir) -> bool:
        from dec_engine.dec_impl.ir.effects import Branch, Call, ReturnInstruction
        return isinstance(ir, (Call, ReturnInstruction, Branch))

    def _branch_target(self, insn) -> Optional[int]:
        """Absolute branch target for a branch/call instruction (or None)."""
        target = None
        for oper in getattr(insn, "operands", []) or []:
            if getattr(oper, "type", None) == MIPS_OP_IMM:
                # MIPS branch immediates are PC-relative offsets, but the
                # branch mnemonic (beq/bne/b/bal) encodes an absolute target
                # when the assembler computed it; capstone reports the
                # resolved absolute target as an IMM operand.
                target = getattr(oper, "imm", None)
                break
        return int(target) & 0xFFFFFFFF if target is not None else None

    def _op_branches(self, insn):
        """For branch-like insns, return [(target_va, 'cond'|'uncond'), ...]."""
        if not (self._is_call_group(insn) or self._is_jump_group(insn) or
                self._is_ret_group(insn)):
            return []
        brs = []
        tgt = self._branch_target(insn)
        if tgt is not None:
            brs.append((tgt, "uncond"))
        return brs

    # ── block building ──

    def translate(self, funcva: int, name: str = "") -> "BlockGraph":
        """Lift a whole MIPS function into a per-instruction BlockGraph."""
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        try:
            fblocks = self.vw.getFunctionBlocks(funcva)
        except Exception as exc:
            raise MipsTranslatorError(
                f"getFunctionBlocks({funcva:x}) failed: {exc}")
        if not fblocks:
            raise MipsTranslatorError(f"no code blocks for function {funcva:x}")

        # Decode all instructions from the function's code regions.
        ir_seq = []
        for (start, size, _fva) in sorted(fblocks):
            for va, insn in self._decode(start, size):
                ir_seq.append((va, self._lift(va, insn), insn))

        if not ir_seq:
            raise MipsTranslatorError(
                f"no MIPS instructions decoded for {funcva:x}")

        # Determine block boundary addresses: entry + after every terminating
        # instruction (call/return), plus every resolved branch target.
        starts = {funcva}
        for i in range(len(ir_seq) - 1):
            if self._terminates(ir_seq[i][1]):  # call/return/branch
                starts.add(ir_seq[i + 1][0])
        branch_targets = set()
        for (_va, _ir, insn) in ir_seq:
            for (tva, _t) in self._op_branches(insn):
                branch_targets.add(tva)
        starts = sorted({s for s in starts | branch_targets if s >= funcva})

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
        for (va, ir, insn) in ir_seq:
            src_bb = owner_of.get(va)
            if src_bb is None:
                continue
            for (tva, _t) in self._op_branches(insn):
                if isinstance(ir, _RI):
                    continue
                tgt_bb = blocks.get(tva)
                if tgt_bb is None:
                    continue
                if src_bb is not tgt_bb and tgt_bb not in src_bb.successors:
                    src_bb.successors.append(tgt_bb)
                if src_bb not in tgt_bb.predecessors:
                    tgt_bb.predecessors.append(src_bb)

        entry_bb = blocks.get(funcva) or min(blocks.values(),
                                             key=lambda b: b.addr)
        return BlockGraph(entry_block=entry_bb, blocks=blocks,
                          name=name or f"func_{funcva:x}")
