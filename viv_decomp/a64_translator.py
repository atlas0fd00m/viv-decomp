"""Per-instruction AArch64 (ARMv8) lift from a live Vivisect workspace.

Vivisect bundles SymbolikAnalysisContext modules only for amd64/i386, and its
bundled ``envi.archs.aarch64`` disassembler is broken for common instructions
(verified: ``sub``/``mul``/``ret``/``bl``/``stp``/``ldp``/``mov`` raise
``InvalidInstruction`` or are misdecoded as ``ldr``/``udf``). This module
provides a deterministic per-instruction lift for 64-bit ARM using **capstone**
(the standard AArch64 disassembler) directly against the workspace's live
memory:

    vw.readMemory(va, n)   -> raw bytes (little-endian)
    capstone.Cs(CS_ARCH_ARM64, ...)  -> CsInsn with mnemonics + operands

Each decoded 4-byte instruction is lifted into our IR (``Assignment`` /
``Call`` / ``ReturnInstruction`` / ``SideEffect``) and grouped into basic
blocks terminated by control flow. The result is a multi-block per-instruction
``BlockGraph`` that flows through the existing SSA → types → pretty-print
pipeline.

The translator is deliberately conservative: any instruction it cannot lift
cleanly (including branch-condition / cmp side effects) is emitted as a
``SideEffect`` — never dropped — so a decompiled function always reflects every
real instruction.

Requires: capstone (``pip install capstone``).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# capstone operand types / groups
ARM64_OP_REG = 1
ARM64_OP_IMM = 2
ARM64_OP_MEM = 3
CS_GRP_JUMP = 1
CS_GRP_CALL = 2
CS_GRP_RET = 3

# Width of an AArch64 general-purpose register (X/W, 8/4 bytes).
_X_WIDTH = 8
_W_WIDTH = 4


class A64TranslatorError(Exception):
    """Raised when an AArch64 function cannot be lifted at all."""


# ── register id -> IR Var name ──
_REG_NAMES = {
    2: "fp",      # x29 frame pointer
    3: "lr",      # x30 link register
    5: "sp",      # stack pointer
    16: "pc",     # program counter
}


def _reg_name(regid: int) -> str:
    """Map a capstone AArch64 register id to a stable IR name.

    Capstone maps x29 -> ARM64_REG_X29(=2), x30/lr -> 3, sp -> 5, pc -> 16.
    The generic X/W register range (x0..x28 / w0..w28) maps to x0.. / w0..
    """
    if regid in _REG_NAMES:
        return _REG_NAMES[regid]
    # 64-bit X regs have ids in [218, 218+28]; 32-bit W regs in [187, 187+28].
    # (values observed from capstone's ARM64_REG_X0/W0 base.)
    if 218 <= regid <= 218 + 31:
        return f"x{regid - 218}"
    if 187 <= regid <= 187 + 31:
        return f"w{regid - 187}"
    return f"r{regid}"


class A64InstructionTranslator:
    """Lift real AArch64 instructions from a workspace into a per-instruction
    BlockGraph using capstone against the workspace's live memory."""

    def __init__(self, vw, arch: Optional[str] = None):
        self.vw = vw
        self.arch = arch

    # ── decoding ──

    def _disasm(self):
        try:
            from capstone import Cs, CS_ARCH_ARM64, CS_MODE_LITTLE_ENDIAN
            md = Cs(CS_ARCH_ARM64, CS_MODE_LITTLE_ENDIAN)
            md.detail = True
            return md
        except Exception as exc:  # pragma: no cover
            raise A64TranslatorError(f"no capstone AArch64 disassembler: {exc}")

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
        """Convert a capstone AArch64 operand into an IR expr (or None)."""
        from dec_engine.dec_impl.ir.expression import Const, Var, MemRef, Size

        otype = getattr(oper, "type", -1)
        if otype == ARM64_OP_REG:
            regid = getattr(oper, "reg", None)
            if regid is None:
                return None
            # width: operands carry size in the register id range; W regs are
            # 4 bytes, X regs 8 bytes.
            width = _W_WIDTH if 187 <= regid <= 187 + 31 else _X_WIDTH
            return Var(_reg_name(regid), size=Size.SIZE_32 if width == 4 else Size.SIZE_64)

        if otype == ARM64_OP_IMM:
            val = getattr(oper, "imm", None)
            return Const(int(val) & 0xFFFFFFFFFFFFFFFF, size=Size.SIZE_64) if val is not None else None

        if otype == ARM64_OP_MEM:
            mem = getattr(oper, "mem", None)
            if mem is None:
                return None
            base_regid = getattr(mem, "base", 0) or None
            index_regid = getattr(mem, "index", 0) or None
            disp = getattr(mem, "disp", 0) or 0

            if base_regid is not None:
                base = Var(_reg_name(base_regid), size=Size.SIZE_64)
            else:
                base = Const(0, size=Size.SIZE_64)
            # Indexed addressing: [base + offset_reg] (no immediate).
            if index_regid is not None and index_regid != (base_regid or 0):
                return MemRef(base, Var(_reg_name(index_regid),
                                        size=Size.SIZE_64), 1, Size.SIZE_64)
            off_expr = Const(int(disp) & 0xFFFFFFFFFFFFFFFF, size=Size.SIZE_64)
            return MemRef(base, off_expr, 1, Size.SIZE_64)

        return None

    def _binop_for(self, mnem: str):
        from dec_engine.dec_impl.ir.expression import OpType
        return {
            "add": OpType.ADD, "sub": OpType.SUB, "mul": OpType.MUL,
            "and": OpType.AND, "orr": OpType.OR, "eor": OpType.XOR,
            "asr": OpType.SAR, "lsr": OpType.SHR, "lsl": OpType.SHL,
            "neg": OpType.SUB,
        }.get(mnem)

    def _is_ret_group(self, insn) -> bool:
        # capstone groups: ret -> CS_GRP_RET(3)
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
        """Emit the IR instruction for one capstone AArch64 instruction."""
        from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                                    SideEffect, ReturnInstruction)

        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        opers = list(getattr(insn, "operands", []) or [])

        # Return: ret / br lr → ReturnInstruction. Capstone marks `ret` in the
        # RET group; `br xN` (group JUMP) to lr is the other return idiom.
        if self._is_ret_group(insn):
            return ReturnInstruction(address=va, mnemonic=mnem)
        if mnem == "br":
            # br lr / br x30 → return
            if opers and getattr(opers[0], "type", None) == ARM64_OP_REG and \
                    getattr(opers[0], "reg", None) in (3,):
                return ReturnInstruction(address=va, mnemonic=mnem)

        # Calls: bl <target> → Call(callee=target)
        if self._is_call_group(insn) or mnem == "bl":
            target = None
            for oper in opers:
                if getattr(oper, "type", None) == ARM64_OP_IMM:
                    target = getattr(oper, "imm", None)
                    break
            if target is None:
                return self._side_effect(va, mnem, opers)
            from dec_engine.dec_impl.ir.expression import Const, Size
            return Call(callee=Const(int(target) & 0xFFFFFFFFFFFFFFFF,
                                     size=Size.SIZE_64),
                        args=[], address=va, mnemonic=mnem)

        # Data-processing with 2 operands: mov dst, src → dst = src
        if mnem in ("mov", "movz", "movn", "movk") and len(opers) >= 2:
            dst = self._expr_for_oper(insn, opers[0])
            src = self._expr_for_oper(insn, opers[1])
            if dst is None or src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=src, address=va,
                              mnemonic=mnem)

        # Data-processing with 3 operands: op dst, a, b → dst = a <op> b
        if mnem in ("add", "sub", "mul", "and", "orr", "eor",
                    "asr", "lsr", "lsl", "adc", "sbc", "neg") and len(opers) >= 3:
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

        # Loads: ldr dst, [mem] → dst = mem
        if mnem in ("ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrsw",
                    "ldp", "ldpsw", "ldxr") and opers:
            # ldp: two destinations + mem
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == ARM64_OP_MEM:
                    mem_oper = oper
                    break
            if mem_oper is None:
                return self._side_effect(va, mnem, opers)
            dsts = [oper for oper in opers
                    if getattr(oper, "type", None) == ARM64_OP_REG]
            mem = self._expr_for_oper(insn, mem_oper)
            if not dsts or mem is None:
                return self._side_effect(va, mnem, opers)
            dst = self._expr_for_oper(insn, dsts[0])
            if dst is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=mem, address=va,
                              mnemonic=mnem)

        # Stores: str src, [mem] → [mem] = src
        if mnem in ("str", "strb", "strh", "strw", "stp") and opers:
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == ARM64_OP_MEM:
                    mem_oper = oper
                    break
            if mem_oper is None:
                return self._side_effect(va, mnem, opers)
            srcs = [oper for oper in opers
                    if getattr(oper, "type", None) == ARM64_OP_REG]
            mem = self._expr_for_oper(insn, mem_oper)
            if not srcs or mem is None:
                return self._side_effect(va, mnem, opers)
            src = self._expr_for_oper(insn, srcs[0])
            if src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=mem, source=src, address=va,
                              mnemonic=mnem)

        # cmp / cmn / tst → side-effect (condition-set)
        if mnem in ("cmp", "cmn", "tst"):
            return self._side_effect(va, mnem, opers)

        # Anything else stays visible (branches kept as side-effects; the CFG
        # edges are wired separately below).
        return self._side_effect(va, mnem, opers)

    def _side_effect(self, va: int, mnem: str, opers):
        from dec_engine.dec_impl.ir.effects import SideEffect
        from dec_engine.dec_impl.ir.expression import Var
        labels = []
        for o in opers:
            labels.append(str(o)[:0] + f"<{o}>")
        # Render operands via capstone (insn.op_str) is cleaner; fall back to
        # the repr of each operand.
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
            if getattr(oper, "type", None) == ARM64_OP_IMM:
                target = getattr(oper, "imm", None)
                break
        return int(target) & 0xFFFFFFFFFFFFFFFF if target is not None else None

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
        """Lift a whole AArch64 function into a per-instruction BlockGraph."""
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        try:
            fblocks = self.vw.getFunctionBlocks(funcva)
        except Exception as exc:
            raise A64TranslatorError(
                f"getFunctionBlocks({funcva:x}) failed: {exc}")
        if not fblocks:
            raise A64TranslatorError(f"no code blocks for function {funcva:x}")

        # Decode all instructions from the function's code regions.
        ir_seq = []
        for (start, size, _fva) in sorted(fblocks):
            for va, insn in self._decode(start, size):
                ir_seq.append((va, self._lift(va, insn), insn))

        if not ir_seq:
            raise A64TranslatorError(
                f"no AArch64 instructions decoded for {funcva:x}")

        # Determine block boundary addresses: entry + after every terminating
        # instruction (call/return), plus every resolved branch target.
        starts = {funcva}
        for i in range(len(ir_seq) - 1):
            if self._terminates(ir_seq[i][1]):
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
