"""Per-instruction ARM lift from a live Vivisect workspace.

Vivisect bundles SymbolikAnalysisContext modules only for amd64/i386, and for
ARM ``getFunctionGraph`` yields a single code-block node for many functions, so
the structural fallback produces a one-block skeleton (see wiki / PR#48).
This module provides a deterministic, emulation-free per-instruction lift for
32-bit ARM using the ``envi.archs.arm.ArmDisasm`` decoders directly against the
workspace's live memory:

    vw.readMemory(va, n)   -> raw bytes
    ArmDisasm().disasm()   -> ArmOpcode (mnemonic + operands)
    op.getBranches()       -> ((target_va, bflags), ...) for control flow

Each decoded instruction is lifted into our IR (``Assignment`` / ``Call`` /
``Branch`` / ``ReturnInstruction`` / ``SideEffect``) and grouped into basic
blocks terminated by branches. The result is a multi-block per-instruction
``BlockGraph`` that flows through the existing SSA → types → pretty-print
pipeline.

The translator is deliberately conservative: any instruction it cannot map
cleanly is emitted as a ``SideEffect`` (raw mnemonic + operands), never dropped,
so a decompiled function always reflects every real instruction.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# envi branch flag values (see envi.const / __init__).
BR_FALL = 0x10   # fallthrough edge
BR_PROC = 0x1    # procedural (call target)
BR_COND = 0x2    # conditional edge
BR_DEREF = 0x4   # indirect / deref edge
ARCH_MASK = 0xFFFF0000  # arch bits that mask the branch flags

# Mnemonic groups lifted to specific IR shapes.
_LDR = {"ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrd", "ldm", "ldmia",
        "ldmfd"}
_STR = {"str", "strb", "strh", "strd", "stm", "stmdb", "stmia", "stmfd"}
_ARITH3 = {"add", "adc", "sub", "sbc", "rsb", "rsc", "mul", "mla", "and",
           "orr", "eor", "bic", "asr", "lsl", "lsr", "ror", "rrx"}
_ARITH2 = {"mov", "movs", "movw", "mvn", "muls", "sxtb", "sxth", "uxtb",
           "uxth", "clz", "rbit"}
_CALL = {"bl", "blx"}
_COND = {"cmp", "cmn", "tst", "teq"}
_RETURN = {"bx", "blx", "pop", "pop.w"}
_BRANCH = {"b", "b.w", "cbz", "cbnz"}


class ArmTranslatorError(Exception):
    """Raised when an ARM function cannot be lifted at all."""


class ArmInstructionTranslator:
    """Lift real ARM instructions from a workspace into a per-instruction BlockGraph.

    Decoding uses ``envi.archs.arm.ArmDisasm`` against the workspace's live
    memory so the CFG reflects real code, not a synthetic model. Thumb (16-bit)
    is not handled here; callers must detect and fall back to the structural
    path for Thumb.
    """

    def __init__(self, vw, arch: Optional[str] = None):
        self.vw = vw
        self.arch = arch

    # ── decoding ──

    def _disasm(self):
        try:
            from envi.archs.arm import ArmDisasm
            return ArmDisasm()
        except Exception as exc:  # pragma: no cover
            raise ArmTranslatorError(f"no ARM disassembler: {exc}")

    def _decode(self, start: int, size: int):
        """Decode instructions in [start, start+size); yield (va, op)."""
        dis = self._disasm()
        va = start
        end = start + size
        safe = max(size // 2, 1)
        n = 0
        while va < end and n < safe:
            try:
                raw = self.vw.readMemory(va, 4)
            except Exception:
                break
            if len(raw) < 4:
                break
            try:
                op = dis.disasm(raw, 0, va)
            except Exception:
                break
            if op.size <= 0:
                break
            yield va, op
            va += op.size
            n += 1

    # ── operand -> IR expression ──

    def _reg_name(self, reg: int) -> str:
        """Map an ARM register number to a name via the ARM register context."""
        try:
            from vivisect.impemu.platarch.arm import ArmRegisterContext
            ctx = ArmRegisterContext()
            return ctx.getRegisterName(int(reg))
        except Exception:  # pragma: no cover
            return f"r{int(reg)}"

    def _is_pc_oper(self, oper) -> bool:
        """True if a register operand addresses the PC (r15)."""
        reg = getattr(oper, "reg", None)
        if reg is None:
            return False
        cname = self._cname(oper)
        return cname in ("ArmRegOper", "ArmRegScalarOper", "ArmRegShiftRegOper",
                         "ArmRegShiftImmOper") and int(reg) == 15

    def _cname(self, oper) -> str:
        """The class name an operand identifies as (honors fake `cname` attr)."""
        return getattr(oper, "cname", None) or oper.__class__.__name__

    def _expr_for_oper(self, oper, va: int) -> Optional["Expression"]:
        """Convert an ARM operand into an IR Var / Const / MemRef (or None)."""
        from dec_engine.dec_impl.ir.expression import Const, Var, MemRef, Size

        cname = self._cname(oper)
        reg = getattr(oper, "reg", None)
        val = getattr(oper, "val", None)

        # Register operand.
        if cname in ("ArmRegOper", "ArmRegScalarOper", "ArmRegShiftRegOper",
                     "ArmRegShiftImmOper") and reg is not None:
            return Var(self._reg_name(reg), size=Size.SIZE_32)

        # Immediate / literal.
        if cname in ("ArmImmOper", "ArmPcOffsetOper") and val is not None:
            return Const(int(val) & 0xFFFFFFFF, size=Size.SIZE_32)
        if cname == "ArmPcOffsetOper":
            pcva = getattr(oper, "va", None)
            if pcva is not None:
                return Const(int(pcva) & 0xFFFFFFFF, size=Size.SIZE_32)

        # Memory operand [base + imm].
        if cname == "ArmImmOffsetOper":
            base_reg = getattr(oper, "base_reg", None)
            offset = getattr(oper, "offset", None)
            if base_reg is not None and base_reg >= 0:
                base = Var(self._reg_name(base_reg), size=Size.SIZE_32)
                off = Const((offset or 0) & 0xFFFFFFFF, size=Size.SIZE_32)
                return MemRef(base, off, 1, Size.SIZE_32)

        # Memory operand [base + offset_reg].
        if cname == "ArmRegOffsetOper":
            base_reg = getattr(oper, "base_reg", None)
            off_reg = getattr(oper, "offset_reg", None)
            if base_reg is not None and base_reg >= 0:
                base = Var(self._reg_name(base_reg), size=Size.SIZE_32)
                off = (Var(self._reg_name(off_reg), size=Size.SIZE_32)
                       if off_reg is not None and off_reg >= 0
                       else Const(0, size=Size.SIZE_32))
                return MemRef(base, off, 1, Size.SIZE_32)

        # Register list (push/pop): constant mask.
        if cname == "ArmRegListOper" and val is not None:
            return Const(int(val) & 0xFFFFFFFF, size=Size.SIZE_32)

        return None

    def _oper_rendered(self, oper) -> str:
        """Readable text for an ARM operand (register names, reg lists, consts)."""
        cname = self._cname(oper)
        try:
            if cname == "ArmRegListOper":
                regs = [self._reg_name(i)
                        for i in range(16) if (int(oper.val) & (1 << i))]
                return ", ".join(regs) or "[]"
            val = getattr(oper, "val", None)
            if val is not None and cname in ("ArmImmOper", "ArmPcOffsetOper"):
                return f"0x{int(val)&0xFFFFFFFF:x}"
            return str(oper)
        except Exception:
            return repr(oper)

    # ── instruction lift ──

    def _call_target(self, op, va: int) -> Optional["Expression"]:
        """Resolve a bl/blx target to an absolute address constant.

        getBranches() returns (target_va, bflags) pairs; the PROC (call)
        target is the one whose flags carry BR_PROC. Fall back to the last
        operand's PC-relative resolved addr.
        """
        from dec_engine.dec_impl.ir.expression import Const, Size
        for (tva, bflags) in self._op_branches(op):
            if bflags & BR_PROC:
                return Const(int(tva) & 0xFFFFFFFF, size=Size.SIZE_32)
        # fallback: last operand value (absolute)
        opers = getattr(op, "opers", []) or []
        if opers:
            expr = self._expr_for_oper(opers[-1], va)
            if expr is not None:
                return expr
        return Const(0, size=Size.SIZE_32)

    def _lift(self, va: int, op) -> object:
        """Emit the IR instruction for one decoded ArmOpcode."""
        from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                                    SideEffect, ReturnInstruction)

        mnem = (getattr(op, "mnem", "") or "").lower()
        opers = getattr(op, "opers", []) or []

        # Calls: bl / blx <target>  → Call(callee=target, args=[])
        if mnem in _CALL:
            return Call(callee=self._call_target(op, va), args=[],
                        address=va, mnemonic=mnem)

        # Returns: bx lr / blx lr / pop {...,pc} / mov pc,...
        if op.isReturn() or mnem in _RETURN:
            return ReturnInstruction(address=va, mnemonic=mnem)

        # Unconditional / conditional branches: b <target> / bne <target>
        if mnem in _BRANCH:
            # emit as side-effect that carries the branch condition in the
            # CFG; the actual edges are wired from op.getBranches() below.
            return self._side_effect(va, mnem, opers)

        # Loads: ldr dst, [mem]  → dst = mem
        if mnem in _LDR and len(opers) >= 2:
            dst = self._expr_for_oper(opers[0], va)
            mem = self._expr_for_oper(opers[1], va)
            if dst is None or mem is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=mem, address=va,
                              mnemonic=mnem)

        # Stores: str src, [mem]  → [mem] = src
        if mnem in _STR and len(opers) >= 2:
            mem = self._expr_for_oper(opers[-2], va)
            src = self._expr_for_oper(opers[-1], va)
            if mem is None or src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=mem, source=src, address=va,
                              mnemonic=mnem)

        # Data-processing with 2 operands: mov dst, src  →  dst = src
        if mnem in _ARITH2 and len(opers) >= 2:
            dst = self._expr_for_oper(opers[0], va)
            src = self._expr_for_oper(opers[1], va)
            # Writing to PC (r15) is control flow, not a data move. The common
            # return idiom `mov pc, lr` (and `movs pc, lr`, `mov pc, rN`) jumps
            # to the return address — lift it as a Return so the function
            # terminates correctly instead of treating the write as `pc = lr`.
            if self._is_pc_oper(opers[0]):
                return ReturnInstruction(address=va, mnemonic=mnem)
            if dst is None or src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=src, address=va,
                              mnemonic=mnem)

        # Data-processing with 3 operands: op dst, a, b  →  dst = a <op> b
        if mnem in _ARITH3 and len(opers) >= 3:
            from dec_engine.dec_impl.ir.expression import BinOp
            dst = self._expr_for_oper(opers[0], va)
            a = self._expr_for_oper(opers[1], va)
            b = self._expr_for_oper(opers[2], va)
            if dst is None or a is None or b is None:
                return self._side_effect(va, mnem, opers)
            bop = self._binop_for(mnem)
            if bop is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=BinOp(bop, a, b),
                              address=va, mnemonic=mnem)

        # Conditional comparison: cmp / tst / teq / cmn  → side-effect
        if mnem in _COND:
            return self._side_effect(va, mnem, opers)

        # Anything else stays visible.
        return self._side_effect(va, mnem, opers)

    def _binop_for(self, mnem: str):
        from dec_engine.dec_impl.ir.expression import OpType
        return {
            "add": OpType.ADD, "adc": OpType.ADD, "sub": OpType.SUB,
            "sbc": OpType.SUB, "rsb": OpType.SUB, "rsc": OpType.SUB,
            "mul": OpType.MUL, "mla": OpType.MUL, "and": OpType.AND,
            "orr": OpType.OR, "eor": OpType.XOR, "bic": OpType.AND,
            "asr": OpType.SAR, "lsl": OpType.SHL, "lsr": OpType.SHR,
            "ror": OpType.SAR, "rrx": OpType.SAR,
        }.get(mnem)

    def _side_effect(self, va: int, mnem: str, opers):
        from dec_engine.dec_impl.ir.effects import SideEffect
        from dec_engine.dec_impl.ir.expression import Var
        return SideEffect(
            operands=[Var(f"<{self._oper_rendered(o)}>") for o in opers],
            address=va, mnemonic=mnem)

    def _terminates(self, ir) -> bool:
        from dec_engine.dec_impl.ir.effects import Branch, Call, ReturnInstruction
        return isinstance(ir, (Call, ReturnInstruction, Branch))

    def _op_branches(self, op):
        """Get ((target_va, bflags), ...) for an ArmOpcode; empty on failure."""
        try:
            return list(op.getBranches())
        except Exception:
            return []

    # ── block building ──

    def translate(self, funcva: int, name: str = "") -> "BlockGraph":
        """Lift a whole ARM function into a per-instruction BlockGraph."""
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        try:
            fblocks = self.vw.getFunctionBlocks(funcva)
        except Exception as exc:
            raise ArmTranslatorError(f"getFunctionBlocks({funcva:x}) failed: {exc}")
        if not fblocks:
            raise ArmTranslatorError(f"no code blocks for function {funcva:x}")

        # Decode all instructions from the function's code regions.
        ir_seq = []
        for (start, size, _fva) in sorted(fblocks):
            for va, op in self._decode(start, size):
                ir_seq.append((va, self._lift(va, op), op))

        if not ir_seq:
            raise ArmTranslatorError(f"no ARM instructions decoded for {funcva:x}")

        # Determine block boundary addresses: entry + after every terminating
        # instruction (call/return), plus every resolved branch target.
        starts = {funcva}
        for i in range(len(ir_seq) - 1):
            if self._terminates(ir_seq[i][1]):
                starts.add(ir_seq[i + 1][0])
        # Collect branch targets so landing blocks exist.
        branch_targets = set()
        for (_va, _ir, op) in ir_seq:
            for (tva, _bflags) in self._op_branches(op):
                if tva is not None and (tva & ~ARCH_MASK) == tva:
                    branch_targets.add(tva)
        starts = sorted({s for s in starts | branch_targets if s >= funcva})

        blocks: Dict[int, BasicBlock] = {}
        for sva in starts:
            blocks[sva] = BasicBlock(addr=sva, label=f"bb_{sva:x}",
                                     is_entry=(sva == funcva))

        # Populate instructions into their owning block, recording owner_of.
        from dec_engine.dec_impl.ir.effects import ReturnInstruction as _RI
        first = starts[0]
        cur = first
        owner_of: Dict[int, "BasicBlock"] = {}
        for (va, ir, _op) in ir_seq:
            owner = max([s for s in starts if s <= va], default=first)
            if owner != cur:
                cur = owner
            blocks[cur].instructions.append(ir)
            owner_of[va] = blocks[cur]

        for (va, ir, op) in ir_seq:
            src_bb = owner_of.get(va)
            if src_bb is None:
                continue
            brs = self._op_branches(op)
            for (tva, bflags) in brs:
                # A return (bx/pop) does NOT take its fallthrough.
                if isinstance(ir, _RI) and not (bflags & BR_PROC):
                    continue
                # A plain fallthrough on a non-terminating instruction is
                # implicit within its own block — not a CFG edge here.
                if (bflags & BR_FALL) and not (
                        bflags & (BR_PROC | BR_COND | BR_DEREF)):
                    # only when the instruction doesn't terminate the block
                    if not self._terminates(ir):
                        continue
                tgt_bb = blocks.get(tva)
                if tgt_bb is None:
                    continue
                if src_bb is not tgt_bb and tgt_bb not in src_bb.successors:
                    src_bb.successors.append(tgt_bb)
                if src_bb not in tgt_bb.predecessors:
                    tgt_bb.predecessors.append(src_bb)

        # Entry block must exist.
        entry_bb = blocks.get(funcva) or min(blocks.values(), key=lambda b: b.addr)
        return BlockGraph(entry_block=entry_bb, blocks=blocks,
                          name=name or f"func_{funcva:x}")
