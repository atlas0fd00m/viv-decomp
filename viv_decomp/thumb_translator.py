"""Per-instruction ARM Thumb (16/32-bit) lift from a live Vivisect workspace.

Vivisect bundles SymbolikAnalysisContext modules only for amd64/i386, so a
Thumb function falls back to a coarse structural code-block graph with no
per-instruction IR. Vivisect *does* ship a native Thumb decoder —
``envi.archs.thumb16.disasm.Thumb16Disasm`` decodes BOTH the original 16-bit
Thumb instructions and the 32-bit Thumb-2 extensions (``bl``/``ldr.w``/
``addw``) natively, yielding ``Thumb16Opcode`` objects (an ``ArmOpcode``
subclass, so operand/branch shapes are identical to 32-bit ARM).

This module provides a deterministic, emulation-free per-instruction lift
using that native decoder directly against the workspace's live memory:

    vw.readMemory(va, n)             -> raw bytes
    Thumb16Disasm().disasm()         -> Thumb16Opcode (mnem + operands)
    op.getBranches()                 -> ((target_va, bflags), ...) control flow
    op.isReturn() / op.isCall()      -> control-flow classification

Each decoded instruction is lifted into our IR (``Assignment`` / ``Call`` /
``ReturnInstruction`` / ``SideEffect``) and grouped into basic blocks
terminated by control flow — exactly the ``BlockGraph`` shape the existing
SSA → types → pretty-print pipeline consumes.

Thumb specifics handled here:

* **Return is ``bx lr`` / ``pop {..., pc}``** — ``op.isReturn()`` already
  reports these; we also classify them from the mnemonic so a return
  terminates the function.
* **``bl`` -> Call**: ``op.isCall()`` is true and the procedural branch
  (BR_PROC=0x1) carries the absolute callee target.
* **Operand classes are the ARM ones** (``ArmRegOper``, ``ArmRegListOper``,
  ``ArmImmOffsetOper``, ...), so the operand->IR conversion mirrors
  ``arm_translator.py``.

The translator is deliberately conservative: any instruction it cannot lift
cleanly is emitted as a ``SideEffect`` (raw mnemonic + operands) — never
dropped — so a decompiled function always reflects every real instruction.

This is ENVI/Symboliks-based (per the project mandate); capstone must not be
used for production lift — it may appear only in a separate validation harness.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# envi branch flag values (see envi.const / __init__).
BR_FALL = 0x10   # fallthrough edge
BR_PROC = 0x1    # procedural (call target)
BR_COND = 0x2    # conditional edge
BR_DEREF = 0x4   # indirect / deref edge

# Mnemonic groups lifted to specific IR shapes (Thumb 16/32-bit, with and
# without the trailing 's' flag-suffix the decoder may emit).
_LDR = {"ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrd", "ldm", "ldmia",
        "ldmfd", "ldr.w", "ldrb.w", "ldrh.w"}
_STR = {"str", "strb", "strh", "strd", "stm", "stmdb", "stmia", "stmfd",
        "str.w", "strb.w", "strh.w"}
_ARITH3 = {"add", "adds", "adc", "adcs", "sub", "subs", "sbc", "sbcs",
           "rsb", "rsbs", "rsc", "mul", "muls", "mla", "mls", "and", "ands",
           "orr", "orrs", "eor", "eors", "bic", "bics", "orn", "orns",
           "asr", "asrs", "lsl", "lsls", "lsr", "lsrs", "ror", "rors",
           "rrx", "rrxs", "sdiv", "udiv"}
_ARITH2 = {"mov", "movs", "movw", "mvn", "mvns", "muls", "sxtb", "sxth",
           "sxtb16", "uxtb", "uxth", "uxtb16", "clz", "rbit", "rev", "rev16",
           "revsh", "neg", "negs"}
_CALL = {"bl", "blx"}
_COND = {"cmp", "cmn", "tst", "teq", "tst.w", "cmn.w"}
# Branch mnemonics whose operand[0] is a control-flow target.  ENVI's Thumb
# decoder reports *all* conditional branches with the generic mnemonic "b"
# (the condition is encoded separately); the actual taken/fallthrough edges
# come from op.getBranches().
_BRANCH = {"b", "b.n", "b.w", "cbz", "cbnz"}


def _is_thumb_arch(arch) -> bool:
    """True if ``arch`` names a Thumb target (or is ambiguous ARM)."""
    a = str(arch or "").lower()
    return "thumb" in a


class ThumbTranslatorError(Exception):
    """Raised when a Thumb function cannot be lifted at all."""


def _looks_like_thumb(vw, funcva: int) -> bool:
    """Heuristic: does the code at ``funcva`` look like Thumb rather than A32?

    Mirrors Vivisect's own `armthumb` detection (``envi.impemu.platarch.arm``
    scores the entry opcode: a Thumb `push` prologue is a strong Thumb signal).
    We decode the first instruction with ``Thumb16Disasm`` and return True for
    mnemonics that are overwhelmingly Thumb-specific (push/stmdb prologues,
    bx lr return, or short Thumb data-processing ops).  This lets the wiring
    route a real ``-mthumb`` ELF (which Vivisect reports as arch='arm') to the
    Thumb translator instead of the 32-bit A32 lift, which produces garbage on
    16/32-bit Thumb code.
    """
    try:
        from dec_engine.dec_impl.arch.selector import arch_name_for_workspace

        arch = (str(arch_name_for_workspace(vw) or "")).lower()
        if "thumb" in arch:
            return True  # explicit Thumb arch: no heuristic needed
    except Exception:
        pass
    try:
        from envi.archs.thumb16.disasm import Thumb16Disasm
        import envi

        raw = vw.readMemory(funcva, 2)
        if len(raw) < 2:
            return False
        op = Thumb16Disasm().disasm(raw, 0, funcva)
        mnem = (getattr(op, "mnem", "") or "").lower()
        # Thumb prologue/return and data-processing mnemonics.  `push` is the
        # canonical Thumb function prologue (`push {rN, lr}`) and Vivisect's
        # own scorer weights it hardest; `bx lr` is the Thumb return.  A32 code
        # rarely decodes to these as the *first* 16-bit halfword.
        if mnem in ("push", "bx", "bl", "cbz", "cbnz", "ldrb", "ldrh",
                    "strb", "strh"):
            return True
        if mnem in ("mov", "movs", "add", "adds", "sub", "subs", "ldr",
                    "str") and getattr(op, "size", 2) in (2, 4):
            return True
        return False
    except Exception:
        return False


class ThumbInstructionTranslator:
    """Lift real ARM Thumb instructions from a workspace into a per-instruction
    BlockGraph.

    Decoding uses ``envi.archs.thumb16.disasm.Thumb16Disasm`` against the
    workspace's live memory so the CFG reflects real code, not a synthetic
    model.  Both 16-bit Thumb and 32-bit Thumb-2 (oplen 2/4) are handled
    natively by that decoder.
    """

    def __init__(self, vw, arch: Optional[str] = None):
        self.vw = vw
        self.arch = arch

    # ── decoding ──

    def _disasm(self):
        try:
            from envi.archs.thumb16.disasm import Thumb16Disasm
            return Thumb16Disasm()
        except Exception as exc:  # pragma: no cover
            raise ThumbTranslatorError(
                f"no Thumb disassembler: {exc}")

    def _decode(self, start: int, size: int):
        """Decode Thumb instructions in [start, start+size); yield (va, op).

        We read a 4-byte window and let ``Thumb16Disasm`` consume 2 or 4 bytes
        (``op.size``) per instruction, transparently covering both 16-bit Thumb
        and 32-bit Thumb-2.
        """
        dis = self._disasm()
        va = start
        end = start + size
        safe = max(size // 2, 1)
        n = 0
        while va < end and n < safe:
            try:
                raw = self.vw.readMemory(va, min(4, end - va))
            except Exception:
                break
            if len(raw) < 2:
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
        """Map a Thumb/ARM register number to a name via the ARM register ctx."""
        try:
            from vivisect.impemu.platarch.arm import ArmRegisterContext
            ctx = ArmRegisterContext()
            return ctx.getRegisterName(int(reg))
        except Exception:  # pragma: no cover
            return f"r{int(reg)}"

    def _cname(self, oper) -> str:
        """The class name an operand identifies as (honors fake `cname`)."""
        return getattr(oper, "cname", None) or oper.__class__.__name__

    def _expr_for_oper(self, oper, va: int) -> Optional["Expression"]:
        """Convert a Thumb operand into an IR Var / Const / MemRef (or None).

        Thumb16Opcode operands are the same ARM operand classes as the A32
        decoder (ArmRegOper, ArmImmOper, ArmPcOffsetOper, ArmImmOffsetOper,
        ArmRegOffsetOper, ArmRegListOper) so this mirrors arm_translator.
        """
        from dec_engine.dec_impl.ir.expression import Const, Var, MemRef, Size

        cname = self._cname(oper)
        reg = getattr(oper, "reg", None)
        val = getattr(oper, "val", None)

        # Register operand.
        if cname in ("ArmRegOper", "ArmRegScalarOper", "ArmRegShiftRegOper",
                     "ArmRegShiftImmOper") and reg is not None:
            return Var(self._reg_name(reg), size=Size.SIZE_32)

        # Immediate / literal.
        if cname == "ArmImmOper" and val is not None:
            return Const(int(val) & 0xFFFFFFFF, size=Size.SIZE_32)
        if cname == "ArmPcOffsetOper":
            # PC-relative offset; resolve to an absolute address from the
            # instruction address (the decoder stores the raw displacement).
            pcva = getattr(oper, "va", None)
            if val is not None and pcva is not None:
                return Const(int(pcva) & 0xFFFFFFFF, size=Size.SIZE_32)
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
        """Readable text for a Thumb operand (register names, reg lists)."""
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
        target is the one whose flags carry BR_PROC.
        """
        from dec_engine.dec_impl.ir.expression import Const, Size
        for (tva, bflags) in self._op_branches(op):
            # An indirect call (blx <reg>) reports a BR_PROC branch with a
            # None target (the callee is the register operand, resolved at
            # runtime).  Skip those; the direct-call target is the PROC branch
            # whose address is concrete.
            if (bflags & BR_PROC) and tva is not None:
                return Const(int(tva) & 0xFFFFFFFF, size=Size.SIZE_32)
        return Const(0, size=Size.SIZE_32)

    def _is_ret(self, op) -> bool:
        """Thumb return: bx lr / blx lr / pop {..., pc} (isReturn + mnem).

        ENVI's ``op.isReturn()`` is the ground truth for the return idiom: it is
        True only for ``bx lr`` / ``pop {..., pc}`` — NOT for ``pop {r0,r1}``
        (a mid-function stack restore) or ``bx rN`` / ``blx rN`` (indirect
        branch / veneer / CALL, which the Thumb16 decoder reports under the
        generic ``bx`` mnemonic).  Blind matching the ``pop``/``bx``/``blx``
        mnemonics wrongly terminated a function on any register-list pop and
        turned a blx call into an early return, so we must NOT fall back to the
        bare mnemonic.  The only safe fallback (when ``isReturn`` is
        unavailable) is a register-list ``pop`` whose mask includes bit 15 (the
        PC), i.e. the true ``pop {..., pc}`` return idiom.
        """
        try:
            if op.isReturn():
                return True
        except Exception:
            pass
        mnem = (getattr(op, "mnem", "") or "").lower()
        if mnem in ("pop", "pop.w"):
            # Only a pop that pops the PC (bit 15 of the register-list mask)
            # is a return; any other pop is a value restore.
            try:
                for oper in op.getOperands():
                    cname = getattr(oper, "cname", None) or oper.__class__.__name__
                    val = getattr(oper, "val", None)
                    if cname == "ArmRegListOper" and val is not None:
                        return bool(int(val) & (1 << 15))
            except Exception:
                return False
            return False
        return False

    def _lift(self, va: int, op) -> object:
        """Emit the IR instruction for one decoded Thumb16Opcode."""
        from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                                    SideEffect,
                                                    ReturnInstruction)

        mnem = (getattr(op, "mnem", "") or "").lower()
        opers = list(op.getOperands())

        # Returns: bx lr / blx lr / pop {...,pc} — terminate the function.
        if self._is_ret(op):
            return ReturnInstruction(address=va, mnemonic=mnem)

        # Calls: bl / blx <target>  → Call(callee=target, args=[])
        if mnem in _CALL or (hasattr(op, "isCall") and op.isCall()):
            return Call(callee=self._call_target(op, va), args=[],
                        address=va, mnemonic=mnem)

        # Conditional / unconditional branches: b <target> — emit as a side
        # effect that carries the branch condition in the CFG; the actual
        # edges are wired from op.getBranches() below.
        if mnem in _BRANCH:
            return self._side_effect(va, mnem, opers)

        # Loads: ldr dst, [mem]  →  dst = mem
        if mnem in _LDR and len(opers) >= 2:
            dst = self._expr_for_oper(opers[0], va)
            mem = self._expr_for_oper(opers[1], va)
            if dst is None or mem is None or type(mem).__name__ != "MemRef":
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=mem, address=va,
                              mnemonic=mnem)

        # Stores: str src, [mem]  →  [mem] = src
        if mnem in _STR and len(opers) >= 2:
            mem = self._expr_for_oper(opers[-2], va)
            src = self._expr_for_oper(opers[-1], va)
            if mem is None or src is None or type(mem).__name__ != "MemRef":
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=mem, source=src, address=va,
                              mnemonic=mnem)

        # Data-processing with 2 operands: mov dst, src  →  dst = src
        if mnem in _ARITH2 and len(opers) >= 2:
            dst = self._expr_for_oper(opers[0], va)
            src = self._expr_for_oper(opers[1], va)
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
            bop = self._binop_for(mnem)
            if dst is None or a is None or b is None or bop is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=BinOp(bop, a, b),
                              address=va, mnemonic=mnem)

        # Conditional comparison: cmp / tst / teq / cmn  →  side-effect
        if mnem in _COND:
            return self._side_effect(va, mnem, opers)

        # push / anything else stays visible (never dropped).
        return self._side_effect(va, mnem, opers)

    def _binop_for(self, mnem: str):
        from dec_engine.dec_impl.ir.expression import OpType
        return {
            "add": OpType.ADD, "adds": OpType.ADD, "adc": OpType.ADD,
            "adcs": OpType.ADD, "sub": OpType.SUB, "subs": OpType.SUB,
            "sbc": OpType.SUB, "sbcs": OpType.SUB, "rsb": OpType.SUB,
            "rsbs": OpType.SUB, "rsc": OpType.SUB, "mul": OpType.MUL,
            "muls": OpType.MUL, "mla": OpType.MUL, "mls": OpType.MUL,
            "mla": OpType.MUL, "sdiv": OpType.MUL, "udiv": OpType.MUL,
            "and": OpType.AND, "ands": OpType.AND, "bic": OpType.AND,
            "bics": OpType.AND, "orn": OpType.AND, "orns": OpType.AND,
            "orr": OpType.OR, "orrs": OpType.OR, "eor": OpType.XOR,
            "eors": OpType.XOR,
            "asr": OpType.SAR, "asrs": OpType.SAR, "lsr": OpType.SHR,
            "lsrs": OpType.SHR, "ror": OpType.SAR, "rors": OpType.SAR,
            "rrx": OpType.SAR, "rrxs": OpType.SAR,
            "lsl": OpType.SHL, "lsls": OpType.SHL,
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
        """Get ((target_va, bflags), ...) for a Thumb16Opcode; empty on failure."""
        try:
            return list(op.getBranches())
        except Exception:
            return []

    # ── block building ──

    def translate(self, funcva: int, name: str = "") -> "BlockGraph":
        """Lift a whole Thumb function into a per-instruction BlockGraph."""
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        try:
            fblocks = self.vw.getFunctionBlocks(funcva)
        except Exception as exc:
            raise ThumbTranslatorError(
                f"getFunctionBlocks({funcva:x}) failed: {exc}")
        if not fblocks:
            raise ThumbTranslatorError(f"no code blocks for function {funcva:x}")

        # Decode all instructions from the function's code regions.
        ir_seq = []
        for (start, size, _fva) in sorted(fblocks):
            for va, op in self._decode(start, size):
                ir_seq.append((va, self._lift(va, op), op))

        if not ir_seq:
            raise ThumbTranslatorError(
                f"no Thumb instructions decoded for {funcva:x}")

        # Determine block boundary addresses: entry + after every terminating
        # instruction (call/return), plus every resolved branch target.  A
        # branch instruction's fall-through destination must also start a
        # block so the not-taken alternate path has a sink for its edge (the
        # durable conditional-branch lesson from the RISC-V translator).
        starts = {funcva}
        for i in range(len(ir_seq) - 1):
            if self._terminates(ir_seq[i][1]):
                starts.add(ir_seq[i + 1][0])
        # Collect branch targets so landing blocks exist.  Only branch
        # instructions (taken target + conditional-fall-through) and call
        # targets (BR_PROC) create landing blocks; a non-branch instruction's
        # BR_FALL edge is just the implicit intra-block continuation and must
        # NOT split a new block (otherwise a `push` would make the following
        # return sit in its own block instead of the entry).
        branch_targets = set()
        for (_va, _ir, op) in ir_seq:
            mnem = (getattr(op, "mnem", "") or "").lower()
            is_branch = mnem in _BRANCH
            for (tva, bflags) in self._op_branches(op):
                if tva is None:
                    continue
                if is_branch or (bflags & BR_PROC):
                    branch_targets.add(tva)
                elif (bflags & BR_FALL) and is_branch:
                    # conditional-branch fall-through also starts a block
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

        def _add_edge(src_bb, tgt_bb):
            """Wire a control-flow edge src_bb -> tgt_bb (dedup)."""
            if src_bb is None or tgt_bb is None or src_bb is tgt_bb:
                return
            if tgt_bb not in src_bb.successors:
                src_bb.successors.append(tgt_bb)
            if src_bb not in tgt_bb.predecessors:
                tgt_bb.predecessors.append(src_bb)

        for (va, ir, op) in ir_seq:
            src_bb = owner_of.get(va)
            if src_bb is None:
                continue
            if isinstance(ir, _RI):
                continue  # return takes no onward edge
            mnem = (getattr(op, "mnem", "") or "").lower()
            is_branch = mnem in _BRANCH
            for (tva, bflags) in self._op_branches(op):
                # Taken-edge: call target (BR_PROC), conditional (BR_COND) or
                # indirect (BR_DEREF).
                if bflags & (BR_PROC | BR_COND | BR_DEREF):
                    _add_edge(src_bb, blocks.get(tva))
                # A branch's fall-through (BR_FALL) — the not-taken next
                # instruction — is wired so the alternate path stays
                # reachable.  A non-branch instruction's BR_FALL is just the
                # implicit intra-block continuation and is NOT wired (no
                # self/adjacent edge).
                if (bflags & BR_FALL) and is_branch:
                    _add_edge(src_bb, blocks.get(tva))
            # Call (bl/blx) continuation: the return site is the next decoded
            # address — wire it so the caller path after the call stays
            # reachable (durable RISC-V lesson: call return-site edges are
            # separate from branch edges).
            if self._terminates(ir) and not isinstance(ir, _RI):
                nxt_va = va + op.size
                _add_edge(src_bb, owner_of.get(nxt_va))

        # Entry block must exist.
        entry_bb = blocks.get(funcva) or min(blocks.values(), key=lambda b: b.addr)
        return BlockGraph(entry_block=entry_bb, blocks=blocks,
                          name=name or f"func_{funcva:x}")
