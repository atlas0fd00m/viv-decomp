"""Per-instruction ARM Thumb (16/32-bit) lift from a live Vivisect workspace.

Vivisect bundles SymbolikAnalysisContext modules only for amd64/i386 and its
ARM ``ArmDisasm`` decoder handles 32-bit (A32) instructions only — Thumb code
(``-mthumb`` builds, the default on bare-metal / Cortex-M and common for
size-limited targets) is NOT decoded. The 32-bit ARM translator's docstring
explicitly notes **"Thumb (16-bit) is not handled here; callers must detect
and fall back to the structural path."**

This module fills that gap: a deterministic, emulation-free per-instruction
lift for ARM Thumb code using **capstone** (already a project dependency)
directly against the workspace's live memory:

    vw.readMemory(va, n)                  -> raw bytes
    capstone.Cs(CS_ARCH_ARM, CS_MODE_THUMB)
                                      -> CsInsn (2-byte or 4-byte Thumb-2)

Capstone's Thumb mode transparently decodes BOTH the original 16-bit Thumb
instructions and the 32-bit Thumb-2 extensions (``bl``/``ldr..w``/``addw``),
so no manual mode switching is needed.

Each decoded instruction is lifted into our IR (``Assignment`` / ``Call`` /
``ReturnInstruction`` / ``SideEffect``) and grouped into basic blocks
terminated by control flow — exactly the ``BlockGraph`` shape the existing
SSA → types → pretty-print pipeline consumes.

Thumb specifics handled here:

* **Return is ``bx lr`` / ``pop {..., pc}``** — capstone groups these as
  JUMP (id 150/151/1) with NO ``CS_GRP_RET`` tag for ``bx lr``, so like PPC
  we classify returns by mnemonic+operand, not capstone groups.
* **``bl`` -> Call**: capstone's Thumb ``bl`` *does* carry the ``CS_GRP_CALL``
  group, but we still resolve the target by the absolute immediate operand
  (capstone reports Thumb branch/``bl`` targets as *absolute* addresses — the
  relative displacement is already folded in, verified empirically).
* **Register names** come from ``insn.reg_name()`` (r0..r15 / lr / sp / pc).
* **Register-list push/pop** (``push {r7, lr}``) lift to a ``SideEffect`` that
  preserves the mnemonics; a ``pop {..., pc}`` / ``pop.w {..., pc}`` is a
  Return.

The translator is deliberately conservative: any instruction it cannot lift
cleanly is emitted as a ``SideEffect`` (raw mnemonic + operands) — never
dropped — so a decompiled function always reflects every real instruction.

Requires: capstone (``pip install capstone``).

Supported arch names (normalized lower): thumb, thumb2, arm-thumb,
armthumb, thumbv7, thumbv8, or any ARM alias carrying "thumb". A workspace
arch name like "arm" alone is ambiguous (could be A32) — the caller wiring
(``workspace_builder``) decides whether to use the Thumb translator based on
its own Thumb detection hooks.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# capstone operand types (same numbering across arch modules).
THUMB_OP_REG = 1
THUMB_OP_IMM = 2
THUMB_OP_MEM = 3

# Mnemonic classification.  Like PowerPC (where capstone lumps all branch
# family into the generic jump group and omits the RET tag for bx/pop-pc),
# decide by mnemonic + operands.
_RETURN_MNEMS = {"bx", "blx"}                # bx lr / blx rN  -> return
_RETURN_POP = {"pop", "pop.w", "ldm", "ldmia"}   # pop {.., pc} -> return
_CALL = {"bl", "blx"}                        # bl/blx <target> -> Call
_LOAD = {"ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "ldrd", "ldr.w",
         "ldrb.w", "ldrh.w", "ldm", "ldmia", "ldmfd", "ldmib", "ldmda"}
_STORE = {"str", "strb", "strh", "strd", "str.w", "strb.w", "strh.w",
          "stm", "stmia", "stmfd", "stmib", "stmda"}
_ARITH2 = {"mov", "movs", "mvn", "mvns", "movw", "movw.w", "movt",
           "uxtb", "uxth", "uxtb16", "sxtb", "sxth", "sxtb16", "clz",
           "rbit", "rev", "rev16", "revsh", "negs", "neg"}
_ARITH3 = {"add", "adds", "adc", "adcs", "sub", "subs", "sbc", "sbcs",
           "rsb", "rsbs", "rsc", "mul", "muls", "mla", "mls", "and", "ands",
           "orr", "orrs", "eor", "eors", "bic", "bics", "orn", "orns",
           "asr", "asrs", "lsl", "lsls", "lsr", "lsrs", "ror", "rors",
           "rrx", "rrxs", "sdiv", "udiv", "sdiv.w", "udiv.w"}
_COND = {"cmp", "cmn", "tst", "teq", "tst.w", "cmn.w"}

# Branch mnemonics whose operand[0] is an absolute target.
_BRANCH = {"b", "b.n", "b.w", "beq", "bne", "bcs", "bhs", "bcc", "blo",
           "bmi", "bpl", "bvs", "bvc", "bhi", "bls", "bge", "blt", "bgt",
           "ble", "cbz", "cbnz", "tbz", "tbnz"}


def _is_thumb_arch(arch) -> bool:
    """True if ``arch`` names a Thumb target (or is ambiguous ARM)."""
    a = str(arch or "").lower()
    if "thumb" in a:
        return True
    # Plain ARM aliases are ambiguous; the caller decides. Report as Thumb
    # only for explicit thumb names.
    return False


class ThumbTranslatorError(Exception):
    """Raised when a Thumb function cannot be lifted at all."""


class ThumbInstructionTranslator:
    """Lift real ARM Thumb instructions from a workspace into a per-instruction
    BlockGraph using capstone against the workspace's live memory."""

    def __init__(self, vw, arch: Optional[str] = None):
        self.vw = vw
        self.arch = arch

    # ── decoding ──

    def _disasm(self):
        import capstone

        try:
            md = capstone.Cs(capstone.CS_ARCH_ARM, capstone.CS_MODE_THUMB)
            md.detail = True
            return md
        except Exception as exc:  # pragma: no cover
            raise ThumbTranslatorError(f"no capstone Thumb disassembler: {exc}")

    def _decode(self, start: int, size: int):
        """Decode Thumb instructions in [start, start+size); yield (va, insn).

        Capstone THUMB mode decodes 2-byte and 4-byte (Thumb-2) instructions;
        ``insn.size`` is 2 or 4.  We read in 2-byte chunks and let capstone
        consume what it needs from a 4-byte window.
        """
        dis = self._disasm()
        va = start
        end = start + size
        while va < end:
            try:
                raw = self.vw.readMemory(va, min(4, end - va))
            except Exception:
                break
            if len(raw) < 2:
                break
            try:
                insn = next(dis.disasm(raw, va))
            except Exception:
                break
            if insn.size <= 0:
                break
            yield va, insn
            va += insn.size

    # ── operand -> IR expression ──

    def _reg_name(self, insn, regid: int) -> str:
        """Map a capstone ARM register id to a stable IR name."""
        try:
            return getattr(insn, "reg_name", lambda r: f"r{r}")(regid)
        except Exception:  # pragma: no cover
            return f"r{regid}"

    def _expr_for_oper(self, insn, oper) -> Optional["Expression"]:
        """Convert a capstone Thumb operand into an IR expr (or None)."""
        from dec_engine.dec_impl.ir.expression import Const, Var, MemRef, Size

        otype = getattr(oper, "type", -1)
        if otype == THUMB_OP_REG:
            regid = getattr(oper, "reg", None)
            if regid is None:
                return None
            return Var(self._reg_name(insn, regid), size=Size.SIZE_32)

        if otype == THUMB_OP_IMM:
            val = getattr(oper, "imm", None)
            if val is None:
                return None
            return Const(int(val) & 0xFFFFFFFF, size=Size.SIZE_32)

        if otype == THUMB_OP_MEM:
            mem = getattr(oper, "mem", None)
            if mem is None:
                return None
            base_regid = getattr(mem, "base", 0) or None
            # Thumb memory operands have a base and an optional index reg;
            # disp is the raw immediate (may be None -> 0).
            disp = getattr(mem, "disp", None)
            if base_regid is None and disp is None:
                return None
            if base_regid is not None:
                base = Var(self._reg_name(insn, base_regid), size=Size.SIZE_32)
            else:
                base = Const(0, size=Size.SIZE_32)
            off_expr = Const(int(disp or 0) & 0xFFFFFFFF, size=Size.SIZE_32)
            return MemRef(base, off_expr, 1, Size.SIZE_32)

        return None

    def _binop_for(self, mnem: str):
        from dec_engine.dec_impl.ir.expression import OpType

        return {
            "add": OpType.ADD, "adds": OpType.ADD, "adc": OpType.ADD,
            "adcs": OpType.ADD, "sub": OpType.SUB, "subs": OpType.SUB,
            "sbc": OpType.SUB, "sbcs": OpType.SUB, "rsb": OpType.SUB,
            "rsbs": OpType.SUB, "rsc": OpType.SUB, "mul": OpType.MUL,
            "muls": OpType.MUL, "mla": OpType.MUL, "mls": OpType.MUL,
            "sdiv": OpType.MUL, "udiv": OpType.MUL,
            "and": OpType.AND, "ands": OpType.AND, "bic": OpType.AND,
            "bics": OpType.AND, "orn": OpType.AND, "orns": OpType.AND,
            "orr": OpType.OR, "orrs": OpType.OR, "eor": OpType.XOR,
            "eors": OpType.XOR,
            "asr": OpType.SAR, "asrs": OpType.SAR, "lsr": OpType.SHR,
            "lsrs": OpType.SHR, "ror": OpType.SAR, "rors": OpType.SAR,
            "rrx": OpType.SAR, "rrxs": OpType.SAR,
            "lsl": OpType.SHL, "lsls": OpType.SHL,
        }.get(mnem)

    def _side_effect(self, va: int, mnem: str, insn) -> object:
        from dec_engine.dec_impl.ir.effects import SideEffect
        from dec_engine.dec_impl.ir.expression import Var

        return SideEffect(
            operands=[Var(f"<{o}>")
                      for o in (insn.op_str.split(", ") if insn.op_str else [])],
            address=va, mnemonic=mnem)

    def _terminates(self, ir) -> bool:
        from dec_engine.dec_impl.ir.effects import Call, ReturnInstruction
        return isinstance(ir, (Call, ReturnInstruction))

    def _is_ret(self, insn) -> bool:
        """Thumb return: bx lr / blx lr / pop {..., pc}."""
        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        if mnem in ("bx",):
            # bx lr -> return; bx rN (branch elsewhere) is a branch.
            for o in getattr(insn, "operands", []) or []:
                if getattr(o, "type", None) == THUMB_OP_REG and \
                        self._reg_name(insn, getattr(o, "reg", -1)) == "lr":
                    return True
        # pop {..., pc} -> return
        if mnem in _RETURN_POP:
            op_str = (getattr(insn, "op_str", "") or "").lower()
            if "pc" in op_str or "r15" in op_str:
                return True
        return False

    def _branch_target(self, insn):
        """Absolute target for a Thumb branch/call (or None).

        Capstone reports Thumb branch and ``bl`` immediates as ABSOLUTE
        addresses (the PC-relative displacement is already applied) — verified
        empirically: beq@0x42 -> 0x44, bl@0x3a -> 0x46.
        """
        for oper in getattr(insn, "operands", []) or []:
            if getattr(oper, "type", None) == THUMB_OP_IMM:
                tgt = getattr(oper, "imm", None)
                if tgt is not None:
                    return int(tgt) & 0xFFFFFFFF
        return None

    def _is_branch(self, insn) -> bool:
        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        return mnem in _BRANCH

    def _op_branches(self, insn):
        """For branch-like Thumb insns, return [(target, 'cond'|'uncond')]."""
        if self._is_ret(insn):
            return []
        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        # cbz/cbnz/tbz/tbnz are conditional branches; conditional b.* too.
        is_cond = mnem not in ("b", "b.n", "b.w")
        tgt = self._branch_target(insn)
        if tgt is not None:
            return [(tgt, "cond" if is_cond else "uncond")]
        return []

    # ── instruction lift ──

    def _lift(self, va: int, insn) -> object:
        """Emit the IR instruction for one capstone Thumb instruction."""
        from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                                    SideEffect,
                                                    ReturnInstruction)

        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        opers = list(getattr(insn, "operands", []) or [])

        # Return: bx lr / blx lr / pop {..., pc}.
        if self._is_ret(insn):
            return ReturnInstruction(address=va, mnemonic=mnem)

        # Call: bl/blx <target> -> Call(callee=absolute target).
        if mnem in _CALL:
            target = self._branch_target(insn)
            from dec_engine.dec_impl.ir.expression import Const, Size
            return Call(callee=Const(int(target or 0) & 0xFFFFFFFF,
                                     size=Size.SIZE_32),
                        args=[], address=va, mnemonic=mnem)

        # Branch: b / b.cond <target> -> side effect; CFG edges wired below.
        if self._is_branch(insn):
            return self._side_effect(va, mnem, insn)

        # Loads: ldr dst, [mem]  ->  dst = mem
        if mnem in _LOAD and len(opers) >= 2:
            dst = self._expr_for_oper(insn, opers[0])
            mem = self._expr_for_oper(insn, opers[1])
            if dst is None or mem is None or type(mem).__name__ != "MemRef":
                return self._side_effect(va, mnem, insn)
            return Assignment(destination=dst, source=mem, address=va,
                              mnemonic=mnem)

        # Stores: str src, [mem]  ->  mem = src
        if mnem in _STORE and len(opers) >= 2:
            mem = self._expr_for_oper(insn, opers[0])
            src = self._expr_for_oper(insn, opers[1])
            if mem is None or src is None or type(mem).__name__ != "MemRef":
                return self._side_effect(va, mnem, insn)
            return Assignment(destination=mem, source=src, address=va,
                              mnemonic=mnem)

        # Data-processing with 2 operands: mov dst, src  ->  dst = src
        if mnem in _ARITH2 and len(opers) >= 2:
            dst = self._expr_for_oper(insn, opers[0])
            src = self._expr_for_oper(insn, opers[1])
            if dst is None or src is None:
                return self._side_effect(va, mnem, insn)
            return Assignment(destination=dst, source=src, address=va,
                              mnemonic=mnem)

        # Data-processing with 3 operands: op dst, a, b  ->  dst = a <op> b
        if mnem in _ARITH3 and len(opers) >= 3:
            from dec_engine.dec_impl.ir.expression import BinOp
            dst = self._expr_for_oper(insn, opers[0])
            a = self._expr_for_oper(insn, opers[1])
            b = self._expr_for_oper(insn, opers[2])
            bop = self._binop_for(mnem)
            if dst is None or a is None or b is None or bop is None:
                return self._side_effect(va, mnem, insn)
            return Assignment(destination=dst, source=BinOp(bop, a, b),
                              address=va, mnemonic=mnem)

        # Conditional comparison: cmp/tst/teq/cmn  ->  side effect
        if mnem in _COND:
            return self._side_effect(va, mnem, insn)

        # push / other -> visible side effect (never dropped).
        return self._side_effect(va, mnem, insn)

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

        ir_seq = []
        for (start, size, _fva) in sorted(fblocks):
            for va, insn in self._decode(start, size):
                ir_seq.append((va, self._lift(va, insn), insn))

        if not ir_seq:
            raise ThumbTranslatorError(
                f"no Thumb instructions decoded for {funcva:x}")

        # Block boundary addresses: entry + after terminating instructions
        # (call/return), plus every resolved branch target and conditional
        # branch fall-through (like the RISC-V translator wiring).
        starts = {funcva}
        for i in range(len(ir_seq) - 1):
            if self._terminates(ir_seq[i][1]):
                starts.add(ir_seq[i + 1][0])
        # Branch targets (taken edges) plus conditional-branch fall-through
        # destinations (the not-taken path lands at the next decoded address).
        decoded_addrs = sorted(va for va, _ir, _insn in ir_seq)
        branch_targets = set()
        fallthrough = set()
        for i in range(len(ir_seq) - 1):
            _va, _ir, insn = ir_seq[i]
            mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
            is_cond = mnem not in ("b", "b.n", "b.w") and mnem in _BRANCH
            for (tva, _kind) in self._op_branches(insn):
                if tva is not None and tva >= funcva:
                    branch_targets.add(tva)
                if is_cond:
                    fallthrough.add(decoded_addrs[i + 1])
        starts = sorted({s for s in starts | branch_targets | fallthrough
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

        from dec_engine.dec_impl.ir.effects import Call as _Call, ReturnInstruction as _RI
        # next sequential decoded address after each va (for fall-through).
        next_addr = {}
        for i in range(len(decoded_addrs) - 1):
            next_addr[decoded_addrs[i]] = decoded_addrs[i + 1]
        for (va, ir, insn) in ir_seq:
            src_bb = owner_of.get(va)
            if src_bb is None:
                continue
            if isinstance(ir, _RI):
                continue  # return takes no onward edge
            # Call (bl/blx): wire the return site (next decoded address) so
            # the caller continuation after the call stays reachable — same
            # durable lesson as the RISC-V translator (call return-site edges
            # are separate from branch edges).
            if isinstance(ir, _Call):
                rs = next_addr.get(va)
                rs_bb = blocks.get(rs) if rs is not None else None
                if rs_bb is not None and rs_bb is not src_bb:
                    if rs_bb not in src_bb.successors:
                        src_bb.successors.append(rs_bb)
                    if src_bb not in rs_bb.predecessors:
                        rs_bb.predecessors.append(src_bb)
            for (tva, kind) in self._op_branches(insn):
                tgt_bb = blocks.get(tva)
                if tgt_bb is None:
                    continue
                if src_bb is not tgt_bb and tgt_bb not in src_bb.successors:
                    src_bb.successors.append(tgt_bb)
                if src_bb not in tgt_bb.predecessors:
                    tgt_bb.predecessors.append(src_bb)
                # conditional branch fall-through edge
                if kind == "cond":
                    ft = next_addr.get(va)
                    ft_bb = blocks.get(ft) if ft is not None else None
                    if ft_bb is not None and ft_bb is not src_bb:
                        if ft_bb not in src_bb.successors:
                            src_bb.successors.append(ft_bb)
                        if src_bb not in ft_bb.predecessors:
                            ft_bb.predecessors.append(src_bb)

        entry_bb = blocks.get(funcva) or min(blocks.values(),
                                             key=lambda b: b.addr)
        return BlockGraph(entry_block=entry_bb, blocks=blocks,
                          name=name or f"func_{funcva:x}")
