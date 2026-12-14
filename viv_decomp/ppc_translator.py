"""Per-instruction PowerPC (32-bit) lift from a live Vivisect workspace.

Vivisect bundles SymbolikAnalysisContext modules only for amd64/i386 and ships
no PowerPC disassembler (its ELF parser rejects ``e_machine`` 20 / PPC as
"Unsupported Architecture"; many platforms also omit the PPC CPU emulator). To
decompile real PowerPC code we therefore use **capstone** (already a
project dependency, the standard PPC disassembler) directly against the
workspace's live memory:

    vw.readMemory(va, n)        -> raw bytes (endianness set by the arch)
    capstone.Cs(CS_ARCH_PPC, CS_MODE_<32> | CS_MODE_<BIG|LITTLE>_ENDIAN)
                                -> CsInsn with mnemonics + operands

Each decoded 4-byte instruction is lifted into our IR (``Assignment`` /
``Call`` / ``ReturnInstruction`` / ``SideEffect``) and grouped into basic
blocks terminated by control flow. The result is a multi-block per-instruction
``BlockGraph`` that flows through the existing SSA -> types -> pretty-print
pipeline.

PowerPC specifics handled here:

* **Call/return are detected by mnemonic**, not capstone groups — for PPC,
  capstone puts *all* branch-family instructions (including ``bl``/``blr``)
  into the generic ``jump`` group. ``bl``/``bla`` -> ``Call`` (target = the
  resolved absolute address), ``blr``/``bclr``/``blrl`` -> ``ReturnInstruction``.

* **``blr`` takes no operands** (return-to-link-register), unlike the
  register-operand returns of other arches.

* GPR move idiom is ``mr dst, src`` (2-operand), not a 3-operand ``or dst,
  zero, src``.

* ``li``/``lis`` load signed immediates; ``lis`` = ``(imm << 16)``.

* Memory: ``lwz``/``lhz``/``lbz``/``lfs``-family loads and
  ``stw``/``sth``/``stb``-family stores are ``base + disp`` addressing with the
  base register and displacement separated into a ``MemRef``.

* Special register moves: ``mtlr``/``mflr``/``mtctr``/``mfctr`` (link/ctrl).

* Update-indexed ops (``stwu``/``lwzu``/...): the memory operand
  ``rD, disp(rA)`` both stores/loads *and* writes ``rA = rA + disp`` — we emit
  the access plus an explicit ``rA = rA + disp`` assignment so the SP frame
  growth is visible to the stack analyzer.

The translator is deliberately conservative: any instruction it cannot lift
cleanly (including CR-setting / branch-condition side effects) is emitted as a
``SideEffect`` -- never dropped -- so a decompiled function always reflects
every real instruction.

Requires: capstone (``pip install capstone``).

Supported arch names (normalized lower): ppc, powerpc, ppc-be, powerpc-be,
powerpc32, ppc64le, powerpc64le, powerpcle, ppc-le. Endianness is derived from
the arch name: *-be / plain ppc / powerpc (default) -> big-endian, *-le /
ppc64le / powerpcle -> little-endian.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# capstone operand types / groups (same numbering across all arch modules).
PPC_OP_REG = 1
PPC_OP_IMM = 2
PPC_OP_MEM = 3
CS_GRP_JUMP = 1
CS_GRP_CALL = 2
CS_GRP_RET = 3

# PowerPC general-purpose registers: capstone IDs 87..118 = R0..R31.
_PPC_GPR0 = 87
_PPC_GPR31 = 118

# Special / named registers.
PPC_REG_LR = 5
PPC_REG_CTR = 3
PPC_REG_XER = 9


def _reg_name(regid: int) -> str:
    """Map a capstone PPC register id to a stable IR name.

    GPR ids 87..118 map to r0..r31; the link/ctrl/XER registers get their
    conventional names (lr/ctr/xer); anything else falls back to ``r<id>``.
    """
    if _PPC_GPR0 <= regid <= _PPC_GPR31:
        return f"r{regid - _PPC_GPR0}"
    if regid == PPC_REG_LR:
        return "lr"
    if regid == PPC_REG_CTR:
        return "ctr"
    if regid == PPC_REG_XER:
        return "xer"
    return f"r{regid}"


# Width of PPC32 GPRs.
_PPC_WIDTH = 4


class PpcTranslatorError(Exception):
    """Raised when a PowerPC function cannot be lifted at all."""


class PpcInstructionTranslator:
    """Lift real PowerPC instructions from a workspace into a per-instruction
    BlockGraph using capstone against the workspace's live memory."""

    def __init__(self, vw, arch: Optional[str] = None):
        self.vw = vw
        self.arch = arch

    # ── endianness ──

    def _is_big_endian(self) -> bool:
        """Derive endianness from the arch name (default big-endian).

        Little-endian aliases: ppc64le / powerpc64le / powerpcle / ppc-le /
        little, or an arch name containing "-le" / "le" suffix. Plain "ppc" /
        "powerpc" / "-be" -> big-endian.
        """
        arch = (self.arch or "").lower()
        if "little" in arch:
            return False
        if arch in ("le", "ppc-le", "powerpc-le", "powerpcle", "ppc64le",
                    "powerpc64le"):
            return False
        if arch.endswith("le"):
            return False
        return True

    # ── decoding ──

    def _disasm(self):
        import capstone

        mode = capstone.CS_MODE_32
        if self._is_big_endian():
            mode |= capstone.CS_MODE_BIG_ENDIAN
        else:
            mode |= capstone.CS_MODE_LITTLE_ENDIAN
        try:
            md = capstone.Cs(capstone.CS_ARCH_PPC, mode)
            md.detail = True
            return md
        except Exception as exc:  # pragma: no cover
            raise PpcTranslatorError(f"no capstone PPC disassembler: {exc}")

    def _decode(self, start: int, size: int):
        """Decode instructions in [start, start+size); yield (va, insn)."""
        dis = self._disasm()
        va = start
        end = start + size
        n = 0
        while va < end:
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
        """Convert a capstone PPC operand into an IR expr (or None)."""
        from dec_engine.dec_impl.ir.expression import Const, Var, MemRef, Size

        otype = getattr(oper, "type", -1)
        if otype == PPC_OP_REG:
            regid = getattr(oper, "reg", None)
            if regid is None:
                return None
            return Var(_reg_name(regid), size=Size.SIZE_32)

        if otype == PPC_OP_IMM:
            val = getattr(oper, "imm", None)
            if val is None:
                return None
            return Const(int(val) & 0xFFFFFFFF, size=Size.SIZE_32)

        if otype == PPC_OP_MEM:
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

        # addi/addic/addic./addis/add/add./addc/adde, sub*, and*/or*/xor*,
        # rlwinm (rotate-left-word-AND-immediate -> left-shifted mask),
        # shifts.
        return {
            "addi": OpType.ADD, "addic": OpType.ADD, "addis": OpType.ADD,
            "add": OpType.ADD, "addc": OpType.ADD, "adde": OpType.ADD,
            "addco": OpType.ADD, "addo": OpType.ADD,
            "sub": OpType.SUB, "subf": OpType.SUB, "subfc": OpType.SUB,
            "subfe": OpType.SUB, "subfo": OpType.SUB, "subi": OpType.SUB,
            "subic": OpType.SUB, "subis": OpType.SUB,
            "mullw": OpType.MUL, "mulli": OpType.MUL, "mulhw": OpType.MUL,
            "mulhwu": OpType.MUL, "mulld": OpType.MUL,
            "and": OpType.AND, "andc": OpType.AND, "andi.": OpType.AND,
            "andis.": OpType.AND,
            "or": OpType.OR, "orc": OpType.OR, "ori": OpType.OR,
            "oris": OpType.OR,
            "xor": OpType.XOR, "xori": OpType.XOR, "xoris": OpType.XOR,
            "eqv": OpType.XOR,
            "slw": OpType.SHL, "slwi": OpType.SHL, "sraw": OpType.SAR,
            "srwi": OpType.SHR, "srw": OpType.SHR, "srawi": OpType.SAR,
            "rlwinm": OpType.SHL,
        }.get(mnem)

    def _terminates(self, ir) -> bool:
        from dec_engine.dec_impl.ir.effects import Call, ReturnInstruction
        return isinstance(ir, (Call, ReturnInstruction))

    # ── mnemonic classification ──

    def _is_call_mnem(self, mnem: str) -> bool:
        return mnem in ("bl", "bla")

    def _is_ret_mnem(self, mnem: str) -> bool:
        return mnem in ("blr", "bclr", "blrl", "bclrl", "bcctr", "bctr")

    def _has_branch_target(self, mnem: str) -> bool:
        """Branch instructions whose operand[0] is an absolute target."""
        if self._is_call_mnem(mnem):
            return True
        if self._is_ret_mnem(mnem):
            return False  # blr/bclr have no target operand
        # unconditional 'b' + conditional branches
        first = mnem.split(".")[0]
        return first in ("b", "beq", "bne", "bgt", "bge", "blt", "ble",
                         "bso", "bns", "bvs", "bvc", "bdnz", "bdz",
                         "bgez", "bgtz", "blez", "bltz", "bne")

    def _branch_target(self, insn) -> Optional[int]:
        """Absolute branch target for a branch/call instruction (or None)."""
        for oper in getattr(insn, "operands", []) or []:
            if getattr(oper, "type", None) == PPC_OP_IMM:
                target = getattr(oper, "imm", None)
                if target is not None:
                    return int(target) & 0xFFFFFFFF
        return None

    def _op_branches(self, insn):
        """For branch-like insns, return [(target_va, 'cond'|'uncond'), ...]."""
        if self._is_ret_mnem((insn.mnemonic or "").split(" ")[0].lower()):
            return []
        mnem = (insn.mnemonic or "").split(" ")[0].lower()
        if not self._has_branch_target(mnem):
            return []
        tgt = self._branch_target(insn)
        if tgt is not None:
            return [(tgt, "uncond")]
        return []

    # ── instruction lift ──

    def _lift(self, va: int, insn) -> object:
        """Emit the IR instruction for one capstone PPC instruction."""
        from dec_engine.dec_impl.ir.effects import (Assignment, Call,
                                                    SideEffect,
                                                    ReturnInstruction)

        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        opers = list(getattr(insn, "operands", []) or [])

        # Return: blr / bclr / blrl (-link) -> ReturnInstruction. PPC returns
        # via the link register with NO operand (unlike MIPS jr $ra).
        if self._is_ret_mnem(mnem):
            return ReturnInstruction(address=va, mnemonic=mnem)

        # Calls: bl/bla -> Call(callee=resolved absolute target).
        if self._is_call_mnem(mnem):
            target = self._branch_target(insn)
            if target is None:
                return self._side_effect(va, mnem, opers)
            from dec_engine.dec_impl.ir.expression import Const, Size
            return Call(callee=Const(target, size=Size.SIZE_32),
                        args=[], address=va, mnemonic=mnem)

        # Special register moves: mtspr/mfspr cover mtlr/mflr/mtctr/mfctr.
        # mfspr dst, LR / mflr dst -> dst = lr; mtlr src -> lr = src.
        if mnem.startswith("mf") and opers:
            dst = self._expr_for_oper(insn, opers[0])
            if dst is None:
                return self._side_effect(va, mnem, opers)
            if len(opers) >= 2:
                src = self._expr_for_oper(insn, opers[1])
                if src is None:
                    return self._side_effect(va, mnem, opers)
                return Assignment(destination=dst, source=src, address=va,
                                  mnemonic=mnem)
            # mflr dst / mfctr dst (single-operand shorthand) -> dst = lr/ctr
            from dec_engine.dec_impl.ir.expression import Var as _Var
            src = _Var(_reg_name(self._mt_reg(insn)), size=self._ir_size())
            return Assignment(destination=dst, source=src, address=va,
                              mnemonic=mnem)
        if mnem.startswith("mt") and opers:
            src = self._expr_for_oper(insn, opers[0])
            if src is not None:
                from dec_engine.dec_impl.ir.expression import Var as _Var
                dst = _Var(_reg_name(self._mt_reg(insn)), size=self._ir_size())
                return Assignment(destination=dst, source=src, address=va,
                                  mnemonic=mnem)

        # Immediates: li/lis dst, imm ; lis = imm << 16.
        if mnem in ("li", "lis", "lwi"):
            if len(opers) >= 2:
                dst = self._expr_for_oper(insn, opers[0])
                src = self._expr_for_oper(insn, opers[1])
                if dst is None or src is None:
                    return self._side_effect(va, mnem, opers)
                return Assignment(destination=dst, source=src, address=va,
                                  mnemonic=mnem)
            return self._side_effect(va, mnem, opers)

        # mr dst, src -> dst = src (register move idiom).
        if mnem == "mr" and len(opers) >= 2:
            dst = self._expr_for_oper(insn, opers[0])
            src = self._expr_for_oper(insn, opers[1])
            if dst is None or src is None:
                return self._side_effect(va, mnem, opers)
            return Assignment(destination=dst, source=src, address=va,
                              mnemonic=mnem)

        # General 3-operand arithmetic: op dst, a, b -> dst = a <op> b
        binop_mnems = ("addi", "addic", "addic.", "addis", "add", "addc",
                       "adde", "addo", "addco", "sub", "subf", "subfc",
                       "subfe", "subfo", "subi", "subic", "subis", "mullw",
                       "mulli", "mulhw", "mulhwu", "mulld", "and", "andc",
                       "ori", "oris", "andis.", "andi.", "or", "orc", "xor",
                       "xori", "xoris", "eqv", "slw", "slwi", "sraw", "srwi",
                       "srw", "srawi", "rlwinm")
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

        # Loads: lwz/lhz/lbz/lfs/lfd/lwarx dst, mem -> dst = mem
        load_mnems = ("lwz", "lwzu", "lhz", "lhzu", "lbz", "lbzu", "lfs",
                      "lfsu", "lfd", "lfdu", "ld", "ldu", "lwarx", "lha",
                      "lhax", "lwa")
        if mnem in load_mnems and opers:
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == PPC_OP_MEM:
                    mem_oper = oper
                    break
            reg_ops = [o for o in opers
                       if getattr(o, "type", None) == PPC_OP_REG]
            if mem_oper is None or not reg_ops:
                return self._side_effect(va, mnem, opers)
            mem = self._expr_for_oper(insn, mem_oper)
            dst = self._expr_for_oper(insn, reg_ops[0])
            if dst is None or mem is None:
                return self._side_effect(va, mnem, opers)
            # Update-indexed form (lwzu/lhzu/lbzu/ldu/...): the memory operand
            # is `disp(rA)` and the instruction ALSO writes rA = rA + disp.
            # Emit the access plus the explicit base-register update so SP
            # frame growth is visible to the stack analyzer.
            result = [Assignment(destination=dst, source=mem, address=va,
                                 mnemonic=mnem)]
            if mnem[-1] == "u" and type(mem.base).__name__ == "Var":
                base = mem.base
                disp = mem.offset.value if hasattr(mem.offset, "value") else 0
                from dec_engine.dec_impl.ir.expression import (BinOp as _B,
                    Const as _C, OpType as _OT, Size as _SZ, Var as _V)
                result.append(
                    Assignment(
                        destination=_V(base.name, size=_SZ.SIZE_32),
                        source=_B(_OT.ADD, base,
                                  _C(int(disp) & 0xFFFFFFFF,
                                     size=_SZ.SIZE_32),
                                  size=_SZ.SIZE_32),
                        address=va, mnemonic=mnem + ".upd"))
            return result

        # Stores: stw/sth/stb/stfs/stfd/std src, mem -> mem = src
        store_mnems = ("stw", "stwu", "sth", "sthu", "stb", "stbu", "stfs",
                       "stfdu", "stfd", "stdu", "std", "stq")
        if mnem in store_mnems and opers:
            mem_oper = None
            for oper in opers:
                if getattr(oper, "type", None) == PPC_OP_MEM:
                    mem_oper = oper
                    break
            reg_ops = [o for o in opers
                       if getattr(o, "type", None) == PPC_OP_REG]
            if mem_oper is None or not reg_ops:
                return self._side_effect(va, mnem, opers)
            mem = self._expr_for_oper(insn, mem_oper)
            src = self._expr_for_oper(insn, reg_ops[0])
            if mem is None or src is None:
                return self._side_effect(va, mnem, opers)
            # Update-indexed form (stwu/sthu/stbu/stdu/...): mem operand is
            # `disp(rA)` and the instruction ALSO writes rA = rA + disp.
            result = [Assignment(destination=mem, source=src, address=va,
                                 mnemonic=mnem)]
            if mnem[-1] == "u" and type(mem.base).__name__ == "Var":
                base = mem.base
                disp = mem.offset.value if hasattr(mem.offset, "value") else 0
                from dec_engine.dec_impl.ir.expression import (BinOp as _B,
                    Const as _C, OpType as _OT, Size as _SZ, Var as _V)
                result.append(
                    Assignment(
                        destination=_V(base.name, size=_SZ.SIZE_32),
                        source=_B(_OT.ADD, base,
                                  _C(int(disp) & 0xFFFFFFFF,
                                     size=_SZ.SIZE_32),
                                  size=_SZ.SIZE_32),
                        address=va, mnemonic=mnem + ".upd"))
            return result

        # nop -> benign side-effect so instruction count is preserved.
        if mnem in ("nop",):
            return self._side_effect(va, mnem, opers)

        # Everything else stays visible (CR-setting / compare / unknown).
        return self._side_effect(va, mnem, opers)

    def _mt_reg(self, insn) -> int:
        """Target reg for a mtspr/mtlr/mf* special-register move.

        ``insn.mnemonic`` is like ``mtlr`` / ``mtctr`` — map to the LR/CTR id;
        mtspr has the spr as operand[1] (0x0008 = LR, 0x0009 = CTR).
        """
        mnem = (getattr(insn, "mnemonic", "") or "").split(" ")[0].lower()
        if mnem in ("mtlr", "mflr"):
            return PPC_REG_LR
        if mnem in ("mtctr", "mfctr"):
            return PPC_REG_CTR
        if mnem in ("mtspr", "mfspr"):
            for oper in getattr(insn, "operands", []) or []:
                if getattr(oper, "type", None) == PPC_OP_IMM:
                    spr = int(getattr(oper, "imm", 0)) & 0xFFFF
                    if spr == 0x0008:
                        return PPC_REG_LR
                    if spr == 0x0009:
                        return PPC_REG_CTR
        return PPC_REG_XER

    def _ir_size(self):
        from dec_engine.dec_impl.ir.expression import Size
        return Size.SIZE_32

    def _side_effect(self, va: int, mnem: str, opers):
        from dec_engine.dec_impl.ir.effects import SideEffect
        from dec_engine.dec_impl.ir.expression import Var

        return SideEffect(
            operands=[Var(f"<{getattr(o, 'reg', getattr(o, 'imm', o))}>")
                      for o in opers],
            address=va, mnemonic=mnem)

    # ── block building ──

    def translate(self, funcva: int, name: str = "") -> "BlockGraph":
        """Lift a whole PowerPC function into a per-instruction BlockGraph."""
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        try:
            fblocks = self.vw.getFunctionBlocks(funcva)
        except Exception as exc:
            raise PpcTranslatorError(
                f"getFunctionBlocks({funcva:x}) failed: {exc}")
        if not fblocks:
            raise PpcTranslatorError(
                f"no code blocks for function {funcva:x}")

        # Decode all instructions from the function's code regions.  A lift may
        # produce MULTIPLE IR instructions (e.g. update-indexed load/store
        # stwu/lwzu emit both the memory access AND the base-register update),
        # so flatten the per-instruction result list into the sequence.
        ir_seq = []
        for (start, size, _fva) in sorted(fblocks):
            for va, insn in self._decode(start, size):
                lifted = self._lift(va, insn)
                if isinstance(lifted, (list, tuple)):
                    for one_ir in lifted:
                        ir_seq.append((va, one_ir, insn))
                else:
                    ir_seq.append((va, lifted, insn))

        if not ir_seq:
            raise PpcTranslatorError(
                f"no PPC instructions decoded for {funcva:x}")

        # Determine block boundary addresses: entry + after every terminating
        # instruction (call/return), plus every resolved branch target.
        starts = {funcva}
        for i in range(len(ir_seq) - 1):
            if self._terminates(ir_seq[i][1]):  # call/return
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
