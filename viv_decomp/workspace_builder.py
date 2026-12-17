"""Graph builder that extracts a function CFG from a live Vivisect workspace.

This is the canonical Vivisect integration path used by the extension: instead
of re-loading the binary (which hits the ``analyzePLT`` quirk), it consumes the
already-loaded workspace ``vw`` via ``vw.getFunctionGraph(fva)`` — Vivisect's
own ``FuncBlockGraph`` of code-block nodes + codeflow edges.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class WorkspaceGraphBuilder:
    """Build a BlockGraph from a live Vivisect workspace's function graph."""

    def __init__(self, binary_path: str, arch: Optional[str] = None,
                 workspace=None):
        self.binary_path = binary_path
        self.arch = arch
        self.vw = workspace

    def set_workspace(self, vw):
        self.vw = vw

    def load(self) -> None:
        """No-op: a live workspace is provided by the extension/GUI."""
        if self.vw is None:
            raise RuntimeError(
                "WorkspaceGraphBuilder requires a live workspace. Use "
                "VivisectDecompiler.from_workspace(vw) or set_workspace()."
            )

    def _code_blocks(self, fva):
        """Return {node_id: (cbva, cbsize)} for the function graph."""
        from viv_decomp.decompiler import VivisectDecompiler
        # Avoid circular import at module top; builder is used through the
        # decompiler pipeline which imports graph lazily.
        graph = self.vw.getFunctionGraph(fva)
        blocks = {}
        for nid, _ninfo in graph.getNodes():
            try:
                cbva, cbsize = graph.getCodeBlockBounds(nid)
                blocks[nid] = (cbva, cbsize)
            except Exception:
                continue
        return blocks, graph

    def _build_symbolik(self, funcva: int, name: str = ""):
        """Try to lift real instructions via Vivisect's symbolik engine.

        Uses the arch-specific SymbolikAnalysisContext against the **live**
        workspace (no binary re-load). Returns a BlockGraph with per-block
        IR instructions on success, else None.
        """
        try:
            import dec_engine.dec_impl.arch.selector as _archsel
            import dec_engine.dec_impl.ir.builder as _irbuilder

            selector = _archsel.ArchSelector(arch=self.arch)
            ctx = selector.instantiate(self.vw)
            if ctx is None:
                logger.debug("No symbolik context for arch=%r", self.arch)
                return None

            sgraph = ctx.getSymbolikGraph(funcva)
            label = name or self._func_label(funcva)
            return _irbuilder.EffectsBuilder(funcva).build(sgraph, func_name=label)
        except Exception as exc:  # pragma: no cover
            logger.debug("Symbolik lift failed for %x: %s", funcva, exc)
            return None

    def _build_arm_instructions(self, funcva: int, name: str = ""):
        """Lift real per-instruction ARM IR from a live workspace.

        Vivisect bundles symbolik contexts only for amd64/i386; ARM falls back
        to a coarse one-block structural graph. Before that fallback we try the
        deterministic ArmDisasm-based per-instruction lift so ARM functions get
        real multi-block IR. Returns a BlockGraph, or None on any failure.
        """
        try:
            from viv_decomp.arm_translator import ArmInstructionTranslator, \
                ArmTranslatorError
        except ImportError:
            logger.debug("no viv_decomp.arm_translator module; skipping ARM lift")
            return None
        try:
            from dec_engine.dec_impl.arch.selector import arch_name_for_workspace

            arch = self.arch or arch_name_for_workspace(self.vw)
            if arch is not None and str(arch).lower() not in (
                    "arm", "armel", "armbe", "armbe8", "arm-little"):
                # Not ARM — leave to the structural path.
                return None
            translator = ArmInstructionTranslator(self.vw, arch=arch)
            graph = translator.translate(funcva, name=name)
            return graph
        except ArmTranslatorError as exc:
            logger.debug("ARM instruction lift failed for %x: %s", funcva, exc)
            return None
        except Exception as exc:  # pragma: no cover
            logger.debug("ARM instruction lift failed for %x: %s", funcva, exc)
            return None

    def _build_thumb_instructions(self, funcva: int, name: str = ""):
        """Lift real per-instruction ARM Thumb IR from a live workspace.

        Vivisect ships no SymbolikAnalysisContext for Thumb (only amd64/i386),
        so before the coarse structural fallback we lift instructions with the
        native ENVI decoder ``envi.archs.thumb16.Thumb16Disasm`` (handles both
        16-bit Thumb and 32-bit Thumb-2), giving Thumb functions real
        multi-block per-instruction IR. Returns a BlockGraph, or None on any
        failure.

        Tried for Thumb arch names AND for arch='arm' where the A32 ARM lift
        produces no meaningful graph (a real -mthumb ELF reports arch='arm' but
        its 16/32-bit Thumb instructions cannot be decoded by the 32-bit A32
        ArmDisasm, which yields a single empty block).  A true A32 binary is
        handled by ``_build_arm_instructions`` first.
        """
        try:
            from viv_decomp.thumb_translator import ThumbInstructionTranslator, \
                ThumbTranslatorError, _looks_like_thumb
        except ImportError:
            logger.debug("no viv_decomp.thumb_translator module; skipping Thumb lift")
            return None
        try:
            from dec_engine.dec_impl.arch.selector import arch_name_for_workspace

            arch = self.arch or arch_name_for_workspace(self.vw)
            if arch is not None and str(arch).lower() not in (
                    "arm", "armel", "armbe", "armbe8", "arm-little",
                    "thumb", "thumb2", "arm-thumb", "armthumb",
                    "thumbv7", "thumbv8"):
                # Not an ARM/Thumb target — leave to the structural path.
                return None
            # For the ambiguous arch='arm', only run the Thumb lift if the
            # entry actually looks like Thumb (a real -mthumb ELF; the A32
            # ArmDisasm cannot decode Thumb and would produce garbage).
            if arch is not None and "thumb" not in str(arch).lower():
                if not _looks_like_thumb(self.vw, funcva):
                    logger.debug("entry %x not Thumb; skip Thumb lift", funcva)
                    return None
            translator = ThumbInstructionTranslator(self.vw, arch=arch)
            graph = translator.translate(funcva, name=name)
            return graph
        except ThumbTranslatorError as exc:
            logger.debug("Thumb instruction lift failed for %x: %s", funcva, exc)
            return None
        except Exception as exc:  # pragma: no cover
            logger.debug("Thumb instruction lift failed for %x: %s", funcva, exc)
            return None

    def _func_label(self, funcva: int) -> str:
        try:
            nm = self.vw.getName(funcva)
            if nm:
                return nm
        except Exception:
            pass
        return f"func_{funcva:x}"

    def get_graph(self, funcva: int, name: str = "") -> BlockGraph:
        """Build a BlockGraph from vw.getFunctionGraph(funcva).

        Prefers Vivisect's symbolik lift (real per-instruction IR); falls back
        to the deterministic per-instruction ARM/Thumb lifts; finally to the
        structural code-block graph.
        """
        from dec_engine.dec_impl.ir.block import BasicBlock, BlockGraph

        if self.vw is None:
            self.load()
        vw = self.vw
        assert vw is not None

        # Prefer the symbolik lift for real instructions (Vivisect's own
        # decompilation), but only when it yields a non-empty graph.
        sym_graph = self._build_symbolik(funcva, name=name)
        if sym_graph is not None and sym_graph.blocks:
            logger.debug("Used symbolik lift for %x (%d blocks)",
                         funcva, len(sym_graph.blocks))
            return sym_graph

        # No symbolik context (e.g. ARM) — try the deterministic per-instruction
        # lifts before falling back to the coarse structural graph.
        #
        # Thumb lift: for arch='arm' (ambiguous — a real -mthumb ELF reports
        # arm) the Thumb-lift heuristic wins when the entry looks like Thumb,
        # because the 32-bit A32 ArmDisasm cannot decode Thumb.  For explicit
        # Thumb arch names it always runs.  Otherwise the A32 ARM lift is used.
        from viv_decomp.thumb_translator import _looks_like_thumb
        try:
            arch = self.arch or None
            prefer_thumb_entry = _looks_like_thumb(vw, funcva)
        except Exception:
            prefer_thumb_entry = False

        if prefer_thumb_entry:
            thumb_graph = self._build_thumb_instructions(funcva, name=name)
            if thumb_graph is not None and thumb_graph.blocks:
                logger.debug("Used Thumb per-instruction lift for %x (%d blocks)",
                             funcva, len(thumb_graph.blocks))
                return thumb_graph

        arm_graph = self._build_arm_instructions(funcva, name=name)
        if arm_graph is not None and arm_graph.blocks:
            logger.debug("Used ARM per-instruction lift for %x (%d blocks)",
                         funcva, len(arm_graph.blocks))
            return arm_graph

        thumb_graph = self._build_thumb_instructions(funcva, name=name)
        if thumb_graph is not None and thumb_graph.blocks:
            logger.debug("Used Thumb per-instruction lift for %x (%d blocks)",
                         funcva, len(thumb_graph.blocks))
            return thumb_graph

        try:
            fgraph = vw.getFunctionGraph(funcva)
        except Exception as exc:  # pragma: no cover
            logger.error("getFunctionGraph(%x) failed: %s", funcva, exc)
            raise

        nodes = list(fgraph.getNodes())
        if not nodes:
            # No graph — fall back to a single entry block
            entry = BasicBlock(addr=funcva, is_entry=True,
                               label=f"func_{funcva:x}")
            return BlockGraph(entry_block=entry,
                              blocks={funcva: entry},
                              name=name or f"func_{funcva:x}")

        # node_id -> (start, size)
        bounds = {}
        node_start = {}
        for nid, _info in nodes:
            try:
                cbva, cbsize = fgraph.getCodeBlockBounds(nid)
                bounds[nid] = (cbva, cbsize)
                node_start[nid] = cbva
            except Exception:
                continue
        if not bounds:
            bounds = {nid: (funcva, 1) for nid, _info in nodes}
            node_start = {nid: funcva for nid, _info in nodes}

        # entry node: the node containing funcva
        entry_nid = None
        try:
            entry_nid = fgraph.getNode(funcva) or fgraph.getNodeByVa(funcva)
        except Exception:
            entry_nid = None
        if entry_nid is None and bounds:
            entry_nid = min(bounds, key=lambda n: bounds[n][0])

        blocks = {}
        for nid, (start, size) in bounds.items():
            bb = BasicBlock(
                addr=start,
                label=f"bb_{start:x}",
                is_entry=(nid == entry_nid),
            )
            # store raw code-block metadata for downstream passes
            bb.metadata["func_va"] = funcva
            bb.metadata["block_size"] = size
            bb.metadata["cbva"] = start
            blocks[start] = bb

        # Wire CFG edges from codeflow edges.
        for edge in fgraph.getEdges():
            # edge is (nid1, nid2, eid, props); codeflow prop holds (va1, va2)
            props = edge[3] if len(edge) > 3 else {}
            codeflow = props.get("codeflow")
            if not codeflow:
                continue
            va1, va2 = codeflow
            if va1 in blocks and va2 in blocks:
                if blocks[va2] not in blocks[va1].successors:
                    blocks[va1].successors.append(blocks[va2])
                if blocks[va1] not in blocks[va2].predecessors:
                    blocks[va2].predecessors.append(blocks[va1])

        # If no edges wired (shouldn't happen), fall back to a single block
        if len(blocks) == 1:
            entry = next(iter(blocks.values()))
            return BlockGraph(entry_block=entry, blocks=blocks,
                              name=name or f"func_{funcva:x}")

        entry_block = blocks.get(funcva)
        if entry_block is None and node_start:
            # entry node address
            entry_va = node_start.get(entry_nid, funcva)
            entry_block = blocks.get(entry_va) or min(blocks.values(),
                                                      key=lambda b: b.addr)

        return BlockGraph(entry_block=entry_block, blocks=blocks,
                          name=name or f"func_{funcva:x}")
