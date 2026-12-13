# viv-decomp — Project State (S1–S8 progress)

Handoff doc for resuming work on the decompiler. Last updated after the S8
live-workspace symbolik lift + real-binary validation.

## Active branch & git state
- **Current branch:** `s8-neural-types` (last work: dependency-free ML type inferrer)
- Test suite: **512/512 passing**
- PR#17 (open): real-corpus benchmark; PR#18 (open): neural type inference

## Branch map / PRs
| Branch | Contents | PR |
|--------|----------|----|
| `phase0-ir-layer` | IR + symbolik layer | #1 merged |
| `phase2-control-flow` | S2 loop reconstruction + S3 graph-aware types | #3 merged |
| `s4-memory-model` | S4 memory: stack-frame + call graph | #4 merged |
| `s5-multi-arch` / `s5-extended-arch` | S5 arch selection + aliases/CLI | #5, #7 merged |
| `s7-quality-gate` / `s7-benchmark` / `s7-loop-harden` | S7 quality + benchmark + robustness | #6, #8, #9 merged |
| `s6-qt-viewer` / `s6-qt-gui` / `s6-qt-integrate` | S6 headless export + Qt viewer + app | #10, #11, #12 merged |
| `s8-plugin-system` | S8 plugin system (passes + formatters) | #13 merged |
| `s8-binary-patch` | S8 binary patching (diff/apply/regression) | #14 merged |
| `s8-vivisect-ext` | VivisectExtension (viv_extension.py, live-vw builder) | #15 merged |
| `s8-symbolik-live` | live-vw symbolik lift + real-binary tests | #16 merged |
| `s8-real-benchmark` | real-corpus benchmark (real ELF binaries) | **#17 open** |
| `s8-neural-types` | neural type inference (dependency-free ML) | **#18 open** |

## What's done (S1–S8 foundation)
- **S0/S1** IR layer, builder, formatter, SSA.
- **S2** Structured control flow: `while(cond){body}` reconstruction in `PrettyPrinter`.
  Fixed a real idom bug (min→max) that blocked loop-header detection.
- **S3** `TypeAnalyzer.analyze_graph()` — graph-aware type propagation over the CFG.
- **S4** `StackFrameAnalyzer` + `CallGraphBuilder`.
- **S5** `ArchSelector` (amd64/i386 + arm/mips/ppc aliases + `--arch` CLI).
- **S6** Headless graph export (JSON/SVG/DOT) + PyQt6 graph viewer + interactive
  `DecompilerApp` (`--view` CLI). Headless via `QT_QPA_PLATFORM=offscreen`.
- **S7** Quality metrics + gate + benchmark suite (loop/diamond/call corpus) +
  loop-hang hardening fix.
- **S8** `PluginRegistry` for analysis passes + output formatters, discovery via
  entry_point decorators, wired into `VivisectDecompiler` (passes + formatter).
- **S8** Binary patching (diff/apply/regression) as a plugin.
- **S8** Vivisect extension (`viv_extension.py`) + live-workspace graph builder
  (`WorkspaceGraphBuilder`, graph_source="workspace").
- **S8** Live-vw symbolik lift — real per-instruction IR via `getSymbolikGraph`
  → `EffectsBuilder`.

## Key files
- `dec_engine/dec_impl/output/pretty.py` — structured CFG walker
- `dec_engine/dec_impl/structuring/domtree.py` — dominators + back-edges (hardened)
- `dec_engine/dec_impl/type_inference/analyze.py` — TypeAnalyzer
- `dec_engine/dec_impl/memory/stack.py`, `memory/callgraph.py` — memory model
- `dec_engine/dec_impl/arch/selector.py` — ArchSelector
- `dec_engine/dec_impl/quality/metrics.py`, `quality/benchmark.py` — quality
- `dec_engine/dec_impl/export/graph.py` — JSON/SVG/DOT export
- `dec_engine/dec_impl/plugin/registry.py` — plugin system (S8)
- `viv_decomp/qt_viewer.py`, `viv_decomp/qt_app.py` — Qt viewer/app
- `viv_decomp/decompiler.py` — pipeline orchestration

## Vivisect note (IMPORTANT — corrected)
Vivisect's ELF `analyzePLT` raises `Invalid File: None` during `vw.analyze()`.
This is **benign and internal** — Vivisect catches it and continues analysis.
**Real-binary validation WORKS**: `/usr/bin/true` loads + analyzes to 50
functions (arch amd64) and decompiles end-to-end via
`VivisectDecompiler.from_workspace(vw)`.
(Confirmed: vivisect 1.3.2; `VivWorkspace` here has NO `getArchitecture` /
`addFunction` — arch is read via `getMeta('Architecture')`.)

## IR MemRef shapes (for the stack analyzer)
1. `MemRef(base=Var('rbp'|'rsp'), offset=Const(signed), size=...)` — Vivisect style
2. `MemRef(base=BinOp(SUB/ADD, Var(base), Const(k)), offset=Const(0), size=...)` — IR style
`_frame_offset()` in `stack.py` converts both to `(base_reg, signed_offset)`.

## Pipeline entry points
- `VivisectDecompiler.decompile_address(funcva, name)` → `DecompOutput` (incl. `quality` verdict)
- `VivisectDecompiler.export_graph(funcva, fmt)` → JSON/SVG/DOT string
- `VivisectDecompiler(..., plugin_registry=reg, passes=[...], formatter=...)`
- `PluginRegistry().discover_from([path])` → merge decorated plugins
- `python -m viv_decomp BIN --view` → interactive Qt app
- `python tests/benchmarks/run_benchmark.py` → CI quality gate

## Real-corpus benchmark (PR#17)
`dec_engine/dec_impl/quality/real_benchmark.py` — **55/55 real functions decompiled
+ passed quality gate** across /usr/bin/true, /bin/hostname, /bin/kbuildsycoca4,
/bin/tunctl (~26–300KB GNU ELFs). ⚠ Skip 11MB rust-coreutils bins (too slow/timeout).
Run: `python tests/benchmarks/run_real_benchmark.py --limit 15 --bin /bin/true`

## Neural type inference (PR#18)
`dec_engine/dec_impl/ml/` (dependency-free): features from IR (widths, memaddr,
call-arg, ptr-src, cmp-const) → pure-Python logistic regression (binary + one-vs-rest)
→ `NeuralTypeInferer` + plugin pass. `getSymbolikGraph` feeds EffectsBuilder → IR.

## Per-instruction RISC-V lift (PR#54, 2026-12-11)
Vivisect has NO RISC-V support: no symbolik context (only amd64/i386), ELF
parser rejects e_machine 243. `viv_decomp/riscv_translator.py` lifts real
RV32 via capstone (already a dep) — CS_ARCH_RISCV / CS_MODE_RISCV32, always
little-endian. KEY: call/return by MNEMONIC+operands, not capstone groups
(capstone 5.x RISC-V group tagging is broken: `ret` lands in the CALL group).
`ret` / `jalr x0,0(ra)` → ReturnInstruction; `jal ra,off` → direct Call;
`jalr ra,off(rs)` → indirect Call (callee = base reg Var). Branches: RISC-V
branch/jal immediates are PC-relative signed offsets (capstone does NOT
resolve like MIPS) → absolute target = insn.address + imm. mv/li/lui/auipc
immediates; addi/add/sub/mul/and/or/xor/shift binops; lw/lb/lh loads +
sw/sb/sh stores via base+disp MemRef; unmapped (beq/bne/blt/compare/CSR/
syscall) → SideEffect never dropped. `_build_riscv_instructions` wired in
`workspace_builder` before structural fallback; `_build_symbolik` skips archs
w/o native context (selector now returns None for riscv). Real RV32 ELF
cross-compiled (riscv64-unknown-elf-gcc -march=rv32im): `mul_then_add`
decompiles → `a6=(a5*a6); a6=(a6+7); ret` with frame prologue/epilogue. 556/556
passing (+26 RISC-V tests). Open PR#54.

## RISC-V register-id fix + RV64 support (PR#54 updated, 2026-12-12)
- **BUG FOUND**: ABI-name table keyed integer regs to ids 0..31, but capstone
  5.x numbers xN as N+1 (ra=2, sp=3, a0=11...). Real decodes shifted every
  reg name (a0 rendered as s1, ra as zero) — unit tests never asserted names.
- FIX: `_RISCV_GPR_ABI` keys 1..32, `_RISCV_RA_ID` 1->2. Regression guard
  `test_real_reg_names_are_correct` asserts names on the REAL capstone path.
- **RV64**: arch riscv64/rv64/riscv64le -> CS_MODE_RISCV64 + SIZE_64 widths for
  regs/immediates/MemRefs/call+branch targets. Real RV64 `mul_then_add`
  (-march=rv64im -O1) decompiles `a0=(a0*a1); a0=(a0+7); ret` through the full
  WorkspaceGraphBuilder pipeline. RISC-V 26->31 tests; full suite **561/561**.
  PR#54 updated (head 0ece87d, self-review 6312580711 pending).

## RISC-V conditional-branch fall-through CFG fix (PR#54 updated, 2026-12-13)
- Fixed `_op_branches` tagging every branch 'uncond' → conditional branches
  (beq/bne/blt/...) now tag 'cond' and the not-taken fall-through edge is
  wired; fall-through dests added to the block-boundary set; call return-site
  edges wired. Real RV32 `max2` `bge` now has both taken + fall-through edges.
  31->36 RV tests; full suite **566/566**. PR#54 updated.

## Remaining phases / TODOs
- **Neural type inference** — extend: SymbolikEmulator for applied effects →
  stronger type evidence; train on real-corpus features (PR#17 data).
- **Plugin GUI interactivity** — easy interactivity with the Vivisect plugin GUI.
- **Naming & Comments** — appropriate function names + comments in decompiled output.
- **LLVM backend** — IR-only, roadmap.

## GitHub workflow convention
Fork → apply to fork branch → PR against upstream `atlas0fd00m/viv-decomp`.
gh CLI unauthenticated: use curl + GITHUB_TOKEN. PR `--head` must be
`<fork-owner>:<branch>`.
