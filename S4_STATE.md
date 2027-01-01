# viv-decomp — Project State (S1–S8 progress)

Handoff doc for resuming work on the decompiler. Last updated after the S8
live-workspace symbolik lift + real-binary validation.

## Active branch & git state
- **Current branch:** `s8-arm-translator` (per-instruction ARM lift, PR#49)
- Test suite: **545/545 passing** (530 baseline + 15 new)
- Open PRs: #17/#18/#43/#46/#47 (prior); #48 (multi-arch selector fix); #49 (this)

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
| `s8-multiarch` | multi-arch selector fix + ARM/aarch64 coverage | **#48 open** |
| `s8-arm-translator` | per-instruction ARM lift via ArmDisasm | **#49 open** |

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

## Per-instruction ARM lift (PR#49)
`viv_decomp/arm_translator.py` decodes real ARM via `envi.archs.arm.ArmDisasm`,
lifted to IR in `WorkspaceGraphBuilder._build_arm_instructions()` (ARM path
between symbolik lift and structural fallback). Real ARM bin: 15 funcs →
25 blocks/140 instr, 12 funcs per-instr IR. Follow-ups: Thumb, AArch64,
mov pc,lr as return, push/pop stack memrefs.

## Remaining phases / TODOs
- **Neural type inference** — extend: SymbolikEmulator for applied effects →
  stronger type evidence; train on real-corpus features (PR#17 data).
- **Plugin GUI interactivity** — easy interactivity with the Vivisect plugin GUI.
- **Naming & Comments** — appropriate function names + comments in decompiled output.
- **Thumb/AArch64 per-instruction lift** — follow-on to PR#49.
- **LLVM backend** — IR-only, roadmap.

## Per-instruction AArch64 lift (PR#51)
Vivisect's bundled `envi.archs.aarch64` disassembler is BROKEN for common
instructions (sub/mul/ret/bl/stp/ldp/mov → InvalidInstruction or misdecoded to
ldr/udf). `viv_decomp/a64_translator.py` provides a deterministic per-instruction
AArch64 lift via **capstone** (`CS_ARCH_ARM64`) against the live workspace memory,
lifted to IR and grouped into basic blocks with branch edges. Wired into
`WorkspaceGraphBuilder._build_a64_instructions()` (aarch64 path). Added dep:
capstone (lazy-import isolated). Real cross-compiled AArch64 ELF decompiles
correctly end-to-end (helper/main/register_tm_clones).
REBASED 2027-01-01 onto current main (69cb31e): #48/#49/#50 added ARM wiring to the
same workspace_builder.py; kept BOTH `_build_arm_instructions` and `_build_a64_instructions`
(get_graph: symbolik → ARM → A64 → structural). 579 passed, 6 skipped. mergeable=clean.

## GitHub workflow convention
Fork → apply to fork branch → PR against upstream `atlas0fd00m/viv-decomp`.
gh CLI unauthenticated: use curl + GITHUB_TOKEN. PR `--head` must be
`<fork-owner>:<branch>`.
