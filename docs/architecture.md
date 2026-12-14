# Architecture

A file-backed function crosses five boundaries.

1. The [frontend](002-frontend.md) resolves a symbol and parses its source.
   File inspection skips PHP execution. Runtime compilation resolves an
   already loaded function with reflection.
2. Semantic checks and the [type system](type-system.md) annotate the AST.
   Lowering translates checked nodes to [typed IR](ir.md).
3. The [CUDA generator](004-cuda.md) emits an element-wise map with an
   index guard. NVRTC compiles it for the requested compute capability.
4. The [cache](007-cache-cli.md) stores generated source and PTX. Each
   CUDA context owns its loaded modules and device allocations.
5. The [runtime](native-runtime.md) validates inputs and dispatches the
   selected [backend](backend-development.md). A result can feed another
   map or be copied back to PHP.

The original decisions are numbered in chronological order. The current
runtime supports multiple inputs. ADR 007 updates the module lifetime
described in ADR 006. [ADR 008](008-benchmarks.md) explains instrumentation.
