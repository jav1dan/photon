# ADR 002 — Separate frontend analysis from executable kernels

Accepted for Milestone 2. This extends the frontend described in ADR 001.
The addition IR and CUDA ABI remain unchanged.

## Entry points

`Frontend::analyze($name)` uses reflection on an already loaded function.
Keep its source unchanged during the process. `Frontend::analyzeFile($file,
$name)` reads a local file and resolves one qualified declaration through
PHP-Parser. It never includes the file, instantiates attributes, or calls
the kernel. Ambiguous declarations fail. Both paths return a KernelSource
with the declaration, file path and function names declared in that file.

The semantic pass resolves the kernel marker and math calls. PHP function
imports and fully qualified names follow PHP-Parser name resolution. For
unqualified namespace fallback, declarations in this file and functions
already loaded in the process take precedence. Analysis cannot anticipate
symbols defined by another file later. Prefer explicit global calls such
as `\sqrt($x)` for standalone analysis.

## Checked subset

- One argument-free Kernel attribute, one or more distinct required float
  parameters passed by value, a float or bool return type and one final
  return whose expression has the same type.
- Float64 arithmetic with `+`, `-`, `*`, `/`, unary minus and the corresponding
  compound assignments. Integer literals and counters may participate in
  float arithmetic. Integer-only arithmetic and integer locals are rejected.
- Unary numeric functions abs, sqrt, sin, cos, tan, exp, log, log10, floor
  and ceil, plus binary pow. Only positional arguments to internal PHP
  functions are accepted. abs and pow require at least one float operand.
- Boolean literals, same-type equality and numeric ordering, boolean
  `&&`, `||`, `!`, and if/elseif/else. Use float literals for float
  comparisons. The AST retains both operands in source order.
- Non-nested for loops with signed integer literal initialization and bound,
  a matching comparison and a unit increment or decrement. At most 10,000
  iterations. The counter cannot be reassigned in the body.

Every block receives a map of definitely initialized variables and their
types. Assignments preserve the existing type. Branch exits intersect their
maps, including the incoming map when there is no else. The checker visits
even a zero-trip loop body to reject unsupported syntax. Its new bindings
escape only if the loop is guaranteed to run.

## Output and errors

The AST is annotated with `photon.type` (ScalarType), `photon.builtin`
(canonical global function name) and `photon.loop` (LoopBounds). Treat it
as read-only after analysis. Analysis performs no numerical execution.
[ADR 003](003-ir.md) describes how lowering consumes these annotations.

Catch CompilationException to read `id`, `sourceFile` and `sourceLine`.
SourceResolutionException covers missing or ambiguous source and parse
errors. SemanticException, UnsupportedSyntaxException and TypeMismatchException
distinguish invalid bindings, disallowed constructs and type errors. Line
zero indicates that no source location was available.
