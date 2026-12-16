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

- One argument-free Kernel attribute, one or more distinct required
  parameters passed by value, all float or all int, a float, int or bool
  return type that matches them or is bool, and return statements with a
  value of that type. Returns may appear in branches and loops, but every
  path must end with one: a final return, or a final if/elseif/else whose
  branches all end with one. Statements after a return are rejected.
- Float64 arithmetic with `+`, `-`, `*`, `/`, unary minus and the corresponding
  compound assignments. Integer literals and counters may participate in
  float arithmetic. Integer-only `+`, `-`, `*` and negation compile only
  when the [range analysis](011-integers.md#range-analysis) proves that they
  cannot overflow; otherwise PHT2004.
- Int64 locals with `&`, `|`, `^`, `~`, `<<`, `>>`, `%`, their compound
  assignments, `intdiv()` and the functions of `Photon\u8`, `Photon\u32`,
  `Photon\u64`, `Photon\mod` and `Photon\ct`, called by qualified or
  imported name. See [integer kernels](011-integers.md).
- An optional `#[Output(IntegerType::UInt8)]`-style attribute next to
  Kernel that names the map output type with a `FloatType` or
  `IntegerType` case. An int result needs an IntegerType and a float result
  a FloatType.
- An optional argument-free `#[ConstantTime]` attribute next to Kernel,
  and parameter attributes: `#[Secret]` or `#[NotSecret]`, and one range
  attribute `#[UInt8]`, `#[UInt16]`, `#[UInt32]`, `#[Int32]` or
  `#[Range(min, max)]` on an int parameter. Constant-time kernels pass the
  [constant-time checks](012-constant-time.md).
- Math functions with float results:
  - powers and logarithms: abs, sqrt, exp, expm1, log, log10, log1p, pow;
  - trigonometry: sin, cos, tan, asin, acos, atan, atan2, deg2rad, rad2deg, pi;
  - hyperbolic functions: sinh, cosh, tanh, asinh, acosh, atanh;
  - rounding and division: floor, ceil, round, fmod, fdiv, hypot;
  - min and max with two or more operands.
- The bool functions is_nan, is_finite and is_infinite.
- Calls of user functions that follow the same rules without attributes,
  with positional arguments and no recursion. See
  [calling functions](supported-php.md#calling-functions).
- Calls take positional arguments. round takes
  no precision argument, and log takes no base. abs and pow need at least one
  float operand, because PHP returns an int otherwise. Every operand of min
  and max must be a float, because PHP returns the selected operand.
- fdiv returns IEEE infinities and NaN and never raises a division error.
  round rounds halves away from zero, as PHP does.
- Boolean literals, same-type equality and numeric ordering, boolean
  `&&`, `||`, `!`, and if/elseif/else. Use float literals for float
  comparisons. The AST retains both operands in source order.
- The ternary `$condition ? $a : $b` with a bool condition and operands of
  one type. It evaluates only the selected operand, as PHP does, so
  `$b == 0.0 ? 0.0 : $a / $b` never divides by zero. The short form `?:`
  is not supported.
- The casts `(float)`, `(int)` and `(bool)` of int, float and bool values,
  with PHP's results. `(int)` of a float truncates toward zero, turns NaN
  and infinities into 0 and wraps floats outside the int range modulo
  2^64, as PHP does on 64-bit platforms; PHP 8.5 also warns about those,
  which the CPU backend suppresses. `(bool)` is false only for zero,
  including -0.0, so NaN is true. Constant-time kernels reject `(int)` of a
  secret float. Other casts are rejected.
- For loops with signed integer literal initialization and bound, a
  matching comparison and a unit increment or decrement, nested to any
  depth. At most 10,000 iterations per loop and 1,000,000 for the innermost
  body across nested loops. Counters cannot be reassigned in the body,
  including by inner loops.

Every block receives a map of definitely initialized variables and their
types. Assignments preserve the existing type. Branch exits intersect their
maps, including the incoming map when there is no else. Branches that
return do not reach the next statement, so their variables do not count. The checker visits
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
