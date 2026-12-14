# Backend development

Implement [Backend](../src/Backend/Contracts/Backend.php) and pass an
instance to Runtime. Report device availability and identity explicitly.
Compile receives a validated KernelDefinition. Execute accepts a definition
or a live CompiledKernel and ordered `Buffer|float` arguments. Scalars apply to each
index. Require at least one buffer, even for an empty map.

Use Resources to bind opaque handles to the backend instance. Reject
foreign or released handles, mismatched lengths and incorrect arity.
Allocation initializes values to zero. Binary transfers preserve
the selected little-endian element format. Empty maps validate the signature and produce an
empty result without launching device work.

Test repeated execution, cleanup after failure, buffer lifetime after the
runtime is dropped and CPU differential cases. An unavailable accelerator
must report failure. See [ownership](006-php-runtime.md) and
[context-local caching](007-cache-cli.md).
