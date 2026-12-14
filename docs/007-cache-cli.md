# ADR 007 — Cache compiler output separately from CUDA modules

Accepted for Milestone 7. This supersedes the CUDA lifetime policy in
[ADR 006](006-php-runtime.md).

## Compilation

The CLI parses a named function from its file through the same frontend as
the runtime. It never includes that file. Explicit target compilation opens
the native library without a CUDA context. The new ABI 2 functions expose
the NVRTC version, compile to thread-local PTX text and load PTX into a
context. PHP copies the text before the next compilation on that thread.

Each bridge remembers programs in memory. Processes share one JSON file per
SHA-256 key. The key covers the typed IR including the signature, node kinds,
ordered operands and binary float values. It excludes diagnostic positions.
It also covers backend, ABI, compiler, IR and generator versions, architecture,
NVRTC major and minor versions and flags. Bump the relevant version in
KernelKey when changing semantics or emission and keep flags synchronized
with native/src/compiler.cpp.

## Trust and concurrency

The cache contains executable input. Use a dedicated user-owned local
directory with reliable flock and atomic rename. Reject links, untrusted
owners and group or world writable entries. A sticky /tmp may contain a
private directory. Metadata and checksums detect stale or damaged files.
Anyone able to write as the current user can replace both data and checksum.

Readers take a shared directory lock and an exclusive key lock before
checking disk. A miss compiles once and publishes CUDA, PTX and metadata
together by renaming a sibling temporary file. Invalid records are rebuilt.
Directory or lock failures stop compilation. Clearing takes the exclusive
directory lock and removes only matching records and key locks. The directory
lock stays in place so future callers synchronize on the same inode.

## Lifetime

A bridge loads each key once into its own context. Releasing a compiled
handle removes its binding. The context retains modules until teardown.
Disk cleanup does not evict another process's in-memory programs or modules.
Long-running workers compiling many distinct kernels must account for this
retained memory. Destroy the backend and its outstanding handles to reclaim it.
