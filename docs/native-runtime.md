# Native runtime verification

Build the [CUDA targets](installation.md#cuda), including the benchmark
target for the full suite. Run from the repository root with PHP FFI loaded.

```sh
ctest --test-dir build --output-on-failure
XDEBUG_MODE=coverage php -d ffi.enable=1 vendor/bin/phpunit --coverage-text --fail-on-skipped
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 \
  php -d ffi.enable=1 vendor/bin/phpunit --testsuite gpu --fail-on-skipped
```

`tests/release.sh` builds the targets and runs these checks and the CPU
suites in one go, apart from the coverage report.

Check CTest for skipped native_gpu even when it reports zero failures.
For host leak detection and direct C ABI memcheck use the
[sanitizer commands](005-native-runtime.md). Run LeakSanitizer outside
ptrace. A failed sanitizer startup leaves leak detection unverified.

The [C ABI](../native/include/photon.h) uses opaque context tokens and
context-owned IDs. The PHP binding retains its declarations throughout
the request. Rebuild both sides from matching sources and restart PHP
after replacing the shared library.
