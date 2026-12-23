#!/usr/bin/env bash
# Run every CPU, native and GPU check before a release. Needs an NVIDIA GPU,
# the CUDA Toolkit with compute-sanitizer, and PHP with FFI and Xdebug.
# Rebuilds build/ and build/asan. Set CUDA_ROOT if CMake cannot find CUDA.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
logs=$(mktemp -d)
failed=()
names=()
pids=()
trap 'kill $(jobs -p) 2>/dev/null; echo "Interrupted, logs in $logs" >&2; exit 130' INT TERM

export XDEBUG_MODE=off
php=(php -d ffi.enable=1)
php -r 'exit(extension_loaded("ffi") ? 0 : 1);' || php=(php -d extension=ffi -d ffi.enable=1)
unit=("${php[@]}" vendor/bin/phpunit --do-not-cache-result --display-skipped --fail-on-skipped)
gpu=("${unit[@]}" --testsuite gpu --exclude-group memory-pressure)
sanitizer=(compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1)

# Start a check in the background. Its output goes to a log.
start() {
    local name=$1
    shift
    (
        SECONDS=0
        "$@" >"$logs/$name.log" 2>&1
        status=$?
        echo "$SECONDS" >"$logs/$name.time"
        exit "$status"
    ) &
    names+=("$name")
    pids+=($!)
}

# Wait for the started checks and report each one.
finish() {
    local i name
    for i in "${!pids[@]}"; do
        name=${names[$i]}
        if wait "${pids[$i]}"; then
            printf 'ok    %-20s %4ss\n' "$name" "$(cat "$logs/$name.time")"
        else
            printf 'FAIL  %-20s %4ss\n' "$name" "$(cat "$logs/$name.time")"
            tail -n 25 "$logs/$name.log" | sed 's/^/      /'
            failed+=("$name")
        fi
    done
    names=()
    pids=()
}

run() {
    start "$@"
    finish
}

build() {
    local directory=$1
    shift
    cmake -S native -B "$directory" ${CUDA_ROOT:+"-DCUDAToolkit_ROOT=$CUDA_ROOT"} "$@" &&
        cmake --build "$directory" -j4
}

# Build a second library with the CLI and load it from there.
build_command() {
    "${php[@]}" bin/photon build "--directory=$logs/package" ${CUDA_ROOT:+"--cuda=$CUDA_ROOT"} &&
        PHOTON_LIBRARY="$logs/package/libphoton.so" "${php[@]}" bin/photon doctor |
        tee /dev/stderr | grep -qF "from $logs/package/libphoton.so"
}

summary() {
    if [ ${#failed[@]} -gt 0 ]; then
        echo "FAILED: ${failed[*]}. Logs in $logs"
        exit 1
    fi
    rm -rf "$logs"
    echo "All checks passed in ${SECONDS}s"
}

for tool in cmake composer compute-sanitizer nvidia-smi; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
"${php[@]}" -r 'exit(extension_loaded("ffi") && extension_loaded("xdebug") ? 0 : 1);' ||
    { echo 'PHP needs the FFI and Xdebug extensions' >&2; exit 1; }

echo "Commit $(git describe --always --dirty --tags), PHP $(php -r 'echo PHP_VERSION;')"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

start build build build -DCMAKE_BUILD_TYPE=Release -DPHOTON_BENCHMARKS=ON
start build-asan build build/asan -DCMAKE_BUILD_TYPE=Debug \
    '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer'
finish
[ ${#failed[@]} -eq 0 ] || summary
run doctor "${php[@]}" bin/photon doctor
run build-command build_command

# Xdebug changes how PHP evaluates two-argument min() and max(), so the
# suites run with and without it.
start validate composer validate --strict
start analyse composer analyse
start style composer style
start install tests/install.sh
start cpu "${unit[@]}" --testsuite unit,cpu
start cpu-xdebug env XDEBUG_MODE=develop "${unit[@]}" --testsuite unit,cpu
start native "${unit[@]}" --testsuite native
start ctest ctest --test-dir build -LE gpu --output-on-failure
start ctest-asan env ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
    ctest --test-dir build/asan -LE gpu --output-on-failure
finish

# Three parts of similar duration. The last filter takes every name that the
# others do not, so new tests always run.
part=0
for filter in '::test[A-H]' '::testI' '::test(?![A-I])'; do
    part=$((part + 1))
    start "gpu-$part" "${gpu[@]}" --filter "$filter"
    start "gpu-xdebug-$part" env XDEBUG_MODE=develop "${gpu[@]}" --filter "$filter"
    start "memcheck-php-$part" "${sanitizer[@]}" "${gpu[@]}" --filter "$filter"
done
start memcheck-native "${sanitizer[@]}" build/native_gpu_test tests/Fixtures/norm.cu
finish

# These need the whole device: one fills its memory, the other measures time.
run gpu-memory "${unit[@]}" --testsuite gpu --group memory-pressure
run benchmark "${php[@]}" bin/photon benchmark --size=1000 --repeat=3
summary
