<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\Reduction;

/**
 * Block algorithms that cooperate through shared memory: inclusive scans,
 * histograms and a stable radix sort, also of indexes. Gathers complete them. Every kernel runs 256-thread blocks.
 *
 * A scan tile holds 2,048 elements: each thread combines eight contiguous
 * elements in order, the block scans the thread totals in shared memory
 * (Hillis-Steele), and each element combines its thread's exclusive prefix
 * with its running value. Tile totals are scanned the same way, level by
 * level, and the _add entry combines each tile with the inclusive total of
 * the tiles before it. The CPU backend repeats this order, so float sums
 * match bit for bit.
 */
final class BlockGenerator
{
    // Bump on any change to the emitted source to invalidate cached PTX.
    public const VERSION = '1';

    /**
     * Inclusive scan of input0 with three entries: the first level, _acc for
     * accumulator levels and _add. Integers scan as 64-bit accumulators, as
     * reductions do; floats must have the kernel precision.
     */
    public function scan(Reduction $operation, FloatType|IntegerType $type): string
    {
        [$accumulator, $combine, $helpers] = self::combine($operation, $type);
        $load = $type instanceof IntegerType ? ReductionGenerator::widen($type, 'input[k]') : 'input[k]';
        $entry = ReductionGenerator::entry('photon_scan', $type);
        return $helpers
            . "static __device__ __forceinline__ $accumulator photon_combine($accumulator a, $accumulator b)\n{\n    return $combine;\n}\n"
            . self::scanKernels($entry, Symbols::element($type), $accumulator, $load);
    }

    /**
     * Counts integer values in [0, bins) into 64-bit counters. Blocks count
     * in shared memory when the bins fit, then add their counts to the
     * output. Values outside the bins set status 7.
     */
    public function histogram(IntegerType $type): string
    {
        $entry = ReductionGenerator::entry('photon_histogram', $type);
        $element = Symbols::element($type);
        $value = ReductionGenerator::widen($type, 'input0[i]');
        return <<<CUDA
        extern "C" __global__ void {$entry}(
            const $element* input0,
            unsigned long long* counts,
            unsigned long long n,
            unsigned long long bins,
            unsigned long long local,
            int* status)
        {
            extern __shared__ unsigned int shared[];
            if (local) {
                for (unsigned long long k = threadIdx.x; k < bins; k += blockDim.x) shared[k] = 0;
                __syncthreads();
            }
            unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
            for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
                unsigned long long v = $value;
                if (v >= bins) {
                    atomicExch(status, 7);
                } else if (local) {
                    atomicAdd(&shared[v], 1u);
                } else {
                    atomicAdd(&counts[v], 1ull);
                }
            }
            if (local) {
                __syncthreads();
                for (unsigned long long k = threadIdx.x; k < bins; k += blockDim.x) {
                    if (shared[k]) atomicAdd(&counts[k], (unsigned long long)shared[k]);
                }
            }
        }

        CUDA;
    }

    /**
     * Stable least-significant-digit radix sort, one byte per pass. Keys map
     * each element to an unsigned integer in ascending order: signed
     * integers flip the sign bit, and floats flip the sign bit of positive
     * values and every bit of negative values, so -NaN < -INF < -0.0 < +0.0
     * < INF < NaN. The count entry writes digit-major tile counts, the _acc
     * and _add entries scan them, and _scatter ranks equal digits with warp
     * ballots, so equal keys keep their input order.
     *
     * With $indexes, each pass also moves the UInt32 input position of its
     * element. The first pass has no positions to read and takes i, and the
     * last one has no keys to write, so each gets a null pointer.
     */
    public function sort(FloatType|IntegerType $type, bool $indexes = false): string
    {
        $entry = ReductionGenerator::entry($indexes ? 'photon_argsort' : 'photon_sort', $type);
        $parameters = $indexes ? "\n    const unsigned int* from,\n    unsigned int* to," : '';
        $store = $indexes ? <<<'CUDA'
        {
                        unsigned long long at = start[digit] + before + __popc(peers & ((1u << lane) - 1u));
                        if (out) out[at] = x;
                        to[at] = from ? from[i] : (unsigned int)i;
                    }
        CUDA : 'out[start[digit] + before + __popc(peers & ((1u << lane) - 1u))] = x;';
        $element = Symbols::element($type);
        $key = match ($type) {
            IntegerType::UInt8, IntegerType::UInt32, IntegerType::UInt64 => '(unsigned long long)x',
            IntegerType::Int32 => '(unsigned long long)((unsigned int)x ^ 0x80000000u)',
            IntegerType::Int64 => '(unsigned long long)x ^ 0x8000000000000000ull',
            FloatType::Float32 => '(unsigned long long)((__float_as_uint(x) & 0x80000000u) ? ~__float_as_uint(x) : (__float_as_uint(x) | 0x80000000u))',
            FloatType::Float64 => '(unsigned long long)((__double_as_longlong(x) < 0) ? ~__double_as_longlong(x) : (__double_as_longlong(x) | 0x8000000000000000ll))',
        };
        $scan = "static __device__ __forceinline__ unsigned long long photon_combine(unsigned long long a, unsigned long long b)\n{\n    return a + b;\n}\n"
            . self::scanKernels($entry . '_counts', 'unsigned long long', 'unsigned long long', 'input[k]', false);
        return <<<CUDA
        static __device__ __forceinline__ unsigned int photon_digit($element x, unsigned long long shift)
        {
            return (unsigned int)(($key) >> shift) & 255u;
        }

        extern "C" __global__ void {$entry}(
            const $element* input0,
            unsigned long long* counts,
            unsigned long long n,
            unsigned long long shift)
        {
            __shared__ unsigned int digits[256];
            digits[threadIdx.x] = 0;
            __syncthreads();
            unsigned long long base = (unsigned long long)blockIdx.x * 2048;
            for (unsigned int round = 0; round < 8; ++round) {
                unsigned long long i = base + round * 256 + threadIdx.x;
                if (i < n) atomicAdd(&digits[photon_digit(input0[i], shift)], 1u);
            }
            __syncthreads();
            counts[(unsigned long long)threadIdx.x * gridDim.x + blockIdx.x] = digits[threadIdx.x];
        }

        $scan
        extern "C" __global__ void {$entry}_scatter(
            const $element* input0,
            $element* out,$parameters
            const unsigned long long* counts,
            const unsigned long long* offsets,
            unsigned long long n,
            unsigned long long shift)
        {
            __shared__ unsigned long long start[256];
            __shared__ unsigned int warps[8][256];
            unsigned int lane = threadIdx.x & 31;
            unsigned int warp = threadIdx.x >> 5;
            unsigned long long own = (unsigned long long)threadIdx.x * gridDim.x + blockIdx.x;
            // The scan is inclusive: subtract this tile's own count.
            start[threadIdx.x] = offsets[own] - counts[own];
            unsigned long long base = (unsigned long long)blockIdx.x * 2048;
            for (unsigned int round = 0; round < 8; ++round) {
                for (unsigned int w = 0; w < 8; ++w) warps[w][threadIdx.x] = 0;
                __syncthreads();
                unsigned long long i = base + round * 256 + threadIdx.x;
                bool valid = i < n;
                $element x = valid ? input0[i] : ($element)0;
                unsigned int digit = valid ? photon_digit(x, shift) : 0u;
                unsigned int peers = __ballot_sync(0xffffffffu, valid);
                for (unsigned int bit = 0; bit < 8; ++bit) {
                    unsigned int set = __ballot_sync(0xffffffffu, (digit >> bit) & 1u);
                    peers &= ((digit >> bit) & 1u) ? set : ~set;
                }
                if (valid && lane == (unsigned int)(__ffs(peers) - 1)) warps[warp][digit] = __popc(peers);
                __syncthreads();
                if (valid) {
                    unsigned int before = 0;
                    for (unsigned int w = 0; w < warp; ++w) before += warps[w][digit];
                    $store
                }
                __syncthreads();
                unsigned int total = 0;
                for (unsigned int w = 0; w < 8; ++w) total += warps[w][threadIdx.x];
                start[threadIdx.x] += total;
                __syncthreads();
            }
        }

        CUDA;
    }

    /**
     * A map over indexes, input0, that reads elements of the value table,
     * input1 with its length in input2. Elements move as raw bits. Indexes
     * outside the values set status 9.
     */
    public function gather(FloatType|IntegerType $values, IntegerType $indexes): string
    {
        [$entry, $element] = match ($values->width()) {
            1 => ['photon_map_u8', 'unsigned char'],
            4 => ['photon_map_f32', 'unsigned int'],
            8 => ['photon_map', 'unsigned long long'],
        };
        $index = Symbols::element($indexes);
        // Negative indexes widen to values above every length.
        $wide = ReductionGenerator::widen($indexes, 'input0[i]');
        return <<<CUDA
        extern "C" __global__ void {$entry}_bts(
            const $index* input0,
            const $element* input1,
            unsigned long long input2,
            $element* out,
            unsigned long long n,
            int* status)
        {
            unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            unsigned long long k = $wide;
            if (k >= input2) {
                atomicExch(status, 9);
                return;
            }
            out[i] = input1[k];
        }

        CUDA;
    }

    /**
     * @return array{string, string, string} Accumulator type, combine
     *         expression of an earlier a and a later b, and helpers.
     */
    private static function combine(Reduction $operation, FloatType|IntegerType $type): array
    {
        if ($type instanceof IntegerType) {
            $order = $type === IntegerType::UInt64 ? 'b %s a' : '(long long)b %s (long long)a';
            return ['unsigned long long', match ($operation) {
                Reduction::Sum => 'a + b',
                Reduction::BitAnd => 'a & b',
                Reduction::BitOr => 'a | b',
                Reduction::BitXor => 'a ^ b',
                Reduction::Min => sprintf($order, '<') . ' ? b : a',
                Reduction::Max => sprintf($order, '>') . ' ? b : a',
            }, ''];
        }
        if (in_array($operation, [Reduction::BitAnd, Reduction::BitOr, Reduction::BitXor], true)) {
            throw new \InvalidArgumentException('Bitwise scans require integer elements');
        }
        $single = $type === FloatType::Float32;
        $scalar = $single ? 'float' : 'double';
        $suffix = $single ? 'f' : '';
        $cast = $single ? '__float_as_uint' : '__double_as_longlong';
        $magnitude = $single ? '0x7fffffffu' : '0x7fffffffffffffffull';
        $infinity = $single ? '0x7f800000u' : '0x7ff0000000000000ull';
        $isnan = "static __device__ __forceinline__ bool photon_isnan($scalar x)\n{\n    return ($cast(x) & $magnitude) > $infinity;\n}\n";
        return [$scalar, match ($operation) {
            Reduction::Sum => 'a + b',
            Reduction::Min => "photon_isnan(a) || photon_isnan(b) ? a + b : fmin{$suffix}(a, b)",
            Reduction::Max => "photon_isnan(a) || photon_isnan(b) ? a + b : fmax{$suffix}(a, b)",
        }, $isnan];
    }

    /**
     * The first level reads elements of $element through $load, a
     * sprintf-free expression of the input pointer and index k. The _acc
     * entry scans accumulators, in place when input and out coincide, and
     * _add combines each later tile with the inclusive total before it.
     */
    private static function scanKernels(string $entry, string $element, string $accumulator, string $load, bool $first = true): string
    {
        $level = static fn (string $name, string $input, string $value): string => <<<CUDA
        extern "C" __global__ void {$name}(
            const $input* input,
            $accumulator* out,
            $accumulator* totals,
            unsigned long long n)
        {
            __shared__ $accumulator values[256];
            unsigned int lane = threadIdx.x;
            unsigned long long base = (unsigned long long)blockIdx.x * 2048 + lane * 8;
            $accumulator running[8];
            unsigned int m = 0;
            $accumulator a = 0;
            for (unsigned int j = 0; j < 8; ++j) {
                unsigned long long k = base + j;
                if (k < n) {
                    $accumulator x = $value;
                    a = j == 0 ? x : photon_combine(a, x);
                    running[j] = a;
                    m = j + 1;
                }
            }
            values[lane] = a;
            __syncthreads();
            // Lanes without elements follow every valid lane, so valid lanes
            // combine only valid values.
            for (unsigned int step = 1; step < 256; step <<= 1) {
                $accumulator before = lane >= step ? values[lane - step] : a;
                __syncthreads();
                if (lane >= step) values[lane] = photon_combine(before, values[lane]);
                __syncthreads();
            }
            if (m) {
                $accumulator prefix = lane ? values[lane - 1] : a;
                for (unsigned int j = 0; j < m; ++j) out[base + j] = lane ? photon_combine(prefix, running[j]) : running[j];
                if (totals && (lane == 255 || base + m >= n)) totals[blockIdx.x] = values[lane];
            }
        }

        CUDA;
        $code = $first ? $level($entry, $element, $load) : '';
        $code .= $level("{$entry}_acc", $accumulator, 'input[k]');
        return $code . <<<CUDA
        extern "C" __global__ void {$entry}_add(
            const $accumulator* totals,
            $accumulator* data,
            unsigned long long n)
        {
            if (blockIdx.x == 0) return;
            $accumulator prefix = totals[blockIdx.x - 1];
            unsigned long long base = (unsigned long long)blockIdx.x * 2048 + threadIdx.x * 8;
            for (unsigned int j = 0; j < 8; ++j) {
                unsigned long long k = base + j;
                if (k < n) data[k] = photon_combine(prefix, data[k]);
            }
        }

        CUDA;
    }
}
