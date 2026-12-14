<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;

/**
 * Stable stream compaction over tiles of 2,048 elements: 256 threads process
 * eight rounds of 256 contiguous elements. The native runtime launches the
 * count, scan and scatter entries in that order.
 */
final class CompactionGenerator
{
    // Bump on any change to the emitted source to invalidate cached PTX.
    public const VERSION = '1';

    public function generate(FloatType $type): string
    {
        $single = $type === FloatType::Float32;
        $scalar = $single ? 'float' : 'double';
        $entry = $single ? 'photon_compact_f32' : 'photon_compact';
        // A nonzero mask keeps the element. Testing the bits instead of
        // comparing with zero keeps FP64 units out of the loop. Both signed
        // zeros drop the element. NaN compares unequal to zero and keeps it.
        $cast = $single ? '__float_as_uint' : '__double_as_longlong';
        $magnitude = $single ? '0x7fffffffu' : '0x7fffffffffffffffull';

        return <<<CUDA
        __device__ __forceinline__ bool photon_keep($scalar x)
        {
            return ($cast(x) & $magnitude) != 0;
        }

        extern "C" __global__ void {$entry}(
            const $scalar* mask, unsigned long long* counts, unsigned long long n)
        {
            unsigned long long base = (unsigned long long)blockIdx.x * 2048;
            unsigned int total = 0;
            for (unsigned int round = 0; round < 8; ++round) {
                unsigned long long i = base + round * 256 + threadIdx.x;
                total += __syncthreads_count(i < n && photon_keep(mask[i]));
            }
            if (threadIdx.x == 0) counts[blockIdx.x] = total;
        }

        // One block turns per-tile counts into exclusive offsets and stores
        // the total after the last tile.
        extern "C" __global__ void {$entry}_scan(
            unsigned long long* counts, unsigned long long blocks)
        {
            __shared__ unsigned long long values[256];
            unsigned int lane = threadIdx.x;
            unsigned long long carry = 0;
            for (unsigned long long base = 0; base < blocks; base += 256) {
                unsigned long long i = base + lane;
                unsigned long long own = i < blocks ? counts[i] : 0;
                values[lane] = own;
                __syncthreads();
                for (unsigned int step = 1; step < 256; step <<= 1) {
                    unsigned long long add = lane >= step ? values[lane - step] : 0;
                    __syncthreads();
                    values[lane] += add;
                    __syncthreads();
                }
                if (i < blocks) counts[i] = carry + values[lane] - own;
                carry += values[255];
                __syncthreads();
            }
            if (lane == 0) counts[blocks] = carry;
        }

        // Warp ballots rank kept elements inside each round. Rounds advance
        // in input order, so the output preserves the input order.
        extern "C" __global__ void {$entry}_scatter(
            const $scalar* values, const $scalar* mask,
            const unsigned long long* offsets, $scalar* out, unsigned long long n)
        {
            __shared__ unsigned int warps[8];
            unsigned int lane = threadIdx.x & 31;
            unsigned int warp = threadIdx.x >> 5;
            unsigned long long base = (unsigned long long)blockIdx.x * 2048;
            unsigned long long offset = offsets[blockIdx.x];
            for (unsigned int round = 0; round < 8; ++round) {
                unsigned long long i = base + round * 256 + threadIdx.x;
                bool keep = i < n && photon_keep(mask[i]);
                unsigned int ballot = __ballot_sync(0xffffffffu, keep);
                if (lane == 0) warps[warp] = __popc(ballot);
                __syncthreads();
                unsigned int before = 0;
                unsigned int total = 0;
                for (unsigned int w = 0; w < 8; ++w) {
                    before += w < warp ? warps[w] : 0;
                    total += warps[w];
                }
                if (keep) out[offset + before + __popc(ballot & ((1u << lane) - 1u))] = values[i];
                offset += total;
                __syncthreads();
            }
        }

        CUDA;
    }
}
