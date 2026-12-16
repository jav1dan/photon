<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

/**
 * Dense row-major matrix kernels for one float type.
 *
 * photon_matmul computes C = A B for A of m x k and B of k x n. A block of
 * 256 threads owns a 64 x 64 tile of C and walks k in steps of 16 through
 * shared memory; each thread accumulates a 4 x 4 grid of outputs, rows
 * ty + 16 i and columns tx + 16 j, so shared reads are broadcast or
 * consecutive and stores coalesce. Every output adds its k products in
 * order with separately rounded multiplication and addition, as the
 * compiler runs without fused multiply-add, so the CPU backend reproduces
 * each element bit for bit with a plain loop. Tiles past the edges read
 * zeros only where both A and B lie outside k, so padding adds 0 * 0.
 *
 * photon_transpose transposes a rows x columns matrix of any element
 * type through padded 32 x 32 shared tiles.
 */
final class MatrixGenerator
{
    // Bump on any change to the emitted source to invalidate cached PTX.
    public const VERSION = '1';

    public function matmul(FloatType $type): string
    {
        $t = Symbols::element($type);
        return <<<CUDA
        typedef unsigned long long u64;

        extern "C" __global__ void __launch_bounds__(256) photon_matmul(
            const $t* a, const $t* b, $t* c, u64 m, u64 n, u64 k)
        {
            __shared__ $t as[16][65];
            __shared__ $t bs[16][64];
            const int tx = threadIdx.x & 15;
            const int ty = threadIdx.x >> 4;
            const u64 row0 = (u64)blockIdx.y * 64;
            const u64 col0 = (u64)blockIdx.x * 64;
            $t acc[4][4];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = 0;
            for (u64 base = 0; base < k; base += 16) {
                for (int l = 0; l < 4; ++l) {
                    int e = threadIdx.x + l * 256;
                    int r = e >> 4, q = e & 15;
                    u64 gr = row0 + r, gq = base + q;
                    as[q][r] = gr < m && gq < k ? a[gr * k + gq] : ($t)0;
                    int s = e >> 6, p = e & 63;
                    u64 gs = base + s, gp = col0 + p;
                    bs[s][p] = gs < k && gp < n ? b[gs * n + gp] : ($t)0;
                }
                __syncthreads();
                #pragma unroll
                for (int q = 0; q < 16; ++q) {
                    $t x[4], y[4];
                    for (int i = 0; i < 4; ++i)
                        x[i] = as[q][ty + 16 * i];
                    for (int j = 0; j < 4; ++j)
                        y[j] = bs[q][tx + 16 * j];
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = acc[i][j] + x[i] * y[j];
                }
                __syncthreads();
            }
            for (int i = 0; i < 4; ++i) {
                u64 r = row0 + ty + 16 * i;
                if (r >= m)
                    continue;
                for (int j = 0; j < 4; ++j) {
                    u64 p = col0 + tx + 16 * j;
                    if (p < n)
                        c[r * n + p] = acc[i][j];
                }
            }
        }

        CUDA;
    }

    public function transpose(FloatType|IntegerType $type): string
    {
        $t = Symbols::element($type);
        return <<<CUDA
        typedef unsigned long long u64;

        extern "C" __global__ void __launch_bounds__(256) photon_transpose(
            const $t* a, $t* out, u64 rows, u64 columns)
        {
            __shared__ $t tile[32][33];
            const u64 x = (u64)blockIdx.x * 32 + threadIdx.x;
            for (int dy = threadIdx.y; dy < 32; dy += 8) {
                u64 y = (u64)blockIdx.y * 32 + dy;
                if (x < columns && y < rows)
                    tile[dy][threadIdx.x] = a[y * columns + x];
            }
            __syncthreads();
            const u64 tx = (u64)blockIdx.y * 32 + threadIdx.x;
            for (int dy = threadIdx.y; dy < 32; dy += 8) {
                u64 ty = (u64)blockIdx.x * 32 + dy;
                if (tx < rows && ty < columns)
                    out[ty * rows + tx] = tile[threadIdx.x][dy];
            }
        }

        CUDA;
    }
}
