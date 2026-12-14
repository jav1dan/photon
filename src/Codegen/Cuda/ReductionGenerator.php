<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Runtime\Reduction;

final class ReductionGenerator
{
    // Bump on any change to the emitted source to invalidate cached PTX.
    public const VERSION = '3';

    public function generate(Reduction $operation, FloatType $type): string
    {
        $scalar = $type === FloatType::Float32 ? 'float' : 'double';
        $entry = $type === FloatType::Float32 ? 'photon_reduce_f32' : 'photon_reduce';
        return self::isnan($type) . self::kernel($operation, $type, $entry, "const $scalar* input", '', 'input[%s]');
    }

    /**
     * Fused map-reduce kernels. The first pass evaluates the map for each
     * index with $value, a sprintf format that receives the index variable,
     * and may report a division by zero through the status word. The _fold
     * entry reduces the partial results like the plain reduction.
     */
    public static function fused(
        Reduction $operation,
        FloatType $type,
        string $entry,
        string $inputs,
        string $value,
    ): string {
        $scalar = $type === FloatType::Float32 ? 'float' : 'double';
        return self::isnan($type)
            . self::kernel($operation, $type, $entry, $inputs, ', int* status', $value)
            . self::kernel($operation, $type, "{$entry}_fold", "const $scalar* input", '', 'input[%s]');
    }

    private static function isnan(FloatType $type): string
    {
        $single = $type === FloatType::Float32;
        $scalar = $single ? 'float' : 'double';
        // Integer NaN tests keep the per-element loop off the FP64 units,
        // which run at a small fraction of FP32 speed on consumer GPUs.
        $cast = $single ? '__float_as_uint' : '__double_as_longlong';
        $magnitude = $single ? '0x7fffffffu' : '0x7fffffffffffffffull';
        $infinity = $single ? '0x7f800000u' : '0x7ff0000000000000ull';
        return <<<CUDA
        __device__ __forceinline__ bool photon_isnan($scalar x)
        {
            return ($cast(x) & $magnitude) > $infinity;
        }


        CUDA;
    }

    private static function kernel(
        Reduction $operation,
        FloatType $type,
        string $entry,
        string $inputs,
        string $trailing,
        string $load,
    ): string {
        $single = $type === FloatType::Float32;
        $scalar = $single ? 'float' : 'double';
        $suffix = $single ? 'f' : '';
        $quiet = $single ? '__uint_as_float(0x7fc00000u)' : '__longlong_as_double(0x7ff8000000000000ll)';
        $first = sprintf($load, 'i');
        $next = sprintf($load, 'j');
        $combine = match ($operation) {
            Reduction::Sum => 'a + b',
            Reduction::Min => "photon_isnan(a) || photon_isnan(b) ? a + b : fmin{$suffix}(a, b)",
            Reduction::Max => "photon_isnan(a) || photon_isnan(b) ? a + b : fmax{$suffix}(a, b)",
        };
        // Sum propagates NaN by itself. fmin and fmax skip NaN operands,
        // so the loop records NaN separately and restores it afterwards.
        [$leaf, $finish] = match ($operation) {
            Reduction::Sum => ['a = a + b;', ''],
            Reduction::Min, Reduction::Max => [
                sprintf('seen |= photon_isnan(b); a = f%s%s(a, b);', $operation === Reduction::Min ? 'min' : 'max', $suffix),
                "if (seen) a = $quiet;",
            ],
        };

        return <<<CUDA
        extern "C" __global__ void {$entry}(
            $inputs, $scalar* output, unsigned long long n$trailing)
        {
            __shared__ $scalar values[256];
            unsigned int lane = threadIdx.x;
            unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + lane;
            unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
            $scalar a = 0;
            if (i < n) {
                a = $first;
                bool seen = photon_isnan(a);
                for (unsigned long long j = i + stride; j < n; j += stride) {
                    $scalar b = $next;
                    $leaf
                }
                $finish
                (void)seen;
            }
            values[lane] = a;
            __syncthreads();
            for (unsigned int step = blockDim.x / 2; step; step >>= 1) {
                if (lane < step && i + step < n) {
                    a = values[lane];
                    $scalar b = values[lane + step];
                    values[lane] = $combine;
                }
                __syncthreads();
            }
            if (lane == 0) output[blockIdx.x] = values[0];
        }

        CUDA;
    }
}
