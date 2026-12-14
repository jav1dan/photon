<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Compiler\IR\Float64Addition;

final class Generator
{
    public function generate(Float64Addition $sum): string
    {
        $expression = $sum->reversed ? 'b[i] + a[i]' : 'a[i] + b[i]';
        return <<<CUDA
        extern "C" __global__ void photon_map(const double* a, const double* b, double* out, unsigned long long n)
        {
            unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            out[i] = $expression;
        }
        CUDA;
    }
}
