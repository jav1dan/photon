<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Compiler\IR\KernelFunction;
use Photon\Exception\CompilationException;

final class Generator
{
    public function generate(KernelFunction $kernel): string
    {
        // Keep arguments within 4096 bytes including output, length and status.
        if (!$kernel->parameters || count($kernel->parameters) > 509) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                'CUDA requires between 1 and 509 input buffers',
            );
        }
        $symbols = new Symbols();
        $inputs = [];
        foreach ($kernel->parameters as $parameter) {
            $index = count($inputs);
            $inputs[] = "const double* input$index";
            $symbols->bind($parameter, $index);
        }
        $signature = implode(",\n    ", $inputs);
        $body = (new StatementEmitter($symbols))->block($kernel->body);
        $declarations = $symbols->declarations();
        return <<<CUDA
        static __device__ double photon_div(double x, double y, int* status)
        {
            if (y == 0.0) {
                atomicExch(status, 1);
                return 0.0;
            }
            return x / y;
        }

        extern "C" __global__ void photon_map(
            $signature,
            double* out,
            unsigned long long n,
            int* status)
        {
            unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
        $declarations
        $body
        }

        CUDA;
    }
}
