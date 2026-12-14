<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Compiler\IR\KernelFunction;
use Photon\Exception\CompilationException;

final class Generator
{
    public function generate(
        KernelFunction $kernel,
        FloatType $type = FloatType::Float64,
        string $layout = '',
    ): string {
        // Keep arguments within 4096 bytes including output, length and status.
        if (!$kernel->parameters || count($kernel->parameters) > 509) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                'CUDA requires between 1 and 509 input buffers',
            );
        }
        $symbols = new Symbols($type);
        $scalar = $symbols->scalar;
        $entry = $type === FloatType::Float32 ? 'photon_map_f32' : 'photon_map';
        if ($layout !== '') {
            if (
                strlen($layout) !== count($kernel->parameters)
                || strspn($layout, 'bs') !== strlen($layout)
                || !str_contains($layout, 'b') || !str_contains($layout, 's')
            ) {
                throw new \InvalidArgumentException('Invalid CUDA argument layout');
            }
            $entry .= "_$layout";
        }
        $zero = $type === FloatType::Float32 ? '0.0f' : '0.0';
        $inputs = [];
        foreach ($kernel->parameters as $parameter) {
            $index = count($inputs);
            $broadcast = ($layout[$index] ?? 'b') === 's';
            $inputs[] = $broadcast ? "unsigned long long input$index" : "const $scalar* input$index";
            $symbols->bind($parameter, $index, $broadcast);
        }
        $signature = implode(",\n    ", $inputs);
        $body = (new StatementEmitter($symbols))->block($kernel->body);
        $declarations = $symbols->declarations();
        return <<<CUDA
        static __device__ $scalar photon_div($scalar x, $scalar y, int* status)
        {
            if (y == $zero) {
                atomicExch(status, 1);
                return $zero;
            }
            return x / y;
        }

        extern "C" __global__ void {$entry}(
            $signature,
            $scalar* out,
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
