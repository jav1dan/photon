<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Compiler\IR;
use Photon\Exception\CompilationException;

final class Generator
{
    public function generate(IR\KernelFunction $kernel): string
    {
        $at = $kernel->position;
        if (count($kernel->parameters) !== 2) {
            throw new CompilationException('PHT1003', $at->file, $at->line, 'CUDA prototype requires two inputs');
        }
        $stmt = $kernel->body[0] ?? null;
        if (count($kernel->body) !== 1 || !$stmt instanceof IR\ReturnStatement
            || !$stmt->value instanceof IR\BinaryOperation || $stmt->value->operator !== IR\Arithmetic::Add
            || !$stmt->value->left instanceof IR\Variable || !$stmt->value->right instanceof IR\Variable) {
            throw new CompilationException(
                'PHT1004',
                $at->file,
                $stmt->position->line ?? $at->line,
                'CUDA prototype supports only addition'
            );
        }
        $order = [$stmt->value->left->name, $stmt->value->right->name];
        $parameters = [$kernel->parameters[0]->name, $kernel->parameters[1]->name];
        $expression = match ($order) {
            $parameters => 'a[i] + b[i]',
            array_reverse($parameters) => 'b[i] + a[i]',
            default => throw new CompilationException(
                'PHT1005',
                $at->file,
                $stmt->position->line,
                'Add each parameter exactly once'
            ),
        };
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
