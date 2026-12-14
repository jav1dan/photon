<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Backend\Resources;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Compiler\IR\KernelFunction;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\CompilationException;
use Photon\Runtime\Reduction;

final class Generator
{
    /** @param int $php PHP_VERSION_ID whose min and max semantics CUDA follows. */
    public function __construct(private readonly int $php = PHP_VERSION_ID)
    {
    }

    /**
     * The backend type selects the float precision of the computation and
     * the default element types. Buffer parameters may have other element
     * types of the same kind, and the output another type.
     *
     * @param list<FloatType|IntegerType|null> $types Element types of buffer parameters.
     */
    public function generate(
        KernelFunction $kernel,
        FloatType|IntegerType $type = FloatType::Float64,
        string $layout = '',
        array $types = [],
        FloatType|IntegerType|null $output = null,
    ): string {
        $output ??= Resources::preferred($kernel->returnType, $type);
        if (($output instanceof IntegerType) !== ($kernel->returnType === ScalarType::Int64) && $kernel->returnType !== ScalarType::Boolean) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                $kernel->returnType === ScalarType::Int64 ? 'Int results require an integer output' : 'Float results require a floating-point output',
            );
        }
        // Keep arguments within 4096 bytes including output, length and status.
        [$signature, $declarations, $body, $helpers] = $this->parts($kernel, $type, $layout, 509, 'out[i] = %s;', $types);
        // The native loader picks the entry by output width.
        $entry = self::entry(match ($output->width()) {
            1 => 'photon_map_u8',
            4 => 'photon_map_f32',
            8 => 'photon_map',
        }, $layout);
        $parameters = implode(",\n    ", $signature);
        return <<<CUDA
        $helpers
        extern "C" __global__ void {$entry}(
            $parameters,
            {$this->element($output)}* out,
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

    /**
     * Fuse a bool kernel into stable compaction. The predicate becomes a device
     * function that the count and scatter kernels evaluate for each index, so
     * no mask buffer is written. The first input must be a buffer: it supplies
     * the kept values.
     */
    /** @param list<FloatType|IntegerType|null> $types */
    public function filter(
        KernelFunction $kernel,
        FloatType $type = FloatType::Float64,
        string $layout = '',
        array $types = [],
    ): string {
        if ($kernel->returnType !== ScalarType::Boolean) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                'Filter requires a kernel that returns bool',
            );
        }
        if (($layout[0] ?? 'b') !== 'b') {
            throw new \InvalidArgumentException('The first filter input must be a buffer');
        }
        // The scatter kernel adds offsets, output, length and status slots.
        if (($types[0] ?? $type) !== $type) {
            throw new \InvalidArgumentException("Filters keep {$type->name} values");
        }
        [$signature, $declarations, $body, $helpers] = $this->parts($kernel, $type, $layout, 508, 'return %s;', $types);
        $entry = self::entry($type === FloatType::Float32 ? 'photon_filter_f32' : 'photon_filter', $layout);
        $parameters = implode(",\n    ", $signature);
        $arguments = implode(', ', array_map(static fn (int $k): string => "input$k", array_keys($signature)));
        $predicate = <<<CUDA
        $helpers
        static __device__ __forceinline__ bool photon_predicate(
            $parameters,
            unsigned long long i,
            int* status)
        {
        $declarations
        $body
        }

        CUDA;
        return $predicate . CompactionGenerator::kernels(
            $entry,
            $this->scalar($type),
            $parameters,
            "photon_predicate($arguments, i, status)",
        );
    }

    /**
     * Fuse a kernel into a reduction. The kernel becomes a device function that
     * the first reduction pass evaluates for each index, so no map result is
     * written. Bool kernels contribute 1.0 or 0.0, as maps store them.
     */
    /** @param list<FloatType|IntegerType|null> $types */
    public function mapReduce(
        KernelFunction $kernel,
        Reduction $operation,
        FloatType $type = FloatType::Float64,
        string $layout = '',
        array $types = [],
    ): string {
        if ($kernel->returnType === ScalarType::Int64) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                'Reduction requires a kernel that returns float or bool',
            );
        }
        // The first pass adds output, length and status slots, as maps do.
        [$signature, $declarations, $body, $helpers] = $this->parts($kernel, $type, $layout, 509, 'return %s;', $types);
        $entry = self::entry($type === FloatType::Float32 ? 'photon_map_reduce_f32' : 'photon_map_reduce', $layout);
        $parameters = implode(",\n    ", $signature);
        $arguments = implode(', ', array_map(static fn (int $k): string => "input$k", array_keys($signature)));
        $scalar = $this->scalar($type);
        $value = <<<CUDA
        $helpers
        static __device__ __forceinline__ $scalar photon_value(
            $parameters,
            unsigned long long i,
            int* status)
        {
        $declarations
        $body
        }


        CUDA;
        return $value . ReductionGenerator::fused(
            $operation,
            $type,
            $entry,
            implode(', ', $signature),
            "photon_value($arguments, %s, status)",
        );
    }

    /**
     * @param list<FloatType|IntegerType|null> $types
     * @return array{list<string>, string, string, string}
     */
    private function parts(KernelFunction $kernel, FloatType|IntegerType $type, string $layout, int $limit, string $result, array $types): array
    {
        if ($types !== [] && count($types) !== count($kernel->parameters)) {
            throw new \InvalidArgumentException('Expected one element type per parameter');
        }
        foreach ($kernel->parameters as $index => $parameter) {
            $element = $types[$index] ?? Resources::preferred($parameter->type, $type);
            if (($parameter->type === ScalarType::Int64) !== $element instanceof IntegerType) {
                throw new CompilationException(
                    'PHT4002',
                    $kernel->position->file,
                    $kernel->position->line,
                    $parameter->type === ScalarType::Int64
                        ? "Int parameter \$$parameter->name requires integer buffers"
                        : "Float parameter \$$parameter->name requires floating-point buffers",
                );
            }
        }
        if (!$kernel->parameters || count($kernel->parameters) > $limit) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                "CUDA requires between 1 and $limit input buffers",
            );
        }
        if ($layout !== '') {
            if (
                strlen($layout) !== count($kernel->parameters)
                || strspn($layout, 'bs') !== strlen($layout)
                || !str_contains($layout, 'b') || !str_contains($layout, 's')
            ) {
                throw new \InvalidArgumentException('Invalid CUDA argument layout');
            }
        }
        $symbols = new Symbols($type, $this->php);
        $scalar = $symbols->scalar;
        $zero = $type === FloatType::Float32 ? '0.0f' : '0.0';
        $inputs = [];
        foreach ($kernel->parameters as $parameter) {
            $index = count($inputs);
            $broadcast = ($layout[$index] ?? 'b') === 's';
            $element = $types[$index] ?? Resources::preferred($parameter->type, $type);
            $inputs[] = $broadcast ? "unsigned long long input$index" : 'const ' . Symbols::element($element) . "* input$index";
            $symbols->bind($parameter, $index, $broadcast, $element);
        }
        $body = (new StatementEmitter($symbols, $result))->block($kernel->body);
        $helpers = <<<CUDA
        static __device__ $scalar photon_div($scalar x, $scalar y, int* status)
        {
            if (y == $zero) {
                atomicExch(status, 1);
                return $zero;
            }
            return x / y;
        }

        CUDA;
        return [$inputs, $symbols->declarations(), $body, $helpers . $symbols->helpers()];
    }

    private static function entry(string $base, string $layout): string
    {
        return $layout === '' ? $base : "{$base}_$layout";
    }

    private function scalar(FloatType $type): string
    {
        return $type === FloatType::Float32 ? 'float' : 'double';
    }

    private function element(FloatType|IntegerType $type): string
    {
        return Symbols::element($type);
    }
}
