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
    /** @param bool|null $frameless Whether two-argument min and max follow PHP's frameless calls; null follows this process. */
    public function __construct(private readonly ?bool $frameless = null)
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
        $output ??= Resources::mapOutput($kernel, $type);
        $layout = $layout === '' ? self::layout($kernel) : $layout;
        if (($output instanceof IntegerType) !== ($kernel->returnType === ScalarType::Int64) && $kernel->returnType !== ScalarType::Boolean) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                $kernel->returnType === ScalarType::Int64 ? 'Int results require an integer output' : 'Float results require a floating-point output',
            );
        }
        // Keep arguments within 4096 bytes including output, length and status.
        [$signature, $declarations, $body, $helpers] = $this->parts($kernel, $type, $layout, 509, 'out[i] = %s; return;', $types);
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
        FloatType|IntegerType $type = FloatType::Float64,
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
        $layout = $layout === '' ? self::layout($kernel) : $layout;
        if (($layout[0] ?? 'b') !== 'b') {
            throw new \InvalidArgumentException('The first filter input must be a buffer');
        }
        // The scatter kernel adds offsets, output, length and status slots.
        if (!$kernel->parameters) {
            throw new \InvalidArgumentException('A filter needs a value parameter');
        }
        $values = $types[0] ?? Resources::preferred($kernel->parameters[0]->type, $type);
        [$signature, $declarations, $body, $helpers] = $this->parts($kernel, $type, $layout, 508, 'return %s;', $types);
        $entry = ReductionGenerator::entry('photon_filter', $values, $layout);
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
            Symbols::element($values),
            $parameters,
            "photon_predicate($arguments, i, status)",
        );
    }

    /**
     * Fuse a kernel into a reduction. The kernel becomes a device function that
     * the first reduction pass evaluates for each index, so no map result is
     * written. Bool kernels contribute 1.0 or 0.0, as maps store them.
     */
    /**
     * The reduction combines the map output: an integer output reduces as
     * 64-bit integers, and a float output must have the kernel precision.
     *
     * @param list<FloatType|IntegerType|null> $types
     */
    public function mapReduce(
        KernelFunction $kernel,
        Reduction $operation,
        FloatType|IntegerType $type = FloatType::Float64,
        string $layout = '',
        array $types = [],
    ): string {
        $layout = $layout === '' ? self::layout($kernel) : $layout;
        $output = Resources::mapOutput($kernel, $type);
        $precision = $type === FloatType::Float32 ? FloatType::Float32 : FloatType::Float64;
        if ($output instanceof FloatType && $output !== $precision) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                "Reduction requires {$precision->name} or integer map outputs",
            );
        }
        // The first pass adds output, length and status slots, as maps do.
        [$signature, $declarations, $body, $helpers] = $this->parts($kernel, $type, $layout, 509, 'return %s;', $types);
        $entry = ReductionGenerator::entry('photon_map_reduce', $output, $layout);
        $parameters = implode(",\n    ", $signature);
        $arguments = implode(', ', array_map(static fn (int $k): string => "input$k", array_keys($signature)));
        if ($output instanceof IntegerType) {
            $result = $kernel->returnType === ScalarType::Boolean ? 'bool' : 'long long';
            $value = <<<CUDA
            $helpers
            static __device__ __forceinline__ $result photon_value(
                $parameters,
                unsigned long long i,
                int* status)
            {
            $declarations
            $body
            }


            CUDA;
            // Reduce the values that a map would store.
            $element = Symbols::element($output);
            return $value . ReductionGenerator::integers(
                $operation,
                $output,
                $entry,
                implode(', ', $signature),
                ReductionGenerator::widen($output, "($element)photon_value($arguments, %s, status)"),
            );
        }
        $scalar = $this->scalar($precision);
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
            $precision,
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
            $element = $types[$index] ?? $parameter->table ?? Resources::preferred($parameter->type, $type);
            if ($parameter->table !== null && $element !== $parameter->table) {
                throw new CompilationException(
                    'PHT4002',
                    $kernel->position->file,
                    $kernel->position->line,
                    "Table \$$parameter->name requires a {$parameter->table->name} buffer",
                );
            }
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
        // A table takes two slots: its address and its length.
        $slots = count($kernel->parameters) + count(array_filter($kernel->parameters, static fn ($parameter): bool => $parameter->table !== null));
        if (!$kernel->parameters || $slots > $limit) {
            throw new CompilationException(
                'PHT4002',
                $kernel->position->file,
                $kernel->position->line,
                "CUDA requires between 1 and $limit input slots, and a table takes two",
            );
        }
        if ($layout !== '') {
            $expected = '';
            foreach ($kernel->parameters as $index => $parameter) {
                $expected .= $parameter->table !== null ? 'ts' : ($layout[strlen($expected)] ?? '-');
            }
            if (
                $layout !== $expected
                || strspn($layout, 'bst') !== strlen($layout)
                || !str_contains($layout, 'b') || !str_contains($layout, 's')
            ) {
                throw new \InvalidArgumentException('Invalid CUDA argument layout');
            }
        }
        $symbols = new Symbols($type, $this->frameless);
        $scalar = $symbols->scalar;
        $zero = $type === FloatType::Float32 ? '0.0f' : '0.0';
        $inputs = [];
        foreach ($kernel->parameters as $position => $parameter) {
            $index = count($inputs);
            $broadcast = ($layout[$index] ?? 'b') === 's';
            $element = $types[$position] ?? $parameter->table ?? Resources::preferred($parameter->type, $type);
            $inputs[] = $broadcast ? "unsigned long long input$index" : 'const ' . Symbols::element($element) . "* input$index";
            if ($parameter->table !== null) {
                $inputs[] = 'unsigned long long input' . ($index + 1);
            }
            $symbols->bind($parameter, $index, $broadcast, $element);
        }
        $body = (new StatementEmitter($symbols, $result))->block($kernel->body);
        // Called user functions, callees first, inlined so that the PTX
        // check of constant-time kernels sees one function.
        $functions = '';
        foreach ($kernel->helpers as $helper) {
            $local = new Symbols($type, $this->frameless);
            $parameters = [...array_map($local->parameter(...), $helper->parameters), 'int* status'];
            $code = (new StatementEmitter($local, 'return %s;'))->block($helper->body);
            $declarations = $local->declarations();
            $functions .= "\nstatic __device__ __forceinline__ {$local->type($helper->returnType)} " . Symbols::function($helper->name)
                . '(' . implode(', ', $parameters) . ")\n{\n" . ($declarations === '' ? '' : "$declarations\n") . "$code\n}\n";
            $symbols->absorb($local);
        }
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
        return [$inputs, $symbols->declarations(), $body, $helpers . $symbols->helpers() . $functions];
    }

    /**
     * The argument layout when every other argument is a buffer: '' for
     * kernels without tables or indexes, else 'b' per buffer, 'ts' per
     * table and 's' per #[Row] or #[Column] parameter.
     */
    public static function layout(KernelFunction $kernel): string
    {
        $layout = '';
        foreach ($kernel->parameters as $parameter) {
            $layout .= match (true) {
                $parameter->table !== null => 'ts',
                $parameter->index !== null => 's',
                default => 'b',
            };
        }
        return strspn($layout, 'b') === strlen($layout) ? '' : $layout;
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
