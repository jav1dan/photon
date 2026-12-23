<?php

declare(strict_types=1);

namespace Photon\Backend;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Compiler\IR\KernelFunction;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Backend\Contracts\Backend;
use Photon\Exception\BufferException;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\Buffer;
use Photon\Runtime\CompiledKernel;
use Photon\Runtime\KernelDefinition;
use Photon\Runtime\Reduction;

/**
 * Non-owning indexes scoped to one backend. Handles retain their release
 * callbacks until released, while weak keys allow automatic reclamation.
 *
 * @internal
 * @template B of int|string
 * @template K of int|\Closure
 */
final class Resources
{
    /** @var \WeakMap<Buffer, B> */
    private readonly \WeakMap $buffers;
    /** @var \WeakMap<CompiledKernel, K> */
    private readonly \WeakMap $kernels;

    public function __construct(private readonly FloatType|IntegerType $type = FloatType::Float64)
    {
        $this->buffers = new \WeakMap();
        $this->kernels = new \WeakMap();
    }

    /**
     * @param B $data
     * @param \Closure(B, int): string $read
     * @param (\Closure(B): void)|null $free
     */
    public function buffer(
        int $length,
        int|string $data,
        \Closure $read,
        ?\Closure $free = null,
        FloatType|IntegerType|null $type = null,
    ): Buffer {
        $buffer = new Buffer(
            $length,
            fn (Buffer $key): string => $read($this->buffers[$key], $length),
            function (Buffer $key) use ($free): void {
                if ($free !== null) {
                    $free($this->buffers[$key]);
                }
                unset($this->buffers[$key]);
            },
            $type ?? $this->type,
        );
        $this->buffers[$buffer] = $data;
        return $buffer;
    }

    /**
     * @param K $data
     * @param (\Closure(K): void)|null $free
     */
    public function kernel(KernelFunction $ir, int|\Closure $data, ?\Closure $free = null): CompiledKernel
    {
        $kernel = new CompiledKernel(
            count($ir->parameters),
            function (CompiledKernel $key) use ($free): void {
                if ($free !== null) {
                    $free($this->kernels[$key]);
                }
                unset($this->kernels[$key]);
            },
            $ir->returnType === ScalarType::Boolean,
            array_map(static fn ($parameter): ScalarType => $parameter->type, $ir->parameters),
            $ir->returnType,
            $ir->output,
            array_map(static fn ($parameter): FloatType|IntegerType|null => $parameter->table, $ir->parameters),
            array_map(static fn ($parameter): ?string => $parameter->index, $ir->parameters),
        );
        $this->kernels[$kernel] = $data;
        return $kernel;
    }

    /**
     * The element type for a value of this kind: the backend type when the
     * kinds match, otherwise Float64 or Int64. Bool results take the
     * backend type. Outputs and buffers that a call does not supply, such
     * as those compiled ahead of a call, use it.
     */
    public static function preferred(ScalarType $kind, FloatType|IntegerType $backend): FloatType|IntegerType
    {
        return match ($kind) {
            ScalarType::Int64 => $backend instanceof IntegerType ? $backend : IntegerType::Int64,
            ScalarType::Float64 => $backend instanceof FloatType ? $backend : FloatType::Float64,
            ScalarType::Boolean => $backend,
        };
    }

    /** Float type that kernels on this backend compute in. */
    public static function precision(FloatType|IntegerType $backend): FloatType
    {
        return $backend === FloatType::Float32 ? FloatType::Float32 : FloatType::Float64;
    }

    /**
     * Float reductions take buffers of the backend precision, integer
     * reductions any integer type.
     */
    public static function reducible(FloatType|IntegerType $type, FloatType|IntegerType $backend, Reduction $operation): void
    {
        if ($type instanceof IntegerType) {
            return;
        }
        if (in_array($operation, [Reduction::BitAnd, Reduction::BitOr, Reduction::BitXor], true)) {
            throw new BufferException('Bitwise reductions require integer buffers');
        }
        $precision = self::precision($backend);
        if ($type !== $precision) {
            throw new BufferException("Reduction requires {$precision->name} or integer buffers");
        }
    }

    /**
     * Result of reducing an empty buffer: the identity of the operation.
     *
     * @return list<float>|list<int>
     */
    public static function identity(Reduction $operation, FloatType|IntegerType $type): array
    {
        return match ($operation) {
            Reduction::Min, Reduction::Max => throw new BufferException('Minimum and maximum require a nonempty buffer'),
            Reduction::BitAnd => [-1],
            default => $type instanceof IntegerType ? [0] : [0.0],
        };
    }

    /** Result type of a reduction: 64-bit for integers, signed for Int32 and Int64 inputs. */
    public static function reduced(FloatType|IntegerType $type): FloatType|IntegerType
    {
        return match ($type) {
            IntegerType::Int32, IntegerType::Int64 => IntegerType::Int64,
            IntegerType::UInt8, IntegerType::UInt32, IntegerType::UInt64 => IntegerType::UInt64,
            default => $type,
        };
    }

    public function output(ScalarType $result, FloatType|IntegerType|null $declared = null): FloatType|IntegerType
    {
        return $declared ?? self::preferred($result, $this->type);
    }

    /** Output type of a map: the #[Output] type or the preferred type of the result. */
    public static function mapOutput(KernelFunction $kernel, FloatType|IntegerType $backend): FloatType|IntegerType
    {
        return $kernel->output ?? self::preferred($kernel->returnType, $backend);
    }

    /** @return list<FloatType|IntegerType> */
    public static function defaults(KernelFunction $kernel, FloatType|IntegerType $backend): array
    {
        return array_map(static fn ($parameter) => $parameter->table ?? self::preferred($parameter->type, $backend), $kernel->parameters);
    }

    /** Validate a histogram input and its bin count. */
    public static function histogram(Buffer $values, int $bins): void
    {
        if (!$values->type instanceof IntegerType) {
            throw new BufferException('Histograms count integer buffers');
        }
        if ($bins < 1 || $bins > 1 << 32) {
            throw new BufferException('Expected between 1 and 4294967296 bins');
        }
    }

    /** Validate the indexes of a gather and return their type. */
    public static function indexes(Buffer $indexes): IntegerType
    {
        return $indexes->type instanceof IntegerType
            ? $indexes->type
            : throw new BufferException('Gather takes an integer buffer of indexes');
    }

    /** Positions of a sort are UInt32 values. */
    public static function sortable(Buffer $values): void
    {
        if ($values->count() > 1 << 32) {
            throw new BufferException('Argsort takes at most 4294967296 elements');
        }
    }

    /** @return B */
    public function data(Buffer $input): int|string
    {
        $input->count();
        return $this->buffers[$input] ?? throw new BufferException('Incompatible input buffers');
    }

    /**
     * Validate two equal-length inputs owned by this backend.
     *
     * @return array{B, B}
     */
    public function pair(Buffer $values, Buffer $mask): array
    {
        $data = [$this->data($values), $this->data($mask)];
        if ($values->count() !== $mask->count()) {
            throw new BufferException('Input lengths differ');
        }
        return $data;
    }

    /** @return K */
    private function resolve(CompiledKernel $kernel): int|\Closure
    {
        return $this->kernels[$kernel] ?? throw new KernelExecutionException('Foreign or released kernel');
    }

    /**
     * Int parameters take integer buffers and int arguments. Float
     * parameters take floating-point buffers and float or int arguments.
     * #[Table] parameters take a buffer of their element type and any length.
     * #[Row] and #[Column] parameters take the positive row length.
     *
     * @param array<Buffer|float|int> $inputs
     * @param \Closure(K, list<B|float|IntegerArgument|TableArgument|IndexArgument>, int, list<FloatType|IntegerType|null>, FloatType|IntegerType): Buffer $launch
     */
    public function execute(
        Backend $owner,
        KernelDefinition|CompiledKernel $kernel,
        array $inputs,
        \Closure $launch,
    ): Buffer {
        [$kinds, $result, $declared, $tables, $indexes] = $kernel instanceof KernelDefinition
            ? [
                array_map(static fn ($parameter): ScalarType => $parameter->type, $kernel->ir->parameters),
                $kernel->ir->returnType,
                $kernel->ir->output,
                array_map(static fn ($parameter): FloatType|IntegerType|null => $parameter->table, $kernel->ir->parameters),
                array_map(static fn ($parameter): ?string => $parameter->index, $kernel->ir->parameters),
            ]
            : [$kernel->parameters, $kernel->result, $kernel->output, $kernel->tables, $kernel->indexes];
        if (!$inputs || count($inputs) !== $kernel->arity) {
            throw new BufferException("Expected $kernel->arity input buffers");
        }
        $length = null;
        $data = [];
        $types = [];
        foreach (array_values($inputs) as $index => $input) {
            $integer = ($kinds[$index] ?? null) === ScalarType::Int64;
            $argument = $index + 1;
            $table = $tables[$index] ?? null;
            $position = $indexes[$index] ?? null;
            if ($position !== null) {
                if (!is_int($input) || $input < 1) {
                    throw new BufferException("Argument $argument is a $position index and takes the positive row length");
                }
                $data[] = new IndexArgument($input, $position === 'row');
                $types[] = null;
                continue;
            }
            if ($table !== null) {
                // Every index reads the whole table, so its length is free.
                if (!$input instanceof Buffer || $input->type !== $table) {
                    throw new BufferException("Argument $argument requires a $table->name table buffer");
                }
                $data[] = new TableArgument($this->data($input), $input->count());
                $types[] = $table;
                continue;
            }
            if (is_int($input) || is_float($input)) {
                if ($integer) {
                    $data[] = is_int($input) ? new IntegerArgument($input)
                        : throw new BufferException("Argument $argument requires an int or an integer buffer");
                } else {
                    // Ints convert to float, as for float parameters.
                    $data[] = (float) $input;
                }
                $types[] = null;
                continue;
            }
            if ($input->type instanceof IntegerType !== $integer) {
                throw new BufferException($integer
                    ? "Argument $argument requires an int or an integer buffer"
                    : "Argument $argument requires a float or a floating-point buffer");
            }
            $length ??= $input->count();
            if ($input->count() !== $length) {
                throw new BufferException('Input lengths differ');
            }
            $data[] = $this->data($input);
            $types[] = $input->type;
        }
        if ($length === null) {
            throw new BufferException('At least one input buffer is required');
        }
        $output = $this->output($result, $declared);
        if ($kernel instanceof CompiledKernel) {
            $compiled = $this->resolve($kernel);
            return $length === 0 ? $owner->allocate(0, $output) : $launch($compiled, $data, $length, $types, $output);
        }
        if ($length === 0) {
            return $owner->allocate(0, $output);
        }
        $temporary = $owner->compile($kernel);
        try {
            return $launch($this->resolve($temporary), $data, $length, $types, $output);
        } finally {
            $temporary->release();
        }
    }
}
