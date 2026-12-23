<?php

declare(strict_types=1);

namespace Photon\Cache;

use Photon\Backend\Cuda\NativeBridge;
use Photon\Codegen\Cuda\BlockGenerator;
use Photon\Codegen\Cuda\Builtin;
use Photon\Codegen\Cuda\CompactionGenerator;
use Photon\Codegen\Cuda\MatrixGenerator;
use Photon\Codegen\Cuda\MultiwordGenerator;
use Photon\Codegen\Cuda\ReductionGenerator;
use Photon\Runtime\Reduction;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Compiler\IR\FunctionCall;
use Photon\Compiler\IR\KernelFunction;
use Photon\Compiler\IR\Position;
use Photon\Compiler\Semantic\PairExtrema;

final readonly class KernelKey
{
    /** @var array<string, string> */
    public array $metadata;
    public string $hash;

    /** @param list<FloatType|IntegerType|null> $types Element types of buffer parameters. */
    public function __construct(
        KernelFunction|Reduction|Builtin $kernel,
        string $target,
        string $nvrtc,
        FloatType|IntegerType $type = FloatType::Float64,
        string $layout = '',
        bool $filter = false,
        ?Reduction $fused = null,
        array $types = [],
        /** Operation and limb count of multiword programs. */
        string $variant = '',
        /** Generated CUDA code, which identifies the program on disk. */
        ?string $source = null,
    ) {
        $metadata = [
            'compiler' => '0.3.0',
            'ir' => '1',
            // Map, reduction and compaction sources come from separate generators.
            'generator' => match (true) {
                $kernel instanceof Reduction => 'reduction-' . ReductionGenerator::VERSION,
                $kernel === Builtin::Compaction => 'compaction-' . CompactionGenerator::VERSION,
                $kernel === Builtin::Multiword => "multiword-$variant-" . MultiwordGenerator::VERSION,
                $kernel === Builtin::Matmul, $kernel === Builtin::Transpose => 'matrix-' . strtolower($kernel->name) . '-' . MatrixGenerator::VERSION,
                // Scans also depend on the operation.
                $kernel instanceof Builtin => 'block-' . strtolower($kernel->name) . '-' . strtolower($fused->name ?? '') . '-' . BlockGenerator::VERSION,
                // Fused filters embed map statements in compaction kernels.
                $filter => 'filter-2-' . CompactionGenerator::VERSION,
                // Fused map-reduce embeds map statements in reduction kernels.
                $fused !== null => 'map-reduce-' . strtolower($fused->name) . '-2-' . ReductionGenerator::VERSION,
                default => '2',
            },
            'precision' => $type->name,
            'layout' => $layout,
            // Element types of buffer parameters. The output type follows the result kind and precision.
            'types' => implode(',', array_map(static fn ($type): string => $type === null ? '-' : $type->name, $types)),
            'backend' => 'cuda',
            'abi' => (string) NativeBridge::ABI,
            'target' => $target,
            'nvrtc' => $nvrtc,
            'flags' => "--gpu-architecture=$target --fmad=false"
                . (version_compare($nvrtc, '12.9', '>=') ? ' --no-cache' : ''),
            'function' => hash('sha256', serialize(self::normalize($kernel))),
        ];
        // CUDA follows the min and max semantics of the compiling process.
        if ($kernel instanceof KernelFunction && self::callsMinMax($kernel)) {
            $metadata['minmax'] = PairExtrema::frameless() ? 'frameless' : 'variadic';
        }
        if ($source !== null) {
            $metadata['source'] = hash('sha256', $source);
        }
        $this->metadata = $metadata;
        $this->hash = hash('sha256', json_encode($this->metadata, JSON_THROW_ON_ERROR));
    }

    private static function callsMinMax(mixed $value): bool
    {
        if ($value instanceof FunctionCall && in_array($value->name, ['min', 'max'], true)) {
            return true;
        }
        $children = is_object($value) ? get_object_vars($value) : (is_array($value) ? $value : []);
        foreach ($children as $child) {
            if (self::callsMinMax($child)) {
                return true;
            }
        }
        return false;
    }

    // Preserve node kinds, enum cases, signature and operand order. Only
    // diagnostic positions depend on the physical location of the file.
    private static function normalize(mixed $value): mixed
    {
        if ($value instanceof Position) {
            return null;
        }
        if ($value instanceof \UnitEnum) {
            return [$value::class, $value->name];
        }
        if (is_object($value)) {
            return [$value::class, self::normalize(get_object_vars($value))];
        }
        if (is_array($value)) {
            return array_map(self::normalize(...), $value);
        }
        return is_float($value) ? pack('E', $value) : $value;
    }
}
