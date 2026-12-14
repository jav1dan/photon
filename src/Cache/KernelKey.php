<?php

declare(strict_types=1);

namespace Photon\Cache;

use Photon\Codegen\Cuda\Builtin;
use Photon\Codegen\Cuda\CompactionGenerator;
use Photon\Codegen\Cuda\ReductionGenerator;
use Photon\Runtime\Reduction;
use Photon\Memory\FloatType;
use Photon\Compiler\IR\KernelFunction;
use Photon\Compiler\IR\Position;

final readonly class KernelKey
{
    /** @var array<string, string> */
    public array $metadata;
    public string $hash;

    public function __construct(
        KernelFunction|Reduction|Builtin $kernel,
        string $target,
        string $nvrtc,
        FloatType $type = FloatType::Float64,
        string $layout = '',
        bool $filter = false,
    ) {
        $this->metadata = [
            'compiler' => '0.2.0',
            'ir' => '1',
            // Map, reduction and compaction sources come from separate generators.
            'generator' => match (true) {
                $kernel instanceof Reduction => 'reduction-' . ReductionGenerator::VERSION,
                $kernel instanceof Builtin => 'compaction-' . CompactionGenerator::VERSION,
                // Fused filters embed map statements in compaction kernels.
                $filter => 'filter-2-' . CompactionGenerator::VERSION,
                default => '2',
            },
            'precision' => $type->name,
            'layout' => $layout,
            'backend' => 'cuda',
            'abi' => '2',
            'target' => $target,
            'nvrtc' => $nvrtc,
            'flags' => "--gpu-architecture=$target --fmad=false"
                . (version_compare($nvrtc, '12.9', '>=') ? ' --no-cache' : ''),
            'function' => hash('sha256', serialize(self::normalize($kernel))),
        ];
        $this->hash = hash('sha256', json_encode($this->metadata, JSON_THROW_ON_ERROR));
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
