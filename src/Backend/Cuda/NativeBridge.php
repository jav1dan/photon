<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use FFI;
use FFI\CData;
use Photon\Cache\KernelCache;
use Photon\Cache\KernelKey;
use Photon\Cache\Program;
use Photon\Compiler\Timings;
use Photon\Compiler\IR\KernelFunction;
use Photon\Codegen\Cuda\Generator;
use Photon\Codegen\Cuda\BlockGenerator;
use Photon\Codegen\Cuda\Builtin;
use Photon\Codegen\Cuda\CompactionGenerator;
use Photon\Codegen\Cuda\MatrixGenerator;
use Photon\Codegen\Cuda\MultiwordGenerator;
use Photon\Codegen\Cuda\ReductionGenerator;
use Photon\Exception\BackendUnavailableException;
use Photon\Exception\BufferException;
use Photon\Exception\CompilationException;
use Photon\Exception\DeviceException;
use Photon\Exception\KernelExecutionException;
use Photon\Exception\MemoryException;
use Photon\Exception\PhotonException;
use Photon\Runtime\Reduction;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Backend\IntegerArgument;
use Photon\Backend\Resources;
use Photon\Codegen\Cuda\ConstantTimePtx;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

/** @internal One CUDA context. All native pointers stay inside this binding. */
final class NativeBridge
{
    /** Version of native/include/photon.h. Raise it with every change to the C API. */
    public const int ABI = 5;

    /** @var NativeApi */
    private readonly object $api;
    private readonly CData $context;
    private bool $closed = false;
    private bool $deferred = false;

    /** @var array<string, int> */
    private array $modules = [];
    /**
     * Cache keys with the hash of the generated code, by the hash of the
     * request, so repeated operations generate no code.
     *
     * @var array<string, KernelKey>
     */
    private array $keys = [];
    private ?string $version = null;
    private ?string $architecture = null;

    /** A null ordinal opens the toolkit without initializing a CUDA context. */
    public function __construct(
        private readonly ?int $device = null,
        private readonly Generator $generator = new Generator(),
        private readonly KernelCache $cache = new KernelCache(),
        private readonly ?Timings $timings = null,
        private readonly FloatType|IntegerType $type = FloatType::Float64,
    ) {
        if ($device !== null && ($device < 0 || $device > 2147483647)) {
            throw new BackendUnavailableException('Invalid CUDA device ordinal');
        }
        $api = self::binding();
        $this->api = $api;
        $this->context = $api->new('photon_context *');
        if (
            $device !== null
            && $api->photon_context_create_typed($device, $type->width(), FFI::addr($this->context)) !== 0
        ) {
            throw new BackendUnavailableException($api->photon_last_error());
        }
    }

    /** The path in PHOTON_LIBRARY, or the build directory of this package. */
    public static function library(): string
    {
        $path = getenv('PHOTON_LIBRARY') ?: dirname(__DIR__, 3) . '/build/libphoton.so';
        // The loader would look up a bare name in the system directories.
        return str_starts_with($path, '/')
            ? $path
            : throw new BackendUnavailableException('PHOTON_LIBRARY must be an absolute path');
    }

    /** @return NativeApi */
    private static function binding(): object
    {
        // Keep FFI type descriptors alive across repeated CData field reads.
        // Only the declarations are shared. Contexts and handles stay local.
        /** @var NativeApi|null $binding */
        static $binding = null;
        if ($binding !== null) {
            return $binding;
        }
        if (!extension_loaded('ffi')) {
            throw new BackendUnavailableException('Enable PHP FFI for CUDA');
        }
        $root = dirname(__DIR__, 3);
        $header = @file_get_contents("$root/native/include/photon.h");
        if ($header === false) {
            throw new BackendUnavailableException('Missing native header');
        }
        $library = self::library();
        if (!is_file($library)) {
            throw new BackendUnavailableException("Missing $library: run photon build");
        }
        try {
            // Loading the full header fails on symbols that another version
            // lacks, so check the version alone first.
            /** @var NativeApi $probe */
            $probe = FFI::cdef('int photon_abi_version(void);', $library); // @phpstan-ignore varTag.nativeType (dynamic FFI declarations)
            $version = $probe->photon_abi_version();
            if ($version !== self::ABI) {
                throw new BackendUnavailableException(sprintf('Incompatible PHoton ABI %d, expected %d: rebuild %s with photon build', $version, self::ABI, $library));
            }
            /** @var NativeApi $api */
            $api = FFI::cdef($header, $library); // @phpstan-ignore varTag.nativeType (dynamic FFI declarations)
        } catch (FFI\Exception $error) {
            throw new BackendUnavailableException("Cannot load $library: " . $error->getMessage(), 0, $error);
        }
        return $binding = $api;
    }

    private function __clone()
    {
    }

    public function __destruct()
    {
        if (!$this->closed && $this->device !== null) {
            $this->closed = true;
            if ($this->api->photon_context_destroy($this->context) !== 0) {
                error_log($this->api->photon_last_error());
            }
        }
    }

    public function freeMemory(): int
    {
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_free_memory($this->context, $out));
        return $this->id($out);
    }

    /** Free the device blocks pooled for reuse by this context. */
    public function trim(): void
    {
        $this->check($this->api->photon_trim($this->context));
    }

    public function deviceCount(): int
    {
        $out = $this->api->new('int[1]');
        $this->check($this->api->photon_device_count($out));
        return $this->id($out);
    }

    public function nvrtcVersion(): string
    {
        if ($this->version === null) {
            $major = $this->api->new('int[1]');
            $minor = $this->api->new('int[1]');
            $this->check($this->api->photon_nvrtc_version($major, $minor));
            $this->version = $this->id($major) . '.' . $this->id($minor);
        }
        return $this->version;
    }

    public function info(?int $ordinal = null): DeviceInfo
    {
        $ordinal ??= $this->device ?? 0;
        $info = $this->api->new('photon_device');
        $this->check($this->api->photon_device_info($ordinal, FFI::addr($info)));
        /** @var object{name: CData, memory_bytes: int, major: int, minor: int, driver_version: int} $fields */
        $fields = $info;
        return new DeviceInfo(
            'cuda',
            FFI::string($fields->name),
            $ordinal,
            $fields->memory_bytes,
            "$fields->major.$fields->minor",
            $fields->driver_version,
        );
    }

    /**
     * @param list<FloatType|IntegerType|null> $types Element types of buffer parameters; empty selects the defaults.
     */
    public function compile(
        KernelFunction|Reduction|Builtin $kernel,
        ?string $target = null,
        string $layout = '',
        bool $filter = false,
        ?Reduction $fused = null,
        array $types = [],
        string $variant = '',
    ): Program {
        if ($kernel instanceof KernelFunction) {
            $types = $types === [] ? Resources::defaults($kernel, $this->type) : $types;
            if ($fused !== null) {
                Resources::reducible(Resources::mapOutput($kernel, $this->type), $this->type, $fused);
            }
            if ($kernel->public !== null && ($filter || $fused !== null)) {
                // Compaction and reduction combine values with data-dependent control flow.
                $at = $kernel->position;
                throw new CompilationException('PHT4004', $at->file, $at->line, 'Constant-time kernels run only as maps');
            }
        }
        $type = $this->type;
        if ($target === null) {
            $this->architecture ??= 'compute_' . str_replace('.', '', (string) $this->info()->computeCapability);
            $target = $this->architecture;
        }
        if (!preg_match('/^compute_([1-9][0-9]?)([0-9])$/D', $target, $parts)) {
            throw new PhotonException('Expected an architecture such as compute_86');
        }
        $filter = $filter && $kernel instanceof KernelFunction;
        $fused = ($kernel instanceof KernelFunction && !$filter) || $kernel === Builtin::Scan ? $fused : null;
        if ($kernel instanceof Reduction) {
            // A reduction takes one input; compaction takes values and a mask.
            $types = [$types[0] ?? Resources::precision($this->type)];
            Resources::reducible($types[0], $this->type, $kernel);
        } elseif ($kernel instanceof Builtin && $kernel !== Builtin::Compaction && $kernel !== Builtin::Gather) {
            $types = [$types[0] ?? $this->type];
        } elseif ($kernel instanceof Builtin) {
            $values = $types[0] ?? $this->type;
            $pair = [$values, $types[1] ?? $values];
            $types = $pair;
        }
        $pair ??= null;
        $generate = function () use ($kernel, $layout, $type, $filter, $fused, $types, $pair, $variant): string {
            $input = $types[0] ?? null;
            return match (true) {
                $kernel instanceof Reduction => $input instanceof IntegerType
                    ? (new ReductionGenerator())->integer($kernel, $input)
                    : (new ReductionGenerator())->generate($kernel, Resources::precision($type)),
                $kernel === Builtin::Multiword => (new MultiwordGenerator())->generate(
                    (string) strstr($variant, ':', true),
                    (int) substr((string) strstr($variant, ':'), 1),
                    $layout,
                ),
                $kernel === Builtin::Scan => (new BlockGenerator())->scan($fused ?? throw new \LogicException('Missing scan operation'), $input ?? $type),
                $kernel === Builtin::Histogram => (new BlockGenerator())->histogram($input instanceof IntegerType ? $input : throw new \LogicException('Histograms count integers')),
                $kernel === Builtin::Sort => (new BlockGenerator())->sort($input ?? $type),
                $kernel === Builtin::ArgSort => (new BlockGenerator())->sort($input ?? $type, true),
                $kernel === Builtin::Gather => (new BlockGenerator())->gather(
                    $input ?? $type,
                    $types[1] instanceof IntegerType ? $types[1] : throw new \LogicException('Gathers take integer indexes'),
                ),
                $kernel === Builtin::Matmul => (new MatrixGenerator())->matmul($input instanceof FloatType ? $input : throw new \LogicException('Matrix products take floats')),
                $kernel === Builtin::Transpose => (new MatrixGenerator())->transpose($input ?? $type),
                $kernel instanceof Builtin => (new CompactionGenerator())->generate(...($pair ?? throw new \LogicException('Missing compaction types'))),
                $filter => $this->generator->filter($kernel, $type, $layout, $types),
                $fused !== null => $this->generator->mapReduce($kernel, $fused, $type, $layout, $types),
                default => $this->generator->generate($kernel, $type, $layout, $types),
            };
        };
        $identify = fn (?string $source = null): KernelKey => new KernelKey($kernel, $target, $this->nvrtcVersion(), $this->type, $layout, $filter, $fused, $types, $variant, $source);
        $request = $identify()->hash;
        $source = null;
        if (!isset($this->keys[$request])) {
            $this->timings?->begin();
            $source = $generate();
            $this->timings?->end('codegen');
            $this->keys[$request] = $identify($source);
        }
        $key = $this->keys[$request];
        return $this->cache->remember($key, function () use ($kernel, $key, $parts, $layout, $generate, $source): Program {
            // The cache may have been cleared since the key was made.
            $source ??= $generate();
            $this->timings?->begin();
            $ptx = $this->api->photon_compile_target($source, (int) $parts[1], (int) $parts[2]);
            $this->timings?->end('nvrtc');
            if ($ptx === null) {
                if (!$kernel instanceof KernelFunction) {
                    $name = ($kernel instanceof Reduction ? 'reduction:' : '') . strtolower($kernel->name);
                    throw new CompilationException('PHT4003', "<$name>", 0, $this->api->photon_last_error());
                }
                $at = $kernel->position;
                throw new CompilationException('PHT4003', $at->file, $at->line, $this->api->photon_last_error());
            }
            if ($kernel instanceof KernelFunction && $kernel->public !== null) {
                // A table takes two slots; its length is public.
                $secret = [];
                foreach ($kernel->parameters as $parameter) {
                    $secret[] = !in_array($parameter->name, $kernel->public, true);
                    if ($parameter->table !== null) {
                        $secret[] = false;
                    }
                }
                $violations = ConstantTimePtx::violations($ptx, $secret, $layout === '' ? Generator::layout($kernel) : $layout);
                if ($violations !== []) {
                    $at = $kernel->position;
                    throw new CompilationException('PHT4004', $at->file, $at->line, 'Constant-time PTX check failed: ' . implode('; ', $violations));
                }
            }
            return new Program($key, $source, $ptx);
        });
    }

    /**
     * Load the fused filter variant of a bool kernel for one argument layout.
     *
     * @param list<FloatType|IntegerType|null> $types
     */
    public function loadFilter(KernelDefinition $kernel, string $layout = '', array $types = []): int
    {
        $types = $types === [] ? Resources::defaults($kernel->ir, $this->type) : $types;
        $values = $types[0] ?? $this->type;
        return $this->module(
            $this->compile($kernel->ir, layout: $layout, filter: true, types: $types),
            ReductionGenerator::entry('photon_filter', $values, $layout),
            $layout,
            2,
            $values->width(),
        );
    }

    /**
     * Load a compiled program once per context. Kinds follow
     * photon_module_kind: 0 map, 1 reduction, 2 compaction, 3 map-reduction.
     */
    private function module(Program $program, string $entry, string $layout, int $kind, int $width): int
    {
        $key = $program->key->hash;
        if (!isset($this->modules[$key])) {
            $module = $this->api->new('photon_id[1]');
            $this->timings?->begin();
            $this->check($this->api->photon_module_load_entry($this->context, $program->ptx, $entry, $layout, $kind, $width, $module));
            $this->timings?->end('module');
            $this->modules[$key] = $this->id($module);
        }
        return $this->modules[$key];
    }

    /**
     * @param list<int|float|IntegerArgument> $handles
     * @return array{int, int} Output handle and its length.
     */
    public function filter(int $module, array $handles): array
    {
        $arity = count($handles);
        $out = $this->api->new('photon_id[1]');
        $count = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_filter($this->context, $module, $this->slots($handles), $arity, $out, $count));
        return [$this->id($out), $this->id($count)];
    }

    /**
     * Load the fused map-reduce variant of a kernel for one argument layout.
     *
     * @param list<FloatType|IntegerType|null> $types
     */
    public function loadMapReduce(KernelDefinition $kernel, Reduction $operation, string $layout = '', array $types = []): int
    {
        $output = Resources::reduced(Resources::mapOutput($kernel->ir, $this->type));
        return $this->module(
            $this->compile($kernel->ir, layout: $layout, fused: $operation, types: $types),
            ReductionGenerator::entry('photon_map_reduce', Resources::mapOutput($kernel->ir, $this->type), $layout),
            $layout,
            3,
            $output->width(),
        );
    }

    /** @param list<int|float|IntegerArgument> $handles */
    public function mapReduce(int $module, array $handles): int
    {
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_map_reduce($this->context, $module, $this->slots($handles), count($handles), $out));
        return $this->id($out);
    }

    /**
     * Load a map whose output has the preferred type for the kernel's result.
     *
     * @param list<FloatType|IntegerType|null> $types
     */
    public function load(KernelDefinition $kernel, string $layout = '', array $types = []): int
    {
        $program = $this->compile($kernel->ir, layout: $layout, types: $types);
        $key = $program->key->hash;
        if (!isset($this->modules[$key])) {
            $module = $this->api->new('photon_id[1]');
            $this->timings?->begin();
            $width = Resources::mapOutput($kernel->ir, $this->type)->width();
            $this->check($this->api->photon_map_load($this->context, $program->ptx, $layout, $width, $module));
            $this->timings?->end('module');
            $this->modules[$key] = $this->id($module);
        }
        return $this->modules[$key];
    }

    /** Reduce a nonempty buffer of this type into a new one-element buffer. */
    public function reduce(Reduction $operation, int $input, FloatType|IntegerType|null $type = null): int
    {
        $type ??= Resources::precision($this->type);
        $program = $this->compile($operation, types: [$type]);
        $out = $this->api->new('photon_id[1]');
        if ($type instanceof IntegerType) {
            // Integer reductions run as map-reductions of the input elements.
            $module = $this->module($program, ReductionGenerator::entry('photon_reduce', $type), '', 3, 8);
            $ids = $this->slots([$input]);
            $this->check($this->api->photon_map_reduce($this->context, $module, $ids, 1, $out));
            return $this->id($out);
        }
        $module = $this->module($program, ReductionGenerator::entry('photon_reduce', $type), '', 1, $type->width());
        $this->check($this->api->photon_reduce($this->context, $module, $input, $out));
        return $this->id($out);
    }

    /**
     * Run a multiword operation on UInt64 limb buffers.
     *
     * @param list<int|IntegerArgument> $slots Buffer handles, and lengths after table slots.
     */
    public function multiword(string $operation, int $limbs, string $layout, array $slots): int
    {
        $program = $this->compile(Builtin::Multiword, layout: $layout, variant: "$operation:$limbs");
        $key = $program->key->hash;
        if (!isset($this->modules[$key])) {
            $module = $this->api->new('photon_id[1]');
            $this->check($this->api->photon_map_load($this->context, $program->ptx, $layout, 8, $module));
            $this->modules[$key] = $this->id($module);
        }
        return $this->launch($this->modules[$key], $slots);
    }

    /** Inclusive scan of a buffer of this type, which reduce() accepts, into a buffer of the reduced type. */
    public function scan(Reduction $operation, int $input, FloatType|IntegerType $type): int
    {
        $program = $this->compile(Builtin::Scan, fused: $operation, types: [$type]);
        $module = $this->module($program, ReductionGenerator::entry('photon_scan', $type), '', 4, Resources::reduced($type)->width());
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_scan($this->context, $module, $input, $out));
        return $this->id($out);
    }

    /** Count integer values in [0, bins) into a new buffer of bins 64-bit counters. */
    public function histogram(int $input, IntegerType $type, int $bins): int
    {
        $program = $this->compile(Builtin::Histogram, types: [$type]);
        $module = $this->module($program, ReductionGenerator::entry('photon_histogram', $type), '', 5, 8);
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_histogram($this->context, $module, $input, $bins, $out));
        return $this->id($out);
    }

    /** C = A B of row-major float matrices of one type. */
    public function matmul(int $a, int $b, int $m, int $n, int $k, FloatType $type): int
    {
        $program = $this->compile(Builtin::Matmul, types: [$type]);
        $module = $this->module($program, 'photon_matmul', '', 7, $type->width());
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_matmul($this->context, $module, $a, $b, $m, $n, $k, $out));
        return $this->id($out);
    }

    /** The transpose of a row-major rows x columns matrix. */
    public function transpose(int $input, int $rows, int $columns, FloatType|IntegerType $type): int
    {
        $program = $this->compile(Builtin::Transpose, types: [$type]);
        $module = $this->module($program, 'photon_transpose', '', 8, $type->width());
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_transpose($this->context, $module, $input, $rows, $columns, $out));
        return $this->id($out);
    }

    /** Sort a buffer of this type into a new buffer in ascending key order. */
    public function sort(int $input, FloatType|IntegerType $type): int
    {
        $program = $this->compile(Builtin::Sort, types: [$type]);
        $module = $this->module($program, ReductionGenerator::entry('photon_sort', $type), '', 6, $type->width());
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_sort($this->context, $module, $input, $out));
        return $this->id($out);
    }

    /** The UInt32 input positions of the elements in sorted order. */
    public function argsort(int $input, FloatType|IntegerType $type): int
    {
        $program = $this->compile(Builtin::ArgSort, types: [$type]);
        $module = $this->module($program, ReductionGenerator::entry('photon_argsort', $type), '', 9, IntegerType::UInt32->width());
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_argsort($this->context, $module, $input, $out));
        return $this->id($out);
    }

    /** Read the values at nonempty integer indexes, as a map over the indexes. */
    public function gather(int $values, int $length, int $indexes, FloatType|IntegerType $type, IntegerType $index): int
    {
        $program = $this->compile(Builtin::Gather, layout: 'bts', types: [$type, $index]);
        $key = $program->key->hash;
        if (!isset($this->modules[$key])) {
            $module = $this->api->new('photon_id[1]');
            $this->check($this->api->photon_map_load($this->context, $program->ptx, 'bts', $type->width(), $module));
            $this->modules[$key] = $this->id($module);
        }
        return $this->launch($this->modules[$key], [$indexes, $values, new IntegerArgument($length)]);
    }

    /**
     * Keep the values whose mask element is nonzero, of any element types.
     *
     * @return array{int, int} Output handle and its length.
     */
    public function compact(
        int $values,
        int $mask,
        FloatType|IntegerType|null $type = null,
        FloatType|IntegerType|null $flags = null,
    ): array {
        $type ??= $this->type;
        $program = $this->compile(Builtin::Compaction, types: [$type, $flags ?? $type]);
        $module = $this->module($program, ReductionGenerator::entry('photon_compact', $type), '', 2, $type->width());
        $out = $this->api->new('photon_id[1]');
        $count = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_compact($this->context, $module, $values, $mask, $out, $count));
        return [$this->id($out), $this->id($count)];
    }

    /** @param list<int|float|IntegerArgument> $handles */
    public function launch(int $module, array $handles, ?float &$milliseconds = null): int
    {
        $arity = count($handles);
        $ids = $this->slots($handles);
        $out = $this->api->new('photon_id[1]');
        if ($milliseconds === null) {
            $this->check($this->api->photon_kernel_launch($this->context, $module, $ids, $arity, $out));
        } else {
            $time = $this->api->new('float[1]');
            $this->check($this->api->photon_kernel_profile($this->context, $module, $ids, $arity, $out, $time));
            /** @var float $elapsed */
            $elapsed = $time[0];
            $milliseconds = $elapsed;
        }
        return $this->id($out);
    }

    /**
     * Buffer handles and scalar bits, one eight-byte slot each.
     *
     * @param list<int|float|IntegerArgument> $handles
     */
    private function slots(array $handles): CData
    {
        $arity = count($handles);
        $ids = $this->api->new("photon_id[$arity]");
        $bytes = '';
        foreach ($handles as $handle) {
            $bytes .= match (true) {
                is_int($handle) => pack('Q', $handle),
                $handle instanceof IntegerArgument => pack('q', $handle->value),
                default => pack($this->type === FloatType::Float32 ? 'gxxxx' : 'e', $handle),
            };
        }
        FFI::memcpy($ids, $bytes, FFI::sizeof($ids));
        return $ids;
    }

    public function allocate(int $length, FloatType|IntegerType|null $type = null): int
    {
        $type ??= $this->type;
        $type->bytes($length);
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_buffer_zeros_typed($this->context, $length, $type->width(), $out));
        return $this->id($out);
    }

    public function upload(string $bytes, FloatType|IntegerType|null $type = null): int
    {
        $type ??= $this->type;
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_upload_typed($this->context, $bytes, $type->length($bytes), $type->width(), $out));
        return $this->id($out);
    }

    public function download(int $id, int $length, FloatType|IntegerType|null $type = null): string
    {
        $type ??= $this->type;
        if ($length === 0) {
            return '';
        }
        // FFI passes a PHP string argument to a char* parameter as a pointer
        // to the string's own bytes. The driver writes straight into a fresh,
        // unshared local string, which avoids a staging buffer and a copy.
        // Never pass a string that another variable may share.
        $bytes = str_repeat("\0", $type->bytes($length));
        $this->check($this->api->photon_buffer_download($this->context, $id, $bytes, $length));
        return $bytes;
    }

    public function free(int $id): void
    {
        if (!$this->closed) {
            $this->check($this->api->photon_buffer_free($this->context, $id));
        }
    }

    public function synchronize(): void
    {
        $this->check($this->api->photon_synchronize($this->context));
    }

    /** Start or end deferred mode and return whether it was on. */
    public function defer(bool $enabled): bool
    {
        $previous = $this->deferred;
        // The mode changes even when ending it reports a failure.
        $this->deferred = $enabled;
        $this->check($this->api->photon_defer($this->context, $enabled ? 1 : 0));
        return $previous;
    }

    private function id(CData $out): int
    {
        /** @var int $id */
        $id = $out[0];
        return $id;
    }

    private function check(int $status): void
    {
        if ($status === 0) {
            return;
        }
        $message = $this->api->photon_last_error();
        throw match ($status) {
            $this->api->PHOTON_INVALID_ARGUMENT, $this->api->PHOTON_INVALID_HANDLE => new BufferException($message),
            $this->api->PHOTON_OUT_OF_MEMORY => new MemoryException($message),
            $this->api->PHOTON_EXECUTION_ERROR => new KernelExecutionException($message),
            $this->api->PHOTON_DRIVER_ERROR => new DeviceException($message),
            $this->api->PHOTON_DRIVER_UNAVAILABLE => new BackendUnavailableException($message),
            default => new PhotonException($message, $status),
        };
    }
}
