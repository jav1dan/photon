<?php

declare(strict_types=1);

use Photon\Backend\Cuda\NativeBridge;
use Photon\Cache\KernelCache;
use Photon\CLI\Application;
use Photon\Compiler\Lowering\Compiler;
use Photon\Compiler\Timings;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Exception\BufferException;
use Photon\Exception\CompilationException;
use Photon\Codegen\Cuda\Builtin;
use Photon\Codegen\Cuda\Generator;
use Photon\Runtime\Reduction;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';

final class CompileTest extends TestCase
{
    public function testReductionKernelsCompileToDistinctPtxEntries(): void
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(10));
        $cache = new KernelCache($dir);
        $keys = [];
        try {
            foreach (FloatType::cases() as $type) {
                $bridge = new NativeBridge(cache: $cache, type: $type);
                $entry = $type === FloatType::Float32 ? 'photon_reduce_f32' : 'photon_reduce';
                foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
                    $program = $bridge->compile($operation, 'compute_86');
                    self::assertStringContainsString(".entry {$entry}(", $program->ptx);
                    self::assertStringContainsString('bar.sync', $program->ptx);
                    self::assertSame($program, $bridge->compile($operation, 'compute_86'));
                    $keys[] = $program->key->hash;
                }
            }
            self::assertCount(6, array_unique($keys));
        } finally {
            $cache->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
    }

    public function testChangedGeneratorsDoNotShareCachedPrograms(): void
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(10));
        $kernel = (new Compiler())->compile('Second\largest');
        try {
            // The generators emit different code for one kernel and version.
            foreach ([[true, 'a >= b ? a : b'], [false, 'b > a ? b : a']] as [$frameless, $expected]) {
                $bridge = new NativeBridge(generator: new Generator($frameless), cache: new KernelCache($dir));
                $program = $bridge->compile($kernel, 'compute_86');
                self::assertStringContainsString($expected, $program->cuda);
                self::assertSame($program, $bridge->compile($kernel, 'compute_86'));
            }
            // After a clear the bridge still knows the key and compiles again.
            $cache = new KernelCache($dir);
            $bridge = new NativeBridge(cache: $cache);
            $program = $bridge->compile($kernel, 'compute_86');
            $cache->clear();
            $again = $bridge->compile($kernel, 'compute_86');
            self::assertNotSame($program, $again);
            self::assertEquals($program, $again);
        } finally {
            (new KernelCache($dir))->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
    }

    public function testCompactionCompilesThreeEntriesPerPrecision(): void
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(10));
        $cache = new KernelCache($dir);
        try {
            foreach (FloatType::cases() as $type) {
                $program = (new NativeBridge(cache: $cache, type: $type))->compile(Builtin::Compaction, 'compute_86');
                $entry = $type === FloatType::Float32 ? 'photon_compact_f32' : 'photon_compact';
                foreach (['', '_scan', '_scatter'] as $suffix) {
                    self::assertStringContainsString(".entry {$entry}{$suffix}(", $program->ptx);
                }
                self::assertStringContainsString('vote.sync.ballot', $program->ptx);
            }
        } finally {
            $cache->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
    }

    public function testFusedFilterHasItsOwnCacheEntry(): void
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(10));
        $cache = new KernelCache($dir);
        try {
            $bridge = new NativeBridge(cache: $cache);
            $kernel = (new Compiler())->compile('Predicate\\above');
            $map = $bridge->compile($kernel, 'compute_86', 'bs');
            $filter = $bridge->compile($kernel, 'compute_86', 'bs', filter: true);
            self::assertNotSame($map->key->hash, $filter->key->hash);
            self::assertStringStartsWith('filter-', $filter->key->metadata['generator']);
            foreach (['', '_scan', '_scatter'] as $suffix) {
                self::assertStringContainsString(".entry photon_filter_bs{$suffix}(", $filter->ptx);
            }
            self::assertStringContainsString('.entry photon_map_bs(', $map->ptx);
        } finally {
            $cache->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
    }

    public function testElementTypesSelectTheProgram(): void
    {
        $bridge = new NativeBridge(type: IntegerType::Int64);
        $ir = (new Compiler())->compileFile(__DIR__ . '/../Fixtures/functions.php', 'Second\norm');
        // Float parameters default to Float64 buffers on integer backends.
        $default = $bridge->compile($ir, 'compute_86');
        self::assertStringContainsString('const double* input0', $default->cuda);
        $narrow = $bridge->compile($ir, 'compute_86', types: [FloatType::Float32, FloatType::Float64]);
        self::assertStringContainsString('const float* input0', $narrow->cuda);
        self::assertNotSame($default->key->hash, $narrow->key->hash);
        $this->expectException(CompilationException::class);
        $bridge->compile($ir, 'compute_86', types: [IntegerType::UInt8, FloatType::Float64]);
    }

    public function testBroadcastPtxAndCacheKeys(): void
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(10));
        $cache = new KernelCache($dir);
        $ir = (new Compiler())->compileFile(__DIR__ . '/../Fixtures/functions.php', 'First\subtract');
        try {
            foreach (FloatType::cases() as $type) {
                $bridge = new NativeBridge(cache: $cache, type: $type);
                $entry = $type === FloatType::Float32 ? 'photon_map_f32' : 'photon_map';
                $left = $bridge->compile($ir, 'compute_86', 'sb');
                $right = $bridge->compile($ir, 'compute_86', 'bs');
                self::assertStringContainsString(".entry {$entry}_sb(", $left->ptx);
                self::assertStringContainsString(".entry {$entry}_bs(", $right->ptx);
                self::assertStringNotContainsString('input0[i]', $left->cuda);
                self::assertStringContainsString('input1[i]', $left->cuda);
                self::assertNotSame($left->key->hash, $right->key->hash);
                self::assertSame($left, $bridge->compile($ir, 'compute_86', 'sb'));
            }
        } finally {
            $cache->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
    }

    public function testFloat32Specialization(): void
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(10));
        $cache = new KernelCache($dir);
        try {
            $single = new NativeBridge(cache: $cache, type: FloatType::Float32);
            $double = new NativeBridge(cache: $cache);
            $compiler = new Compiler();
            $file = __DIR__ . '/../Fixtures/functions.php';
            $norm = $compiler->compileFile($file, 'Second\norm');
            $program = $single->compile($norm, 'compute_86');
            self::assertStringContainsString('.entry photon_map_f32(', $program->ptx);
            self::assertStringContainsString('sqrt.rn.f32', $program->ptx);
            self::assertStringNotContainsString('.f64', $program->ptx);
            self::assertNotSame($double->compile($norm, 'compute_86')->key->hash, $program->key->hash);
            foreach (['Second\math', 'Second\iterate', 'Second\guarded'] as $name) {
                $ir = $compiler->compileFile($file, $name);
                $code = $single->compile($ir, 'compute_86')->cuda;
                self::assertStringNotContainsString('double', $code);
            }
        } finally {
            $cache->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
    }

    public function testBindingSurvivesBridgeDestruction(): void
    {
        $property = new ReflectionProperty(NativeBridge::class, 'api');
        $bridge = new NativeBridge();
        $api = $property->getValue($bridge);
        self::assertInstanceOf(FFI::class, $api);
        $binding = WeakReference::create($api);
        unset($bridge, $api);
        gc_collect_cycles();

        $next = new NativeBridge();
        self::assertSame($binding->get(), $property->getValue($next));
    }

    public function testAllBenchmarkKernelsProducePtx(): void
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(10));
        $cache = new KernelCache($dir);
        $timings = new Timings();
        $bridge = new NativeBridge(cache: $cache, timings: $timings);
        try {
            foreach (['add', 'multiply', 'norm', 'polynomial', 'trig', 'iterate'] as $case) {
                $ir = (new Compiler())->compileFile(
                    __DIR__ . '/../../benchmarks/kernels.php',
                    'Photon\\Benchmarks\\' . $case,
                );
                $program = $bridge->compile($ir, 'compute_86');
                self::assertStringContainsString('.entry photon_map(', $program->ptx);
                $phases = $timings->take();
                self::assertGreaterThan(0, $phases['codegen']);
                self::assertGreaterThan(0, $phases['nvrtc']);
                self::assertSame($program, $bridge->compile($ir, 'compute_86'));
                self::assertSame([], $timings->take());
            }
        } finally {
            $cache->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
    }

    public function testOfflineNvrtcAndPersistentCache(): void
    {
        $old = getenv('PHOTON_CACHE_DIR');
        $dir = sys_get_temp_dir() . '/photon-' . bin2hex(random_bytes(10));
        putenv("PHOTON_CACHE_DIR=$dir");
        $app = new Application();
        try {
            $file = __DIR__ . '/../Fixtures/control.php';
            $target = '--arch=compute_86';
            $summary = $app->run(['compile', $file, 'Analysis\series', $target]);
            self::assertStringContainsString('compute_86', $summary);
            $files = glob("$dir/*.json");
            self::assertIsArray($files);
            self::assertCount(1, $files);
            $inode = fileinode($files[0]);
            $ptx = $app->run(['inspect', $file, 'Analysis\series', '--ptx', $target]);
            self::assertStringContainsString('.target sm_86', $ptx);
            self::assertStringContainsString('.entry photon_map(', $ptx);
            clearstatcache();
            self::assertSame($inode, fileinode($files[0]));
            self::assertSame('Removed 1 cached programs', $app->run(['cache:clear']));
        } finally {
            putenv($old === false ? 'PHOTON_CACHE_DIR' : "PHOTON_CACHE_DIR=$old");
            if (is_dir($dir)) {
                foreach (new DirectoryIterator($dir) as $entry) {
                    if (!$entry->isDot()) {
                        unlink($entry->getPathname());
                    }
                }
                rmdir($dir);
            }
        }
    }
}
