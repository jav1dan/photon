<?php

declare(strict_types=1);

use Photon\Cache\KernelCache;
use Photon\Cache\KernelKey;
use Photon\Cache\Program;
use Photon\Codegen\Cuda\Builtin;
use Photon\Codegen\Cuda\CompactionGenerator;
use Photon\Codegen\Cuda\ReductionGenerator;
use Photon\Runtime\Reduction;
use Photon\Compiler\Lowering\Compiler;
use Photon\Memory\IntegerType;
use Photon\Exception\CacheException;
use PHPUnit\Framework\TestCase;

final class KernelCacheTest extends TestCase
{
    private string $dir;
    private KernelKey $key;

    protected function setUp(): void
    {
        $this->dir = sys_get_temp_dir() . '/photon-' . bin2hex(random_bytes(10));
        mkdir($this->dir, 0700);
        $this->key = $this->key();
    }

    protected function tearDown(): void
    {
        foreach (new DirectoryIterator($this->dir) as $entry) {
            if (!$entry->isDot()) {
                unlink($entry->getPathname());
            }
        }
        rmdir($this->dir);
    }

    private function key(string $body = '1.5', string $target = 'compute_86', string $version = '13.5'): KernelKey
    {
        $file = "$this->dir/kernel.php";
        file_put_contents($file, "<?php #[\\Photon\\Attributes\\Kernel] function example(float \$x): float { return \$x + $body; }");
        return new KernelKey((new Compiler())->compileFile($file, 'example'), $target, $version);
    }

    public function testReductionKeysTrackTheirOwnGeneratorVersion(): void
    {
        self::assertSame('2', $this->key->metadata['generator']);
        $sum = new KernelKey(Reduction::Sum, 'compute_86', '13.5');
        self::assertSame('reduction-' . ReductionGenerator::VERSION, $sum->metadata['generator']);
        self::assertNotSame($sum->hash, (new KernelKey(Reduction::Max, 'compute_86', '13.5'))->hash);
        $compaction = new KernelKey(Builtin::Compaction, 'compute_86', '13.5');
        self::assertSame('compaction-' . CompactionGenerator::VERSION, $compaction->metadata['generator']);
        self::assertNotSame($sum->hash, $compaction->hash);
    }

    public function testFusedMapReduceKeysTrackTheOperation(): void
    {
        $ir = $this->key()->metadata['function'];
        $file = "$this->dir/kernel.php";
        $function = (new Compiler())->compileFile($file, 'example');
        $sum = new KernelKey($function, 'compute_86', '13.5', fused: Reduction::Sum);
        $max = new KernelKey($function, 'compute_86', '13.5', fused: Reduction::Max);
        self::assertSame('map-reduce-sum-2-' . ReductionGenerator::VERSION, $sum->metadata['generator']);
        self::assertSame($ir, $sum->metadata['function']);
        self::assertNotSame($sum->hash, $max->hash);
        self::assertNotSame($sum->hash, $this->key()->hash);
        self::assertNotSame($sum->hash, (new KernelKey($function, 'compute_86', '13.5', filter: true))->hash);
    }

    public function testMinMaxKeysTrackThePairSemantics(): void
    {
        $larger = static fn (float $a, float $b): float => max($a, $b);
        self::assertArrayNotHasKey('minmax', $this->key('pi()')->metadata);
        self::assertSame(is_nan($larger(-2.5, NAN)) ? 'frameless' : 'variadic', $this->key('min($x, 1.0)')->metadata['minmax']);
        self::assertNotSame($this->key('min($x, 1.0)')->hash, $this->key('max($x, 1.0)')->hash);
    }

    public function testIntegerTypesHaveTheirOwnKeys(): void
    {
        $file = "$this->dir/integer.php";
        file_put_contents($file, "<?php #[\\Photon\\Attributes\\Kernel] function bits(int \$x): int { return \$x & 3; }");
        $kernel = (new Compiler())->compileFile($file, 'bits');
        $keys = array_map(
            static fn (IntegerType $type): string => (new KernelKey($kernel, 'compute_86', '13.5', $type))->hash,
            IntegerType::cases(),
        );
        self::assertCount(5, array_unique($keys));
        self::assertSame('UInt8', (new KernelKey($kernel, 'compute_86', '13.5', IntegerType::UInt8))->metadata['precision']);
    }

    public function testKeysTrackTheGeneratedCode(): void
    {
        $file = "$this->dir/kernel.php";
        $kernel = (new Compiler())->compileFile($file, 'example');
        $key = static fn (string $source): KernelKey => new KernelKey($kernel, 'compute_86', '13.5', source: $source);
        self::assertArrayNotHasKey('source', $this->key->metadata);
        self::assertSame($key('a')->hash, $key('a')->hash);
        self::assertNotSame($key('a')->hash, $key('b')->hash);
    }

    public function testCacheFlagsFollowNvrtcSupport(): void
    {
        $base = '--gpu-architecture=compute_86 --fmad=false';
        self::assertSame($base, $this->key(version: '12.8')->metadata['flags']);
        self::assertSame("$base --no-cache", $this->key(version: '12.9')->metadata['flags']);
        self::assertSame("$base --no-cache", $this->key(version: '13.0')->metadata['flags']);
    }

    public function testKeyTracksCodeAndToolchainButIgnoresLocations(): void
    {
        self::assertSame($this->key->hash, $this->key("\n1.50")->hash);
        self::assertNotSame($this->key->hash, $this->key('2.5')->hash);
        self::assertNotSame($this->key->hash, $this->key(target: 'compute_89')->hash);
        self::assertNotSame($this->key->hash, $this->key(version: '13.4')->hash);
    }

    public function testMemoryDiskRecoveryAndClear(): void
    {
        $cache = new KernelCache($this->dir);
        $calls = 0;
        $compile = function () use (&$calls): Program {
            ++$calls;
            return new Program($this->key, 'source', 'payload');
        };
        $program = $cache->remember($this->key, $compile);
        self::assertSame($program, $cache->remember($this->key, $compile));
        self::assertEquals($program, (new KernelCache($this->dir))->remember($this->key, $compile));
        self::assertSame(1, $calls);
        $file = "$this->dir/photon-{$this->key->hash}.json";
        foreach (['{', 'payload', 'compute_86'] as $index => $bad) {
            file_put_contents($file, str_replace($bad, 'broken', $program->encode()));
            self::assertEquals($program, (new KernelCache($this->dir))->remember($this->key, $compile));
            self::assertSame($index + 2, $calls);
        }
        self::assertSame(1, $cache->clear());
        self::assertFileExists("$this->dir/kernel.php");
        self::assertNotSame($program, $cache->remember($this->key, $compile));
    }

    public function testRejectsSharedWritableDirectory(): void
    {
        chmod($this->dir, 0777);
        $this->expectException(CacheException::class);
        (new KernelCache($this->dir))->clear();
    }

    public function testRejectsLinkBeforeCreatingChildren(): void
    {
        symlink($this->dir, "$this->dir/link");
        $this->expectException(CacheException::class);
        (new KernelCache("$this->dir/link/sub"))->clear();
    }

    public function testRejectsLinkedEntry(): void
    {
        symlink("$this->dir/kernel.php", "$this->dir/photon-{$this->key->hash}.json");
        $this->expectException(CacheException::class);
        (new KernelCache($this->dir))->remember($this->key, static fn () => throw new LogicException());
    }
}
