<?php

declare(strict_types=1);

use Photon\Backend\Cpu\CpuBackend;
use Photon\Exception\BufferException;
use Photon\Exception\CompilationException;
use Photon\Exception\KernelExecutionException;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Runtime\Runtime;
use Photon\Runtime\Reduction;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';
require_once __DIR__ . '/../Fixtures/indexes.php';
require_once __DIR__ . '/../Fixtures/integers.php';
require_once __DIR__ . '/../Fixtures/mixed.php';
require_once __DIR__ . '/../Fixtures/tables.php';
require_once __DIR__ . '/../Fixtures/returns.php';
require_once __DIR__ . '/../Fixtures/geometry.php';
require_once __DIR__ . '/../Fixtures/calls.php';
require_once __DIR__ . '/../Fixtures/casts.php';

final class CpuRuntimeTest extends TestCase
{
    private Runtime $runtime;

    protected function setUp(): void
    {
        $this->runtime = new Runtime(new CpuBackend());
    }

    public function testReductions(): void
    {
        $values = $this->runtime->upload([3.0, -2.0, 7.0, 4.0]);
        self::assertSame([12.0], $this->runtime->reduce(Reduction::Sum, $values)->toArray());
        self::assertSame([-2.0], $this->runtime->reduce(Reduction::Min, $values)->toArray());
        self::assertSame([7.0], $this->runtime->reduce(Reduction::Max, $values)->toArray());
        self::assertSame([3.0, -2.0, 7.0, 4.0], $values->toArray());
        $nan = $this->runtime->upload([1.0, NAN, 2.0]);
        foreach ([Reduction::Sum, Reduction::Min, Reduction::Max] as $operation) {
            self::assertNan($this->runtime->reduce($operation, $nan)->toArray()[0]);
        }
        // -0.0 orders below +0.0 in either order, as CUDA fmin and fmax do.
        foreach ([[0.0, -0.0], [-0.0, 0.0]] as $zeros) {
            $input = $this->runtime->upload($zeros);
            self::assertSame('8000000000000000', bin2hex(strrev($this->runtime->reduce(Reduction::Min, $input)->toBinary())));
            self::assertSame('0000000000000000', bin2hex($this->runtime->reduce(Reduction::Max, $input)->toBinary()));
        }
        $negative = $this->runtime->upload([-0.0, -0.0]);
        self::assertSame('8000000000000000', bin2hex(strrev($this->runtime->reduce(Reduction::Sum, $negative)->toBinary())));
        // A sequential loop rounds every small term away and returns 1.0.
        // The CUDA order sums most small terms in other lanes first.
        $small = array_fill(0, 256, 2.0 ** -53);
        self::assertSame(1.0, array_sum([1.0, ...$small]));
        $order = $this->runtime->upload([1.0, ...$small]);
        self::assertGreaterThan(1.0, $this->runtime->reduce(Reduction::Sum, $order)->toArray()[0]);
    }

    public function testEmptyReductionsAndMapReduce(): void
    {
        $empty = $this->runtime->allocate(0);
        self::assertSame([0.0], $this->runtime->reduce(Reduction::Sum, $empty)->toArray());
        self::assertSame([0.0], $this->runtime->mapReduce(Reduction::Sum, 'Second\norm', $empty, $empty)->toArray());
        foreach ([Reduction::Min, Reduction::Max] as $operation) {
            try {
                $this->runtime->reduce($operation, $empty);
                self::fail('Empty extrema must fail');
            } catch (BufferException $error) {
                self::assertStringContainsString('nonempty', $error->getMessage());
            }
        }
        $x = $this->runtime->upload([3.0, -1.0, 7.5, 0.0, 2.0, 9.0]);
        self::assertSame([3.0], $this->runtime->mapReduce(Reduction::Sum, 'Predicate\above', $x, 2.0)->toArray());
        self::assertSame([18.0], $this->runtime->mapReduce(Reduction::Max, 'First\single', $x)->toArray());
        $this->expectException(KernelExecutionException::class);
        $this->runtime->mapReduce(Reduction::Sum, 'Second\divide', $x, 0.0);
    }

    public function testIntegerKernelsRunAsPhp(): void
    {
        $runtime = new Runtime(new CpuBackend(IntegerType::UInt64));
        $a = $runtime->upload([-1, 5, PHP_INT_MIN]);
        $b = $runtime->upload([1, 2, 3]);
        self::assertSame(IntegerType::UInt64, $runtime->map('Bits\identity', $a)->type);
        self::assertSame([15, 0, 8, -1152921504606846976], $runtime->map('Bits\shift', $runtime->upload([-2, 0, 1, PHP_INT_MIN]), 3)->toArray());
        self::assertSame([-7, -48, 675341], $runtime->map('Bits\mix', $a, $b)->toArray());
        self::assertSame([-8635073741451990060, 4795061924546424898], $runtime->map('Bits\counter', $runtime->upload([0, 1]))->toArray());
        self::assertSame([243], $runtime->map('Bits\power', $runtime->upload([3]), 5, 1000)->toArray());
        // Unsigned comparison and bool results stored as 1 and 0.
        self::assertSame([1, 1, 1], $runtime->map('Bits\unsigned', $b, $a)->toArray());
        self::assertSame([0, 0, 0], $runtime->map('Bits\unsigned', $a, $b)->toArray());
        self::assertSame([1, 5, 3], $runtime->map('Bits\pick', $a, $b)->toArray());
    }

    public function testMixedElementTypes(): void
    {
        $runtime = $this->runtime;
        $samples = $runtime->upload([0, 7, 255], IntegerType::UInt8);
        $gains = $runtime->upload([1.5, -0.25, 2.0], FloatType::Float32);
        self::assertSame(IntegerType::UInt8, $samples->type);
        self::assertSame(3, $samples->sizeInBytes());
        $scaled = $runtime->map('Mixed\\scale', $samples, $gains);
        self::assertSame(FloatType::Float64, $scaled->type);
        self::assertSame([-0.5, -2.25, 509.5], $scaled->toArray());
        $x = $runtime->upload([0.25, 0.75, 0.9]);
        $levels = $runtime->upload([1, 2, 255], IntegerType::UInt8);
        $offsets = $runtime->upload([-5, 0x12345, -0x80000000], IntegerType::Int32);
        $buckets = $runtime->map('Mixed\\bucket', $x, $levels, $offsets);
        // Int results on a float backend are Int64.
        self::assertSame(IntegerType::Int64, $buckets->type);
        self::assertSame([-5, 32 + 0x2345, 4080], $buckets->toArray());
        self::assertSame([0.0, 1.0, 1.0], $runtime->map('Mixed\\above', $x, 50)->toArray());
        self::assertSame([0.75, 0.9], $runtime->filter('Mixed\\above', $x, $runtime->upload([60, 60, 89], IntegerType::UInt8))->toArray());
        self::assertSame([506.75], $runtime->mapReduce(Reduction::Sum, 'Mixed\\scale', $samples, $gains)->toArray());
        // #[Output] chooses the result type on any backend.
        $rgb = array_map(static fn (array $v) => $runtime->upload($v), [[1.0, 0.0, 0.5], [1.0, 0.0, 0.5], [1.0, 0.0, 0.5]]);
        $grey = $runtime->map('Mixed\\brightness', ...$rgb);
        // 0.299 + 0.587 + 0.114 rounds below 1.0, so white maps to 254, as in PHP.
        self::assertSame([[\Mixed\brightness(1.0, 1.0, 1.0), 0, 127], IntegerType::UInt8], [$grey->toArray(), $grey->type]);
        $halves = $runtime->map('Mixed\\half', $runtime->upload([0.2]));
        self::assertSame([FloatType::Float32->decode(FloatType::Float32->encode([0.1])), FloatType::Float32], [$halves->toArray(), $halves->type]);
        // PHP compares an int with a float as two floats.
        $ints = [2 ** 53 + 1, PHP_INT_MAX, 0, 3, -1];
        $floats = [2.0 ** 53, 9.2233720368547758E18, NAN, INF, -INF];
        self::assertSame(
            array_map(\Mixed\compare(...), $ints, $floats),
            $runtime->map('Mixed\\compare', $runtime->upload($ints, IntegerType::Int64), $runtime->upload($floats))->toArray(),
        );
        $zeros = $runtime->allocate(2, IntegerType::UInt8);
        self::assertSame([[0, 0], IntegerType::UInt8], [$zeros->toArray(), $zeros->type]);

        // Integer backends store int results in their own type.
        $bytes = new Runtime(new CpuBackend(IntegerType::UInt8));
        $buckets = $bytes->map('Mixed\\bucket', $bytes->upload([0.75], FloatType::Float64), $bytes->upload([255]), 0);
        self::assertSame([[0xF0], IntegerType::UInt8], [$buckets->toArray(), $buckets->type]);
        self::assertSame(FloatType::Float64, $bytes->map('Mixed\\scale', $bytes->upload([2]), 0.5)->type);

        foreach ([
            [fn () => $runtime->map('Mixed\\scale', $gains, $gains), 'Argument 1 requires an int or an integer buffer'],
            [fn () => $runtime->map('Mixed\\scale', $samples, $samples), 'Argument 2 requires a float or a floating-point buffer'],
            [fn () => $runtime->map('Mixed\\bucket', $x, $levels, 1.0), 'Argument 3 requires an int or an integer buffer'],
            [fn () => $runtime->reduce(Reduction::Sum, $gains), 'Reduction requires Float64 or integer buffers'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Accepted: $message");
            } catch (BufferException $error) {
                self::assertSame($message, $error->getMessage());
            }
        }
        $this->expectExceptionMessage('Kernel argument outside its declared range');
        $runtime->map('Mixed\\bucket', $x, $runtime->upload([0, 0, 256], IntegerType::Int32), 0);
    }

    public function testDeclaredRanges(): void
    {
        $runtime = new Runtime(new CpuBackend(IntegerType::Int64));
        self::assertSame([8000, -65017000, -281000], $runtime->map('Bits\\affine', $runtime->upload([0, 255, 17]), -1000)->toArray());
        foreach ([[[256], 5], [[3], 1001], [[-1], 0]] as [$values, $k]) {
            try {
                $runtime->map('Bits\\affine', $runtime->upload($values), $k);
                self::fail('Out-of-range argument accepted');
            } catch (KernelExecutionException $error) {
                self::assertSame('Kernel argument outside its declared range', $error->getMessage());
            }
        }
    }

    public function testIntegerStoresKeepTheLowBits(): void
    {
        $runtime = new Runtime(new CpuBackend(IntegerType::UInt8));
        // shift(255, 3) is 2023, stored as 231.
        self::assertSame([231, 8], $runtime->map('Bits\shift', $runtime->upload([255, 1]), 3)->toArray());
        $signed = new Runtime(new CpuBackend(IntegerType::Int32));
        self::assertSame([-1, 0], $signed->map('Bits\shift', $signed->upload([-1, 0]), 40)->toArray());
    }

    public function testIntegerErrors(): void
    {
        $runtime = new Runtime(new CpuBackend(IntegerType::Int64));
        $one = $runtime->upload([1]);
        foreach ([
            ['Bits\remainder', [$one, 0], 'Modulo by zero'],
            ['Bits\quotient', [$one, 0], 'Division by zero'],
            ['Bits\quotient', [$runtime->upload([PHP_INT_MIN]), -1], 'Division of PHP_INT_MIN by -1 is not an integer'],
            ['Bits\shift', [$one, -1], 'Bit shift by negative number'],
            ['Bits\power', [$one, 1, 0], 'Modulo by zero'],
        ] as [$kernel, $arguments, $message]) {
            try {
                $runtime->map($kernel, ...$arguments);
                self::fail("$kernel succeeded");
            } catch (KernelExecutionException $error) {
                self::assertSame($message, $error->getMessage());
            }
        }
        self::assertSame([0], $runtime->map('Bits\remainder', $runtime->upload([PHP_INT_MIN]), -1)->toArray());
        foreach ([
            fn () => $runtime->map('Bits\float', $one),
            fn () => $runtime->map('Bits\shift', $one, 1.0),
            fn () => $this->runtime->map('Bits\identity', $this->runtime->upload([1.0])),
        ] as $call) {
            try {
                $call();
                self::fail('Type mismatch accepted');
            } catch (BufferException) {
                self::addToAssertionCount(1);
            }
        }
    }

    public function testPredicateMapsProduceOnesAndZeros(): void
    {
        $x = $this->runtime->upload([1.0, 3.0, 2.0]);
        self::assertSame([0.0, 1.0, 0.0], $this->runtime->map('Predicate\above', $x, 2.0)->toArray());
    }

    public function testMathFunctionsRunAsPhp(): void
    {
        $x = $this->runtime->upload([-2.5, -0.0, 1.0, NAN]);
        self::assertSame([-3.0, -0.0, 1.0], array_slice($this->runtime->map('Second\nearest', $x)->toArray(), 0, 3));
        self::assertSame([-2.5, -0.0, 1.0], array_slice($this->runtime->map('Second\largest', $x, -INF)->toArray(), 0, 3));
        $sevens = $this->runtime->upload([7.0, 7.0]);
        self::assertSame([3.0, 7.0], $this->runtime->map('Second\remainder', $sevens, $this->runtime->upload([4.0, 8.0]))->toArray());
        self::assertSame([0.0, 0.0, 0.0, 1.0], $this->runtime->map('Predicate\special', $x)->toArray());
        $values = $this->runtime->upload([-2.5, INF, NAN]);
        self::assertSame([-2.5], $this->runtime->filter('Predicate\finite', $values)->toArray());
    }

    public function testFilterKeepsMatchingValuesInOrder(): void
    {
        $x = $this->runtime->upload([3.0, -1.0, 7.5, 0.0, 2.0, 9.0]);
        self::assertSame([3.0, 7.5, 9.0], $this->runtime->filter('Predicate\above', $x, 2.0)->toArray());
        $kernel = $this->runtime->compile('Predicate\inside');
        self::assertTrue($kernel->predicate);
        self::assertSame([3.0, 0.0, 2.0], $this->runtime->filter($kernel, $x, 0.0, 3.0)->toArray());
        $high = $this->runtime->upload([3.0, 3.0, 3.0, 3.0, 3.0, 10.0]);
        self::assertSame([3.0, 0.0, 2.0, 9.0], $this->runtime->filter($kernel, $x, 0.0, $high)->toArray());
        self::assertSame([], $this->runtime->filter('Predicate\above', $x, 100.0)->toArray());
        self::assertSame([], $this->runtime->filter('Predicate\always', $this->runtime->allocate(0))->toArray());
        self::assertSame([3.0, -1.0, 7.5, 0.0, 2.0, 9.0], $x->toArray());
    }

    public function testFilterRejectsFloatKernels(): void
    {
        $x = $this->runtime->upload([1.0]);
        self::assertFalse($this->runtime->compile('First\add')->predicate);
        $this->expectException(KernelExecutionException::class);
        $this->expectExceptionMessage('returns bool');
        $this->runtime->filter('First\add', $x, 1.0);
    }

    public function testCompactTreatsNonzeroAndNanAsKept(): void
    {
        $x = $this->runtime->upload([1.0, 2.0, 3.0, 4.0, 5.0]);
        $mask = $this->runtime->upload([1.0, 0.0, -0.0, NAN, -2.5]);
        self::assertSame([1.0, 4.0, 5.0], $this->runtime->compact($x, $mask)->toArray());
        $this->expectException(BufferException::class);
        $this->runtime->compact($x, $this->runtime->upload([1.0]));
    }

    public function testBroadcastKeepsInputOrder(): void
    {
        $x = $this->runtime->upload([1.0, 4.0]);
        $kernel = $this->runtime->compile('First\subtract');
        self::assertSame([1.5, -1.5], $this->runtime->map($kernel, 2.5, $x)->toArray());
        self::assertSame([-1.5, 1.5], $this->runtime->map($kernel, $x, 2.5)->toArray());
        self::assertSame([], $this->runtime->map($kernel, 2.5, $this->runtime->allocate(0))->toArray());
        self::assertSame([3.0, 6.0], $this->runtime->map('Second\iterate', $x, 2.0, 1.0)->toArray());
    }

    public function testScalarOnlyMapHasNoLength(): void
    {
        $this->expectException(BufferException::class);
        $this->runtime->map('First\add', 1.0, 2.0);
    }

    public function testBroadcastStillChecksEveryBufferLength(): void
    {
        $this->expectException(BufferException::class);
        $this->runtime->map('Second\iterate', 1.0, $this->runtime->allocate(0), $this->runtime->allocate(1));
    }

    public function testExplicitDevice(): void
    {
        self::assertTrue(CpuBackend::isAvailable());
        self::assertFalse(CpuBackend::isAvailable(1));
        self::assertSame('cpu', $this->runtime->getDeviceInfo()->backend);
        self::assertNull($this->runtime->getDeviceInfo()->computeCapability);
        $this->runtime->synchronize();
    }

    public function testBinaryRoundTripAndAllocation(): void
    {
        $bytes = pack('e*', -0.0, INF, -INF, NAN, 1.0e-300);
        $buffer = $this->runtime->uploadBinary($bytes);
        self::assertSame(5, $buffer->count());
        self::assertSame(40, $buffer->sizeInBytes());
        self::assertSame($bytes, $buffer->toBinary());
        self::assertSame([0.0, 0.0], $this->runtime->allocate(2)->toArray());
        self::assertSame('', $this->runtime->allocate(0)->toBinary());
    }

    public function testRejectsTruncatedBinary(): void
    {
        $this->expectException(BufferException::class);
        $this->runtime->uploadBinary("1234567");
    }

    public function testNegativeLength(): void
    {
        $this->expectException(BufferException::class);
        $this->runtime->allocate(-1);
    }

    public function testCompileThenReuseAndChain(): void
    {
        $kernel = $this->runtime->compile('Second\norm');
        $x = $this->runtime->uploadBinary(pack('e*', 3.0, 5.0, 8.0));
        $y = $this->runtime->upload([4.0, 12.0, 15.0]);
        $norm = $this->runtime->map($kernel, $x, $y);
        self::assertSame([5.0, 13.0, 17.0], $norm->toArray());
        self::assertSame($norm->toBinary(), $this->runtime->map($kernel, $y, $x)->toBinary());
        self::assertSame([10.0, 26.0, 34.0], $this->runtime->map('First\single', $norm)->toArray());
        self::assertSame([3.0, 5.0, 8.0], $x->toArray());
        $kernel->release();
        $kernel->release();
        $this->expectException(KernelExecutionException::class);
        $this->runtime->map($kernel, $x, $y);
    }

    public function testEmptyInputsStillValidateOwnership(): void
    {
        $empty = $this->runtime->uploadBinary('');
        self::assertSame([], $this->runtime->map('First\add', $empty, $empty)->toArray());
        self::assertSame([], $this->runtime->map($this->runtime->compile('First\single'), $empty)->toArray());
        $other = new Runtime(new CpuBackend());
        $this->expectException(BufferException::class);
        $this->runtime->map('First\add', $empty, $other->allocate(0));
    }

    public function testForeignKernelEvenWithEmptyInputs(): void
    {
        $other = new Runtime(new CpuBackend());
        $kernel = $other->compile('First\single');
        $this->expectException(KernelExecutionException::class);
        $this->runtime->map($kernel, $this->runtime->allocate(0));
    }

    public function testReleasedBuffer(): void
    {
        $buffer = $this->runtime->allocate(1);
        $buffer->release();
        $buffer->release();
        $this->expectException(BufferException::class);
        $this->runtime->map('First\single', $buffer);
    }

    public function testMissingInput(): void
    {
        $this->expectException(BufferException::class);
        $this->runtime->map('First\single');
    }

    public function testMismatchedLengths(): void
    {
        $this->expectException(BufferException::class);
        $this->runtime->map('First\add', $this->runtime->allocate(0), $this->runtime->allocate(1));
    }

    public function testNoSideEffectsBeforeValidation(): void
    {
        $this->expectOutputString('');
        $this->expectException(CompilationException::class);
        $this->runtime->map('First\extra', $this->runtime->allocate(1), $this->runtime->allocate(1));
    }

    public function testInvalidEmptyKernelIsRejected(): void
    {
        $this->expectException(CompilationException::class);
        $this->runtime->map('First\plain', $this->runtime->allocate(0), $this->runtime->allocate(0));
    }

    public function testThreeInputsAndShortCircuit(): void
    {
        $x = $this->runtime->upload([1.0, 5.0]);
        $y = $this->runtime->upload([3.0, -2.0]);
        $z = $this->runtime->upload([4.0, 1.0]);
        self::assertSame([-1.0, -1.0], $this->runtime->map('Second\iterate', $x, $y, $z)->toArray());
        $zero = $this->runtime->allocate(2);
        self::assertSame([0.0, 0.0], $this->runtime->map('Second\guarded', $x, $zero)->toArray());
    }

    public function testDivisionFailureDoesNotPublishPartialResults(): void
    {
        $x = $this->runtime->upload([2.0, 3.0]);
        $y = $this->runtime->upload([1.0, -0.0]);
        try {
            $this->runtime->map('Second\divide', $x, $y);
            self::fail('Expected division by zero');
        } catch (KernelExecutionException $error) {
            self::assertInstanceOf(DivisionByZeroError::class, $error->getPrevious());
        }
        self::assertSame([0.5, 0.0], $this->runtime->map('Second\divide', $y, $x)->toArray());
    }

    public function testBufferOutlivesRuntime(): void
    {
        $buffer = (new Runtime(new CpuBackend()))->upload([42.0]);
        self::assertSame([42.0], $buffer->toArray());
        $buffer->release();
        $this->expectException(BufferException::class);
        $buffer->toBinary();
    }

    public function testTablesReadWholeBuffers(): void
    {
        $runtime = new Runtime(new CpuBackend());
        $sbox = array_map(static fn (int $k): int => ($k * 7 + 3) & 0xFF, range(0, 255));
        $table = $runtime->upload($sbox, IntegerType::UInt8);
        $bytes = $runtime->upload([0, 1, 255], IntegerType::UInt8);
        $out = $runtime->map('Tables\\substitute', $bytes, $table);
        self::assertSame(IntegerType::UInt8, $out->type);
        self::assertSame([3, 10, 252], $out->toArray());
        $samples = $runtime->upload([0.0, 10.0, 30.0], FloatType::Float64);
        self::assertSame([2.5, 15.0], $runtime->map('Tables\\curve', $runtime->upload([0, 1], IntegerType::UInt8), 0.25, $samples)->toArray());
        $set = $runtime->upload(array_map(static fn (int $k): int => $k % 3 === 0 ? 1 : 0, range(0, 255)), IntegerType::UInt8);
        self::assertSame([3, 6, 259], $runtime->filter('Tables\\member', $runtime->upload([1, 3, 4, 6, 258, 259], IntegerType::Int64), $set)->toArray());
        self::assertSame([3.0], $runtime->mapReduce(Reduction::Sum, 'Tables\\member', $runtime->upload([1, 3, 4, 6, 258, 259], IntegerType::Int64), $set)->toArray());
        $words = $runtime->upload([0xFFFF, 0xF0F0F0F0], IntegerType::UInt32);
        self::assertSame([0x12345678 ^ 0xFFFF, 0x12345678 ^ 0xF0F0F0F0], $runtime->map('Tables\\keyed', $runtime->upload([0, 1], IntegerType::Int64), $words, 0x12345678)->toArray());
        foreach ([
            [static fn () => $runtime->map('Tables\\substitute', $bytes, $runtime->upload([1.0, 2.0])), 'Argument 2 requires a UInt8 table buffer'],
            [static fn () => $runtime->map('Tables\\substitute', $bytes, 1), 'Argument 2 requires a UInt8 table buffer'],
            [static fn () => $runtime->map('Tables\\substitute', $bytes, $runtime->upload([1, 2], IntegerType::UInt8)), 'Table index outside the table: Undefined array key 255'],
            [static fn () => $runtime->map('Tables\\gather', $runtime->upload([-1], IntegerType::Int64), $runtime->upload([1.0], FloatType::Float32)), 'Undefined array key -1'],
            [static fn () => $runtime->map('Tables\\keyed', $runtime->upload([0], IntegerType::Int64), $words, $runtime->upload([1, 2], IntegerType::Int64)), 'Input lengths differ'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Expected: $message");
            } catch (\Photon\Exception\PhotonException $error) {
                self::assertStringContainsString($message, $error->getMessage());
            }
        }
        // Tables do not count as element buffers: a map needs one.
        $this->expectExceptionMessage('At least one input buffer is required');
        $runtime->map('Tables\\gather', 1, $runtime->upload([1.0], FloatType::Float32));
    }

    public function testScansHistogramsAndSorts(): void
    {
        $runtime = new Runtime(new CpuBackend());
        $ints = $runtime->upload([3, -1, 4, -1, 5], IntegerType::Int32);
        $sum = $runtime->scan(Reduction::Sum, $ints);
        self::assertSame(IntegerType::Int64, $sum->type);
        self::assertSame([3, 2, 6, 5, 10], $sum->toArray());
        self::assertSame([3, -1, -1, -1, -1], $runtime->scan(Reduction::Min, $ints)->toArray());
        self::assertSame([3, 3, 4, 4, 5], $runtime->scan(Reduction::Max, $ints)->toArray());
        self::assertSame([3, 3 ^ -1, (3 ^ -1) ^ 4, ((3 ^ -1) ^ 4) ^ -1, (((3 ^ -1) ^ 4) ^ -1) ^ 5], $runtime->scan(Reduction::BitXor, $ints)->toArray());
        // Sums wrap modulo 2^64 and UInt64 orders unsigned.
        self::assertSame([PHP_INT_MAX, PHP_INT_MIN], $runtime->scan(Reduction::Sum, $runtime->upload([PHP_INT_MAX, 1], IntegerType::Int64))->toArray());
        self::assertSame([1, -1], $runtime->scan(Reduction::Max, $runtime->upload([1, -1], IntegerType::UInt64))->toArray());
        self::assertSame([1.5, -0.5], $runtime->scan(Reduction::Sum, $runtime->upload([1.5, -2.0]))->toArray());
        self::assertNan($runtime->scan(Reduction::Max, $runtime->upload([1.0, NAN, 2.0]))->toArray()[2]);
        self::assertSame([], $runtime->scan(Reduction::Sum, $runtime->upload([]))->toArray());

        $counts = $runtime->histogram($runtime->upload([2, 0, 2, 3, 2], IntegerType::UInt8), 5);
        self::assertSame(IntegerType::Int64, $counts->type);
        self::assertSame([1, 0, 3, 1, 0], $counts->toArray());
        self::assertSame([0, 0], $runtime->histogram($runtime->upload([], IntegerType::Int32), 2)->toArray());

        self::assertSame([-3, 0, 2, 2, 9], $runtime->sort($runtime->upload([2, 9, -3, 2, 0], IntegerType::Int32))->toArray());
        self::assertSame([1, PHP_INT_MAX, PHP_INT_MIN, -1], $runtime->sort($runtime->upload([-1, PHP_INT_MIN, 1, PHP_INT_MAX], IntegerType::UInt64))->toArray());
        $sorted = $runtime->sort($runtime->upload([NAN, 1.0, -0.0, -INF, 0.0, INF, -2.5]))->toArray();
        self::assertSame([-INF, -2.5, -0.0, 0.0, 1.0, INF], array_slice($sorted, 0, 6));
        self::assertSame('-0', (string) $sorted[2]);
        self::assertNan($sorted[6]);

        foreach ([
            [static fn () => $runtime->histogram($runtime->upload([1, 5], IntegerType::UInt8), 5), 'Histogram value outside the bins'],
            [static fn () => $runtime->histogram($runtime->upload([-1], IntegerType::Int32), 5), 'Histogram value outside the bins'],
            [static fn () => $runtime->histogram($runtime->upload([1.0]), 5), 'Histograms count integer buffers'],
            [static fn () => $runtime->histogram($runtime->upload([1], IntegerType::UInt8), 0), 'Expected between 1 and 4294967296 bins'],
            [static fn () => $runtime->scan(Reduction::BitOr, $runtime->upload([1.0])), 'Bitwise reductions require integer buffers'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Expected: $message");
            } catch (\Photon\Exception\PhotonException $error) {
                self::assertStringContainsString($message, $error->getMessage());
            }
        }
    }

    public function testArgsortsAndGathers(): void
    {
        $runtime = new Runtime(new CpuBackend());
        // Equal keys keep their input order.
        $prices = $runtime->upload([2.5, 1.0, 2.5, -1.0]);
        $order = $runtime->argsort($prices);
        self::assertSame(IntegerType::UInt32, $order->type);
        self::assertSame([3, 1, 0, 2], $order->toArray());
        self::assertSame([40, 20, 10, 30], $runtime->gather($runtime->upload([10, 20, 30, 40], IntegerType::Int32), $order)->toArray());
        self::assertSame([3, 1, 0, 2], $runtime->argsort($runtime->upload([-1, 1, -1, 0], IntegerType::UInt64))->toArray());
        self::assertSame([], $runtime->argsort($runtime->upload([]))->toArray());
        // Any integer type indexes, and indexes may repeat.
        $picked = $runtime->gather($runtime->upload([7, 8], IntegerType::UInt8), $runtime->upload([1, 1, 0], IntegerType::Int64));
        self::assertSame(IntegerType::UInt8, $picked->type);
        self::assertSame([8, 8, 7], $picked->toArray());
        self::assertSame([], $runtime->gather($prices, $runtime->upload([], IntegerType::UInt32))->toArray());

        foreach ([
            [static fn () => $runtime->gather($prices, $runtime->upload([4], IntegerType::UInt8)), 'Gather index outside the values'],
            [static fn () => $runtime->gather($prices, $runtime->upload([-1], IntegerType::Int32)), 'Gather index outside the values'],
            [static fn () => $runtime->gather($prices, $prices), 'Gather takes an integer buffer of indexes'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Expected: $message");
            } catch (\Photon\Exception\PhotonException $error) {
                self::assertStringContainsString($message, $error->getMessage());
            }
        }
    }

    public function testBigIntegers(): void
    {
        $runtime = new Runtime(new CpuBackend());
        $big = new \Photon\Runtime\BigIntegers($runtime, 128);
        $p = '340282366920938463463374607431768211297'; // 2^128 - 159, prime
        $m = $big->modulus($p);
        self::assertSame('0xffffffffffffffffffffffffffffff61', $m->hex);
        $a = $big->upload(['0xffffffffffffffffffffffffffffff60', 2, '12345678901234567890']);
        $b = $big->upload([3]);
        self::assertSame(3, $big->count($a));
        self::assertSame(['2', '5', '12345678901234567893'], $big->toDecimal($big->modAdd($a, $b, $m)));
        self::assertSame(['340282366920938463463374607431768211293', '340282366920938463463374607431768211296', '12345678901234567887'], $big->toDecimal($big->modSub($a, $b, $m)));
        self::assertSame(['0x' . str_repeat('f', 30) . '63', '0x5', '0xab54a98ceb1f0ad5'], $big->toHex($big->add($a, $b)));
        // add and sub wrap modulo 2^128.
        self::assertSame(['0', '340282366920938463463374607431768211455'], $big->toDecimal($big->sub($big->upload([3, 2]), $big->upload([3]))));
        // Fermat: a^(p-1) = 1 mod p, and a^(p-2) is the inverse of a.
        $exponent = $big->upload(['340282366920938463463374607431768211296']);
        self::assertSame(['1', '1', '1'], $big->toDecimal($big->modPow($a, $exponent, $m)));
        $inverse = $big->modPow($a, $big->upload(['340282366920938463463374607431768211295']), $m);
        self::assertSame(['1', '1', '1'], $big->toDecimal($big->modMul($a, $inverse, $m)));
        self::assertSame(['0x9', '0x6'], $big->toHex($big->mul($big->upload([3, 2]), $b)));
        foreach ([
            [static fn () => $big->modulus(10), 'Expected an odd modulus above 1'],
            [static fn () => $big->modulus(1), 'Expected an odd modulus above 1'],
            [static fn () => $big->upload(['0x1' . str_repeat('0', 32)]), 'Value 0 is not a nonnegative integer below 2^128'],
            [static fn () => $big->modMul($big->upload([$p]), $b, $m), 'BigInt operand not below the modulus'],
            [static fn () => $big->add($a, $big->upload([1, 2])), 'Expected operands of equal length or a single integer'],
            [static fn () => $big->add($a, $runtime->upload([1.0])), 'Expected a UInt64 buffer of 2-limb integers'],
            [static fn () => $big->modAdd($a, $b, (new \Photon\Runtime\BigIntegers($runtime, 64))->modulus(7)), 'Expected a 128-bit modulus'],
            [static fn () => new \Photon\Runtime\BigIntegers($runtime, 100), 'Expected a multiple of 64 bits from 64 to 4096'],
        ] as [$call, $message]) {
            try {
                $call();
                self::fail("Expected: $message");
            } catch (\Photon\Exception\PhotonException $error) {
                self::assertStringContainsString($message, $error->getMessage());
            }
        }
    }

    public function testEarlyReturnsAndTernaries(): void
    {
        foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
            $runtime = new Runtime(new CpuBackend($precision));
            $x = $runtime->upload([-0.5, 0.0, 0.25, 1.0, 2.0]);
            self::assertSame([0.0, 0.0, 0.25, 1.0, 1.0], $runtime->map('Returns\\clamp01', $x)->toArray());
            self::assertSame([0.0, 0.0, 0.5, 1.0, 1.0], $runtime->map('Returns\\smoothstep', 0.0, 0.5, $x)->toArray());
            self::assertSame([-1.0, 0.0, 1.0, 1.0, 1.0], $runtime->map('Returns\\sign', $x)->toArray());
            self::assertSame([0.0, 0.0, 0.5, 2.0, 4.0], $runtime->map('Returns\\safeRatio', $x, $runtime->upload([0.0, 0.0, 0.5, 0.5, 0.5]))->toArray());
            self::assertSame([], $runtime->filter('Returns\\inBand', $runtime->upload([0.0, 1.0]))->toArray());
        }
        $runtime = new Runtime(new CpuBackend(IntegerType::Int64));
        $n = $runtime->upload([1, 2, 3, 6, 27], IntegerType::UInt32);
        self::assertSame([0, 1, 7, 8, -1], $runtime->map('Returns\\firstOne', $n)->toArray());
        self::assertSame([-1, 9, -1], $runtime->map('Returns\\guardedSquare', $runtime->upload([PHP_INT_MIN, -3, 3037000500], IntegerType::Int64))->toArray());
        self::assertSame([7, 7 ^ 0x5A], $runtime->map('Returns\\mixed', $runtime->upload([7, 7], IntegerType::Int64), $runtime->upload([0, 5], IntegerType::Int64))->toArray());
    }

    public function testKernelsCallUserFunctions(): void
    {
        foreach ([FloatType::Float64, FloatType::Float32] as $precision) {
            $runtime = new Runtime(new CpuBackend($precision));
            $x = $runtime->upload([-1.0, 0.0, 0.5, 1.0, 2.0]);
            self::assertSame([10.0, 10.0, 15.0, 20.0, 20.0], $runtime->map('Calls\\fade', $x, 10.0, 20.0)->toArray());
            self::assertSame([5.0], $runtime->map('Calls\\distance', $runtime->upload([4.0]), $runtime->upload([2.0]))->toArray());
            self::assertSame([25.0], $runtime->map('Calls\\distanceSquared', $runtime->upload([4.0]), $runtime->upload([2.0]))->toArray());
            self::assertSame([0.5], $runtime->filter('Calls\\selected', $x)->toArray());
            self::assertSame([1.5, 2.5], $runtime->map('Calls\\halfOf', $runtime->upload([3, 5], IntegerType::Int64))->toArray());
        }
        $runtime = new Runtime(new CpuBackend(IntegerType::Int64));
        self::assertSame([8, 16, 160], $runtime->map('Calls\\collatz', $runtime->upload([1, 2, 7], IntegerType::UInt32))->toArray());
        $keyed = $runtime->map('Calls\\keyed', $runtime->upload([5], IntegerType::Int64), $runtime->upload([9], IntegerType::Int64))->toArray();
        self::assertSame([\Calls\keyed(5, 9)], $keyed);
    }

    public function testCastsAndNestedLoops(): void
    {
        $specials = [NAN, INF, -INF, 1e19, -1e19, 9.2233720368547758e18, -9.2233720368547758e18, 9.223372036854774e18, -2.9, 2.9, -0.0, 1.5e300, 3.0e19];
        $expected = [0, 0, 0, -8446744073709551616, 8446744073709551616, PHP_INT_MIN, PHP_INT_MIN, 9223372036854773760, -2, 2, 0, 0, -6893488147419103232];
        $runtime = new Runtime(new CpuBackend());
        self::assertSame($expected, $runtime->map('Casts\\truncate', $runtime->upload($specials))->toArray());
        self::assertSame([1.0, 0.0, 0.0, 3.0], $runtime->map('Casts\\truthy', $runtime->upload([NAN, 0.0, -0.0, 2.0]))->toArray());
        self::assertSame([0.0, 0.25, 0.75], $runtime->map('Casts\\bucket', $runtime->upload([-1.0, 0.3, 0.99]), 4)->toArray());
        $single = new Runtime(new CpuBackend(FloatType::Float32));
        // 1e19 rounds to the Float32 value 9999999980506447872 first.
        self::assertSame([0, 0, -8446744093203103744, -2], $single->map('Casts\\truncate', $single->upload([NAN, -INF, 1e19, -2.9]))->toArray());
        $integers = new Runtime(new CpuBackend(IntegerType::Int64));
        self::assertSame([0, 1, 5, 7, 3], $integers->map('Casts\\flags', $integers->upload([0, 1, 4, 12, 11], IntegerType::Int64))->toArray());
        $n = [0, 5, 20, 255];
        $k = [0, 2, 10, 40];
        self::assertSame(array_map(\Casts\pairs(...), $n, $k), $integers->map('Casts\\pairs', $integers->upload($n, IntegerType::UInt8), $integers->upload($k, IntegerType::UInt8))->toArray());
        self::assertSame([-112.0, 112.0], $runtime->map('Casts\\grid', $runtime->upload([0.0, 1.0]))->toArray());
    }

    public function testBatchesRunImmediatelyOnTheCpu(): void
    {
        $runtime = new Runtime(new CpuBackend());
        self::assertSame([2.0], $runtime->batch(static fn (Runtime $runtime): array => $runtime->map('First\\add', $runtime->upload([1.0]), 1.0)->toArray()));
        $this->expectException(KernelExecutionException::class);
        $runtime->batch(static fn (Runtime $runtime) => $runtime->map('Second\\divide', $runtime->upload([1.0]), 0.0));
    }

    public function testKernelNamesCompileOnce(): void
    {
        $runtime = new Runtime(new CpuBackend());
        $x = $runtime->upload([1.0, 2.0]);
        $start = hrtime(true);
        for ($k = 0; $k < 200; ++$k) {
            $runtime->map('\\FIRST\\add', $x, 1.0);
        }
        // Without the cache every call parses and analyzes the source again, about 6 ms.
        self::assertLessThan(0.3, (hrtime(true) - $start) / 1e9);
        // A kernel from compile() belongs to the caller; releasing it leaves names working.
        $runtime->compile('First\\add')->release();
        self::assertSame([2.0, 3.0], $runtime->map('First\\add', $x, 1.0)->toArray());
    }

    public function testMatricesUploadMultiplyAndTranspose(): void
    {
        $runtime = new Runtime(new CpuBackend());
        $a = $runtime->matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        self::assertSame([2, 3], [$a->rows, $a->columns]);
        $product = $runtime->matmul($a, $runtime->transpose($a));
        self::assertSame([[14.0, 32.0], [32.0, 77.0]], $product->toArray());
        self::assertSame([], $runtime->matrix([])->toArray());
        self::assertSame([[], []], (new \Photon\Memory\Matrix($runtime->upload([]), 2, 0))->toArray());
        // Each step rounds to Float32, as CUDA does.
        $single = new Runtime(new CpuBackend(type: FloatType::Float32));
        $x = $single->matrix([[1.0, 1.0e-8, -1.0]]);
        self::assertSame([[0.0]], $single->matmul($x, $single->matrix([[1.0], [1.0], [1.0]]))->toArray());
        foreach ([
            fn () => $runtime->matrix([[1.0], [2.0, 3.0]]),
            fn () => $runtime->matrix(['a' => [1.0]]),
            fn () => $runtime->matrix([[1.0], 2.0]),
            fn () => new \Photon\Memory\Matrix($runtime->upload([1.0, 2.0]), 1, 3),
            fn () => new \Photon\Memory\Matrix($runtime->upload([]), -1, 0),
        ] as $invalid) {
            try {
                $invalid();
                self::fail('Expected an invalid matrix');
            } catch (BufferException) {
            }
        }
        try {
            $runtime->matrix([1.0, 2.0]);
            self::fail('Expected a list of rows');
        } catch (BufferException $error) {
            self::assertSame('Expected a list of rows, each a list of values', $error->getMessage());
        }
        $a->release();
        $this->expectException(BufferException::class);
        $runtime->transpose($a);
    }

    public function testRowAndColumnParametersReceiveIndexes(): void
    {
        $runtime = new Runtime(new CpuBackend());
        $x = $runtime->matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        self::assertSame([[1.0, 3.0, 5.0], [8.0, 11.0, 14.0]], $runtime->mapMatrix('Indexes\\scaled', $x)->toArray());
        self::assertSame([[1.0, 0.0, 0.0], [4.0, 5.0, 0.0]], $runtime->mapMatrix('Indexes\\lower', $x)->toArray());
        $grid = $runtime->mapMatrix('Indexes\\checker', $runtime->matrix([[0, 0], [0, 0], [0, 0]], IntegerType::Int64));
        self::assertSame([[0, 1], [65536, 65537], [131072, 131073]], $grid->toArray());
        // One-dimensional calls see one row.
        $values = $runtime->upload([10.0, 20.0, 30.0]);
        self::assertSame([10.0, 21.0, 32.0], $runtime->map('Indexes\\position', $values)->toArray());
        self::assertSame([10.0, 20.0, 30.0], $runtime->map('Indexes\\rowOnly', $values)->toArray());
        self::assertSame([10.0, 30.0], $runtime->filter('Indexes\\evenIndex', $values)->toArray());
        self::assertSame([63.0], $runtime->mapReduce(Reduction::Sum, 'Indexes\\position', $values)->toArray());
        self::assertSame([7, 6, 5], $runtime->map('Indexes\\masked', $runtime->upload([7, 7, 7], IntegerType::Int64))->toArray());
        self::assertSame([[], [], []], $runtime->mapMatrix('Indexes\\scaled', new \Photon\Memory\Matrix($runtime->upload([]), 3, 0))->toArray());
        foreach ([
            fn () => $runtime->mapMatrix('Indexes\\scaled', $x, 1.0),
            fn () => $runtime->mapMatrix('Indexes\\position', $x, $runtime->matrix([[1.0, 2.0]])),
            fn () => $runtime->mapMatrix('Indexes\\checker', 1),
            fn () => $runtime->map('Indexes\\position', $values, 1),
        ] as $invalid) {
            try {
                $invalid();
                self::fail('Expected invalid arguments');
            } catch (BufferException) {
            }
        }
        $this->expectExceptionMessage('The first filter parameter receives the values, not an index');
        $runtime->filter('Indexes\\indexFirst', $values);
    }
}
