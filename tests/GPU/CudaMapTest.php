<?php

declare(strict_types=1);

use Photon\Backend\Cuda\CudaBackend;
use Photon\Exception\BackendUnavailableException;
use Photon\Exception\PhotonException;
use Photon\Runtime\Runtime;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';

final class CudaMapTest extends TestCase
{
    private function runtime(): Runtime
    {
        try {
            return new Runtime(new CudaBackend());
        } catch (BackendUnavailableException $error) {
            if ($error->getMessage() === 'CUDA_ERROR_NO_DEVICE') {
                self::markTestSkipped($error->getMessage());
            }
            throw $error;
        }
    }

    public function testForeignContextRejected(): void
    {
        $runtime = $this->runtime();
        $other = $this->runtime();
        $a = $runtime->upload([1.0]);
        $b = $other->upload([2.0]);
        $this->expectExceptionMessage('Incompatible input buffers');
        $runtime->map('First\add', $a, $b);
    }

    public function testLengthMismatch(): void
    {
        $runtime = $this->runtime();
        $this->expectExceptionMessage('Input lengths differ');
        $runtime->map('First\add', $runtime->upload([]), $runtime->upload([1.0]));
    }

    public function testMissingInput(): void
    {
        $runtime = $this->runtime();
        $this->expectExceptionMessage('Expected 2 input buffers');
        $runtime->map('First\add', $runtime->upload([]));
    }

    public function testEuclideanNorm(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([3.0, 5.0, 8.0]);
        $y = $runtime->upload([4.0, 12.0, 15.0]);
        self::assertSame([5.0, 13.0, 17.0], $runtime->map('Second\norm', $x, $y)->toArray());
    }

    public function testUnaryKernelAcrossBlockBoundary(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload(array_fill(0, 257, -1.5));
        self::assertSame(array_fill(0, 257, -3.0), $runtime->map('First\single', $x)->toArray());
    }

    public function testMathFunctions(): void
    {
        $runtime = $this->runtime();
        $result = $runtime->map('Second\math', $runtime->upload([1.0]));
        // At x = 1 the expression reduces to 5 + sin(1) + cos(1) + tan(1) + e.
        self::assertEqualsWithDelta(10.657462844, $result->toArray()[0], 1e-9);
    }

    public function testDescendingLoopAndFinalCounter(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([1.0, 5.0]);
        $y = $runtime->upload([3.0, -2.0]);
        $z = $runtime->upload([4.0, 1.0]);
        self::assertSame([-1.0, -1.0], $runtime->map('Second\iterate', $x, $y, $z)->toArray());
    }

    public function testShortCircuitSkipsUnsafeDivision(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([2.0, 4.0, -3.0, 0.0]);
        $y = $runtime->upload([-0.0, 2.0, 1.0, 1.0]);
        self::assertSame([0.0, 2.0, -1.0, 0.0], $runtime->map('Second\guarded', $x, $y)->toArray());
    }

    public function testFailedMapLeavesInputsUsable(): void
    {
        $runtime = $this->runtime();
        $x = $runtime->upload([2.0, 3.0]);
        $y = $runtime->upload([1.0, 0.0]);
        try {
            $runtime->map('Second\divide', $x, $y);
            self::fail('Expected a device division error');
        } catch (PhotonException $error) {
            self::assertStringContainsString('Division by zero', $error->getMessage());
        }
        self::assertSame([0.5, 0.0], $runtime->map('Second\divide', $y, $x)->toArray());
    }

    public function testAdditionOnDevice(): void
    {
        $runtime = $this->runtime();
        $a = $runtime->upload([1.5, -4.0, 0.0]);
        $b = $runtime->upload([2.25, 1.0, -0.5]);
        $sum = $runtime->map('First\add', $a, $b);
        self::assertSame(24, $sum->sizeInBytes());
        self::assertSame([6.0, -2.0, -1.0], $runtime->map('First\add', $sum, $b)->toArray());
        self::assertSame([3.75, -3.0, -0.5], $sum->toArray());
        self::assertSame([1.5, -4.0, 0.0], $a->toArray());
        $empty = $runtime->upload([]);
        self::assertSame([], $runtime->map('First\add', $empty, $empty)->toArray());
        $sum->release();
        $sum->release();
        $this->expectException(PhotonException::class);
        $sum->toArray();
    }
}
