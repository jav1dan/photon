<?php

declare(strict_types=1);

use Photon\Backend\Cuda\CudaBackend;
use Photon\Exception\BackendUnavailableException;
use Photon\Exception\PhotonException;
use Photon\Runtime\Runtime;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';

final class AdditionTest extends TestCase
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
        $this->expectExceptionMessage('Expected two input buffers');
        $runtime->map('First\add', $runtime->upload([]));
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
