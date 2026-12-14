<?php

declare(strict_types=1);

use Photon\Backend\Cuda\CudaBackend;
use Photon\Backend\Resources;
use Photon\Exception\BackendUnavailableException;
use PHPUnit\Framework\TestCase;

final class ResourceTest extends TestCase
{
    public function testReleaseCallbacksRunOnceOnLastReference(): void
    {
        /** @var Resources<int, int> $resources */
        $resources = new Resources();
        $freed = [];
        $free = static function (int $id) use (&$freed): void {
            $freed[] = $id;
        };
        $buffer = $resources->buffer(0, 11, static fn (): string => '', $free);
        $kernel = $resources->kernel((new Photon\Compiler\Lowering\Compiler())->compile('First\add'), 12, $free);
        $copy = $buffer;
        unset($resources, $buffer);
        self::assertSame([], $freed);
        unset($copy);
        self::assertSame([11], $freed);
        $kernel->release();
        unset($kernel);
        self::assertSame([11, 12], $freed);
    }

    public function testInvalidDeviceCannotFallBackToCpu(): void
    {
        self::assertFalse(CudaBackend::isAvailable(-1));
        $this->expectException(BackendUnavailableException::class);
        new CudaBackend(device: 4294967296);
    }
}
