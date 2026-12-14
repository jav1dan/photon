<?php

declare(strict_types=1);

use Photon\Exception\PhotonException;
use Photon\Memory\Buffer;
use Photon\Memory\Float64;
use Photon\Memory\FloatType;
use PHPUnit\Framework\TestCase;

final class MemoryTest extends TestCase
{
    public function testFloat32Encoding(): void
    {
        $type = FloatType::Float32;
        self::assertSame('0000803f00000080', bin2hex($type->encode([1.0, -0.0])));
        self::assertSame([16777216.0], $type->decode($type->encode([16777217.0])));
        self::assertSame([], $type->decode(''));
        $this->expectException(PhotonException::class);
        $type->decode('abc');
    }

    public function testFloat32Overflow(): void
    {
        $this->expectException(PhotonException::class);
        FloatType::Float32->bytes(intdiv(PHP_INT_MAX, 4) + 1);
    }

    public function testLittleEndianEncoding(): void
    {
        self::assertSame('000000000000f03f', bin2hex(Float64::encode([1.0])));
        self::assertSame([], Float64::decode(Float64::encode([])));
        $values = [-0.25, INF, -INF];
        self::assertSame($values, Float64::decode(Float64::encode($values)));
    }

    public function testRejectsOverflow(): void
    {
        $this->expectException(PhotonException::class);
        Float64::bytes(intdiv(PHP_INT_MAX, 8) + 1);
    }

    public function testRejectsCoercion(): void
    {
        $this->expectException(PhotonException::class);
        Float64::encode(['2.0']);
    }

    public function testRejectsSparseArray(): void
    {
        $this->expectException(PhotonException::class);
        Float64::encode([1 => 2.0]);
    }

    public function testRejectsTruncatedData(): void
    {
        $this->expectException(PhotonException::class);
        Float64::decode('x');
    }

    public function testReleaseOnlyOnceAndNoReadAfterRelease(): void
    {
        $calls = 0;
        $buffer = new Buffer(2, static fn () => self::fail('Unexpected download'), static function () use (&$calls): void {
            ++$calls;
        });
        self::assertSame(16, $buffer->sizeInBytes());
        $buffer->release();
        $buffer->release();
        self::assertSame(1, $calls);
        $this->expectException(PhotonException::class);
        $buffer->toArray();
    }
}
