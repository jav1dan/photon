<?php

declare(strict_types=1);

use Photon\Exception\BufferException;
use Photon\Memory\IntegerType;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

final class IntegerTypeTest extends TestCase
{
    public function testSignedLittleEndianWords(): void
    {
        $type = IntegerType::Int32;
        $values = [-2147483648, -1, 0, 2147483647];
        $bytes = $type->encode($values);
        self::assertSame('00000080ffffffff00000000ffffff7f', bin2hex($bytes));
        self::assertSame($values, $type->decode($bytes));
    }

    public function testFullWidthIntegersStayExact(): void
    {
        $type = IntegerType::Int64;
        $values = [PHP_INT_MIN, -1, 9007199254740993, PHP_INT_MAX];
        $bytes = $type->encode($values);
        self::assertSame('0000000000000080ffffffffffffffff0100000000002000ffffffffffffff7f', bin2hex($bytes));
        self::assertSame($values, $type->decode($bytes));
        foreach (IntegerType::cases() as $format) {
            self::assertSame([], $format->decode($format->encode([])));
        }
    }

    public function testUnsignedTypes(): void
    {
        self::assertSame('00807fff', bin2hex(IntegerType::UInt8->encode([0, 128, 127, 255])));
        self::assertSame([0, 128, 127, 255], IntegerType::UInt8->decode("\x00\x80\x7f\xff"));
        $words = [0, 0x80000000, 0xFFFFFFFF];
        self::assertSame('0000000000000080ffffffff', bin2hex(IntegerType::UInt32->encode($words)));
        self::assertSame($words, IntegerType::UInt32->decode(IntegerType::UInt32->encode($words)));
        // UInt64 keeps the two's complement bit pattern of PHP ints.
        self::assertSame('ffffffffffffffff', bin2hex(IntegerType::UInt64->encode([-1])));
        self::assertSame([PHP_INT_MIN], IntegerType::UInt64->decode(IntegerType::UInt64->encode([PHP_INT_MIN])));
        self::assertSame([1, 4, 4, 8, 8], array_map(
            static fn (IntegerType $type): int => $type->width(),
            [IntegerType::UInt8, IntegerType::Int32, IntegerType::UInt32, IntegerType::Int64, IntegerType::UInt64],
        ));
    }

    public function testWrapKeepsTheLowBits(): void
    {
        self::assertSame(0x34, IntegerType::UInt8->wrap(0x1234));
        self::assertSame(0xFF, IntegerType::UInt8->wrap(-1));
        self::assertSame(0xFFFFFFFF, IntegerType::UInt32->wrap(-1));
        self::assertSame(-0x80000000, IntegerType::Int32->wrap(0x80000000));
        self::assertSame(-1, IntegerType::Int32->wrap(0x1FFFFFFFF));
        self::assertSame(PHP_INT_MIN, IntegerType::UInt64->wrap(PHP_INT_MIN));
    }

    /** @return iterable<array{IntegerType, array<array-key, mixed>}> */
    public static function invalidInputs(): iterable
    {
        yield [IntegerType::Int32, [-2147483649]];
        yield [IntegerType::Int32, [2147483648]];
        yield [IntegerType::Int32, [1.0]];
        yield [IntegerType::Int64, ['2']];
        yield [IntegerType::Int64, [1 => 1]];
        yield [IntegerType::Int64, [true]];
        yield [IntegerType::UInt8, [256]];
        yield [IntegerType::UInt8, [-1]];
        yield [IntegerType::UInt32, [0x100000000]];
        yield [IntegerType::UInt32, [-1]];
        yield [IntegerType::UInt64, [1.0]];
    }

    /** @param array<array-key, mixed> $values */
    #[DataProvider('invalidInputs')]
    public function testRejectsInvalidInput(IntegerType $type, array $values): void
    {
        $this->expectException(BufferException::class);
        $type->encode($values);
    }

    public function testRejectsIncompleteWord(): void
    {
        $this->expectException(BufferException::class);
        IntegerType::Int64->decode('1234');
    }

    public function testRejectsOverflow(): void
    {
        $this->expectException(BufferException::class);
        IntegerType::Int32->bytes(intdiv(PHP_INT_MAX, 4) + 1);
    }
}
