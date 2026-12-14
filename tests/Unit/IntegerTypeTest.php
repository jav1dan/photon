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

    /** @return iterable<array{IntegerType, array<array-key, mixed>}> */
    public static function invalidInputs(): iterable
    {
        yield [IntegerType::Int32, [-2147483649]];
        yield [IntegerType::Int32, [2147483648]];
        yield [IntegerType::Int32, [1.0]];
        yield [IntegerType::Int64, ['2']];
        yield [IntegerType::Int64, [1 => 1]];
        yield [IntegerType::Int64, [true]];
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
