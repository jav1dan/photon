<?php

declare(strict_types=1);

use Photon\ct;
use Photon\mod;
use Photon\u32;
use Photon\u64;
use Photon\u8;
use PHPUnit\Framework\Attributes\RequiresPhpExtension;
use PHPUnit\Framework\TestCase;

final class IntrinsicsTest extends TestCase
{
    private const TWO64 = '18446744073709551616';

    public function testKnownValues(): void
    {
        self::assertSame(0, u8\add(200, 56));
        self::assertSame(255, u8\sub(0, 1));
        self::assertSame(0x0F, u8\rotl(0xF0, 4));
        self::assertSame(0x78, u8\rotr(0xF0, 9));
        self::assertSame(0, u32\add(0xFFFFFFFF, 1));
        self::assertSame(0xFFFFFFFE, u32\mul(0xFFFFFFFF, 2));
        self::assertSame(0xFFFFFFFE, u32\mulhi(0xFFFFFFFF, 0xFFFFFFFF));
        self::assertSame(0x80000000, u32\rotr(1, 1));
        self::assertSame(PHP_INT_MIN, u64\add(PHP_INT_MAX, 1));
        self::assertSame(-1, u64\sub(0, 1));
        self::assertSame(1, u64\mul(-1, -1));
        self::assertSame(-2, u64\mulhi(-1, -1));
        self::assertSame(PHP_INT_MAX, u64\shr(-1, 1));
        self::assertSame(0, u64\shr(-1, 64));
        self::assertSame(PHP_INT_MIN, u64\rotr(1, 1));
        self::assertSame(1, u64\rotl(PHP_INT_MIN, 1));
        self::assertTrue(u64\lt(PHP_INT_MAX, PHP_INT_MIN));
        self::assertFalse(u64\lt(-1, 0));
        self::assertSame(7, ct\select(true, 7, 9));
        self::assertSame(9, ct\select(false, 7, 9));
        // Goldilocks prime 2^64 - 2^32 + 1, read as UInt64.
        $p = -4294967295;
        self::assertSame(0, mod\add($p - 1, 1, $p));
        self::assertSame(-4294967296, mod\sub(0, 1, $p));
        self::assertSame(1, mod\pow(7, -4294967296, $p));
        self::assertSame(1, mod\mul(-4294967296, -4294967296, $p));
        self::assertSame(0, mod\pow(5, 0, 1));
        self::assertSame(445, mod\pow(4, 13, 497));
    }

    public function testErrorsMatchPhpOperators(): void
    {
        try {
            u64\shr(1, -1);
            self::fail('Negative shift');
        } catch (ArithmeticError $error) {
            self::assertSame('Bit shift by negative number', $error->getMessage());
        }
        $this->expectException(DivisionByZeroError::class);
        $this->expectExceptionMessage('Modulo by zero');
        mod\mul(3, 4, 0);
    }

    #[RequiresPhpExtension('bcmath')]
    public function testRandomOperandsAgainstBcmath(): void
    {
        mt_srand(11);
        $values = [0, 1, -1, PHP_INT_MAX, PHP_INT_MIN, 0xFFFFFFFF, 0x100000000];
        for ($i = 0; $i < 60; ++$i) {
            $values[] = mt_rand(PHP_INT_MIN, PHP_INT_MAX);
        }
        foreach ($values as $a) {
            foreach ($values as $b) {
                [$x, $y] = [self::unsigned($a), self::unsigned($b)];
                self::assertSame(self::signed(bcadd($x, $y)), u64\add($a, $b));
                self::assertSame(self::signed(bcsub($x, $y)), u64\sub($a, $b));
                self::assertSame(self::signed(bcmul($x, $y)), u64\mul($a, $b));
                self::assertSame(self::signed(bcdiv(bcmul($x, $y), self::TWO64, 0)), u64\mulhi($a, $b));
                self::assertSame(bccomp($x, $y) < 0, u64\lt($a, $b));
                $words = bcmul((string) ($a & 0xFFFFFFFF), (string) ($b & 0xFFFFFFFF));
                self::assertSame((int) bcmod($words, '4294967296'), u32\mul($a, $b));
                self::assertSame((int) bcdiv($words, '4294967296', 0), u32\mulhi($a, $b));
                $n = $b & 127;
                $k = $n & 63;
                $rotated = bcadd(bcmod(bcmul($x, bcpow('2', (string) $k)), self::TWO64), bcdiv($x, bcpow('2', (string) (64 - $k)), 0));
                self::assertSame(self::signed($rotated), u64\rotl($a, $n));
                self::assertSame(u64\rotl($a, $n), u64\rotr($a, -$n));
                self::assertSame($n >= 64 ? 0 : self::signed(bcdiv($x, bcpow('2', (string) $n), 0)), u64\shr($a, $n));
            }
        }
        foreach (array_slice($values, 0, 25) as $m) {
            if ($m === 0) {
                continue;
            }
            $z = self::unsigned($m);
            foreach (array_slice($values, 20, 6) as $a) {
                $b = $a ^ 0x5DEECE66D;
                [$x, $y] = [self::unsigned($a), self::unsigned($b)];
                self::assertSame(self::signed(bcmod(bcadd($x, $y), $z)), mod\add($a, $b, $m));
                self::assertSame(self::signed(bcmod(bcadd(bcsub(bcmod($x, $z), bcmod($y, $z)), $z), $z)), mod\sub($a, $b, $m));
                self::assertSame(self::signed(bcmod(bcmul($x, $y), $z)), mod\mul($a, $b, $m));
                self::assertSame(self::signed(bcpowmod($x, $y, $z)), mod\pow($a, $b, $m));
            }
        }
    }

    /** @return numeric-string */
    private static function unsigned(int $value): string
    {
        return $value < 0 ? bcadd((string) $value, self::TWO64) : (string) $value;
    }

    /** @param numeric-string $value */
    private static function signed(string $value): int
    {
        $value = bcmod(bcadd(bcmod($value, self::TWO64), self::TWO64), self::TWO64);
        return (int) (bccomp($value, '9223372036854775807') > 0 ? bcsub($value, self::TWO64) : $value);
    }
}
