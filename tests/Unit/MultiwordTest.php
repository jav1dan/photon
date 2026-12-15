<?php

declare(strict_types=1);

use Photon\Math\Multiword;
use PHPUnit\Framework\TestCase;

final class MultiwordTest extends TestCase
{
    public function testConversions(): void
    {
        $max = '115792089237316195423570985008687907853269984665640564039457584007913129639935';
        self::assertSame([-1, -1, -1, -1], Multiword::parse($max, 4));
        self::assertSame($max, Multiword::decimal([-1, -1, -1, -1]));
        self::assertSame('0x' . str_repeat('f', 64), Multiword::hex([-1, -1, -1, -1]));
        self::assertNull(Multiword::parse('115792089237316195423570985008687907853269984665640564039457584007913129639936', 4));
        self::assertNull(Multiword::parse('0x1' . str_repeat('0', 64), 4));
        self::assertNull(Multiword::parse(-1, 1));
        self::assertNull(Multiword::parse('12a', 1));
        self::assertSame([0x0123456789ABCDEF, 0x10], Multiword::parse('0x100123456789abcdef', 2));
        self::assertSame([0, 0], Multiword::parse('0', 2));
        self::assertSame('0', Multiword::decimal([0, 0]));
        self::assertSame('0x0', Multiword::hex([0]));
        self::assertSame('18446744073709551616', Multiword::decimal([0, 1]));
    }

    public function testArithmeticMatchesBcmath(): void
    {
        if (!function_exists('bcpowmod')) {
            self::markTestSkipped('BCMath is not loaded');
        }
        mt_srand(13);
        $random = static function (int $bits): string {
            $digits = (string) mt_rand(1, 9);
            while (strlen($digits) < $bits * 0.30103 + 2) {
                $digits .= mt_rand(0, 9);
            }
            return bcmod($digits, bcpow('2', (string) $bits));
        };
        foreach ([64, 192] as $bits) {
            $limbs = intdiv($bits, 64);
            $r = bcpow('2', (string) $bits);
            for ($t = 0; $t < 20; ++$t) {
                $m = $random($bits);
                if (bcmod($m, '2') === '0') {
                    $m = bcadd($m, '1');
                }
                [$a, $b, $e] = [bcmod($random($bits), $m), bcmod($random($bits), $m), $random($bits)];
                [$ma, $mb, $mm, $me] = array_map(static fn (string $v): array => Multiword::parse($v, $limbs) ?? [], [$a, $b, $m, $e]);
                [$inverse, $square] = Multiword::context($mm);
                self::assertSame(bcmod(bcadd($a, $b), $r), Multiword::decimal(Multiword::add($ma, $mb)));
                self::assertSame(bcmod(bcadd(bcsub($a, $b), $r), $r), Multiword::decimal(Multiword::sub($ma, $mb)));
                self::assertSame(bcmod(bcmul($a, $b), $r), Multiword::decimal(Multiword::mul($ma, $mb)));
                self::assertSame(bcmod(bcadd($a, $b), $m), Multiword::decimal(Multiword::modAdd($ma, $mb, $mm)));
                self::assertSame(bcmod(bcadd(bcsub($a, $b), $m), $m), Multiword::decimal(Multiword::modSub($ma, $mb, $mm)));
                self::assertSame(bcmod(bcmul($a, $b), $m), Multiword::decimal(Multiword::modMul($ma, $mb, $mm, $inverse, $square)));
                // The ladder itself, not the GMP or BCMath shortcut.
                self::assertSame(bcpowmod($a, $e, $m), Multiword::decimal(Multiword::modPow($ma, $me, $mm, $inverse, $square)));
            }
        }
    }
}
