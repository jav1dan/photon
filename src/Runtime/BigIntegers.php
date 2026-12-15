<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Exception\BufferException;
use Photon\Math\Multiword;
use Photon\Memory\Buffer;
use Photon\Memory\IntegerType;

/**
 * Unsigned integers of a fixed width, a multiple of 64 bits up to 4096,
 * for RSA, Diffie-Hellman and elliptic-curve field arithmetic. A buffer of
 * big integers is a UInt64 buffer with the little-endian 64-bit limbs of
 * each integer in turn.
 *
 * Every operation works element by element. Each operand holds the same
 * number of integers or a single one, which every index uses. add, sub and
 * mul wrap modulo 2^bits. Modular operations take a Modulus and require
 * operands below it, except the exponent of modPow; they return fully
 * reduced results. On CUDA they use Montgomery multiplication, and modPow
 * runs a Montgomery ladder over every exponent bit with masked swaps, so
 * neither branches nor addresses depend on the operands.
 */
final class BigIntegers
{
    public readonly int $limbs;

    public function __construct(private readonly Runtime $runtime, public readonly int $bits)
    {
        if ($bits < 64 || $bits > 4096 || $bits % 64 !== 0) {
            throw new BufferException('Expected a multiple of 64 bits from 64 to 4096');
        }
        $this->limbs = intdiv($bits, 64);
    }

    /**
     * Upload nonnegative ints, decimal strings or 0x-prefixed hex strings.
     *
     * @param list<int|string> $values
     */
    public function upload(array $values): Buffer
    {
        $limbs = [];
        foreach ($values as $index => $value) {
            $parsed = Multiword::parse($value, $this->limbs)
                ?? throw new BufferException("Value $index is not a nonnegative integer below 2^$this->bits");
            array_push($limbs, ...$parsed);
        }
        return $this->runtime->upload($limbs, IntegerType::UInt64);
    }

    /** The number of integers in a buffer of this width. */
    public function count(Buffer $values): int
    {
        if ($values->type !== IntegerType::UInt64 || $values->count() % $this->limbs !== 0) {
            throw new BufferException("Expected a UInt64 buffer of $this->limbs-limb integers");
        }
        return intdiv($values->count(), $this->limbs);
    }

    /** @return list<string> Lowercase 0x-prefixed hex. */
    public function toHex(Buffer $values): array
    {
        return array_map(Multiword::hex(...), $this->download($values));
    }

    /** @return list<string> */
    public function toDecimal(Buffer $values): array
    {
        return array_map(Multiword::decimal(...), $this->download($values));
    }

    /** Prepare an odd modulus above 1 for modular operations. */
    public function modulus(int|string $value): Modulus
    {
        $m = Multiword::parse($value, $this->limbs);
        $one = array_fill(0, $this->limbs, 0);
        $one[0] = 1;
        if ($m === null || ($m[0] & 1) === 0 || !Multiword::less($one, $m)) {
            throw new BufferException("Expected an odd modulus above 1 and below 2^$this->bits");
        }
        [$inverse, $square] = Multiword::context($m);
        $context = $this->runtime->upload([...$m, ...$square, $inverse], IntegerType::UInt64);
        return new Modulus(Multiword::hex($m), $context, $this->bits);
    }

    public function add(Buffer $a, Buffer $b): Buffer
    {
        return $this->run('add', $a, $b);
    }

    public function sub(Buffer $a, Buffer $b): Buffer
    {
        return $this->run('sub', $a, $b);
    }

    /** The low bits of the product. */
    public function mul(Buffer $a, Buffer $b): Buffer
    {
        return $this->run('mul', $a, $b);
    }

    public function modAdd(Buffer $a, Buffer $b, Modulus $m): Buffer
    {
        return $this->run('modadd', $a, $b, $m);
    }

    public function modSub(Buffer $a, Buffer $b, Modulus $m): Buffer
    {
        return $this->run('modsub', $a, $b, $m);
    }

    public function modMul(Buffer $a, Buffer $b, Modulus $m): Buffer
    {
        return $this->run('modmul', $a, $b, $m);
    }

    /** base^exponent mod m for any exponent below 2^bits. */
    public function modPow(Buffer $base, Buffer $exponent, Modulus $m): Buffer
    {
        return $this->run('modpow', $base, $exponent, $m);
    }

    private function run(string $operation, Buffer $a, Buffer $b, ?Modulus $m = null): Buffer
    {
        $counts = [$this->count($a), $this->count($b)];
        $count = max($counts);
        foreach ($counts as $each) {
            if ($each !== $count && $each !== 1) {
                throw new BufferException('Expected operands of equal length or a single integer');
            }
        }
        if ($m !== null && $m->bits !== $this->bits) {
            throw new BufferException("Expected a $this->bits-bit modulus");
        }
        if ($count === 0 || min($counts) === 0) {
            return $this->runtime->upload([], IntegerType::UInt64);
        }
        $operands = $m === null ? [$a, $b] : [$a, $b, $m->context];
        return $this->runtime->multiword($operation, $this->limbs, $count, ...$operands);
    }

    /** @return list<list<int>> */
    private function download(Buffer $values): array
    {
        $this->count($values);
        /** @var list<int> $limbs */
        $limbs = $values->toArray();
        return array_chunk($limbs, max(1, $this->limbs));
    }
}
