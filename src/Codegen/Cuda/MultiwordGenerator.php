<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

/**
 * Fixed-width unsigned integers of 64-bit limbs, one integer per thread.
 * The kernels are maps whose operands are either per-element buffers ('b')
 * or one broadcast integer passed as a table ('ts'); a thread writes the
 * limbs of its result. Modular operations take a Montgomery context, a
 * broadcast buffer of m, R^2 mod m and -m^-1 mod 2^64, and run without
 * branches or addresses that depend on the operands: CIOS Montgomery
 * multiplication with a masked final subtraction, masked modular addition
 * and subtraction, and a Montgomery ladder with masked swaps over every
 * exponent bit. Operands of modular operations must be below m; others set
 * status 8.
 */
final class MultiwordGenerator
{
    // Bump on any change to the emitted source to invalidate cached PTX.
    public const VERSION = '1';

    /** Operation => operand count, including the context of modular operations. */
    public const OPERATIONS = [
        'add' => 2,
        'sub' => 2,
        'mul' => 2,
        'modadd' => 3,
        'modsub' => 3,
        'modmul' => 3,
        'modpow' => 3,
    ];

    /** @param string $layout 'b' or 'ts' per operand, or '' when every operand is a buffer. */
    public function generate(string $operation, int $limbs, string $layout): string
    {
        $operands = self::OPERATIONS[$operation] ?? throw new \InvalidArgumentException("Unknown multiword operation $operation");
        if ($limbs < 1 || $limbs > 64) {
            throw new \InvalidArgumentException('Expected 1 to 64 limbs');
        }
        $kinds = $layout === '' ? array_fill(0, $operands, 'b') : self::kinds($layout);
        if (count($kinds) !== $operands || ($operands === 3 && $kinds[2] !== 't')) {
            throw new \InvalidArgumentException('Invalid multiword layout');
        }
        $parameters = [];
        $pointers = [];
        foreach ($kinds as $k => $kind) {
            $slot = count($parameters);
            $parameters[] = "const long long* input$slot";
            if ($kind === 't') {
                $parameters[] = 'unsigned long long input' . ($slot + 1);
            }
            $offset = $kind === 'b' ? ' + i * L' : '';
            $pointers[] = "const u64* p$k = (const u64*)input$slot$offset;";
        }
        $parameters = implode(",\n    ", $parameters);
        $pointers = implode("\n    ", $pointers);
        $context = "const u64* m = p2;\n    const u64* r2 = p2 + L;\n    u64 inverse = p2[2 * L];";
        $body = match ($operation) {
            'add' => 'photon_add(r, p0, p1);',
            'sub' => 'photon_sub(r, p0, p1);',
            'mul' => 'photon_mul(r, p0, p1);',
            'modadd' => "$context\n    photon_below(p0, m, status);\n    photon_below(p1, m, status);\n    photon_modadd(r, p0, p1, m);",
            'modsub' => "$context\n    photon_below(p0, m, status);\n    photon_below(p1, m, status);\n    photon_modsub(r, p0, p1, m);",
            'modmul' => "$context\n    photon_below(p0, m, status);\n    photon_below(p1, m, status);\n    u64 t[L];\n    photon_mont(t, p0, p1, m, inverse);\n    photon_mont(r, t, r2, m, inverse);",
            'modpow' => "$context\n    photon_below(p0, m, status);\n    photon_modpow(r, p0, p1, m, r2, inverse);",
        };
        $entry = $layout === '' ? 'photon_map' : "photon_map_$layout";
        return <<<CUDA
        typedef unsigned long long u64;
        #define L $limbs

        static __device__ __forceinline__ u64 photon_mac(u64 a, u64 b, u64 c, u64* carry)
        {
            u64 low = a * b;
            u64 high = __umul64hi(a, b);
            low += c;
            high += low < c;
            low += *carry;
            high += low < *carry;
            *carry = high;
            return low;
        }

        // r = a + b mod 2^(64 L); returns the carry.
        static __device__ u64 photon_add(u64* r, const u64* a, const u64* b)
        {
            u64 carry = 0;
            for (int j = 0; j < L; ++j) {
                u64 s = a[j] + b[j];
                u64 first = s < a[j];
                u64 t = s + carry;
                carry = first | (t < s);
                r[j] = t;
            }
            return carry;
        }

        // r = a - b mod 2^(64 L); returns the borrow.
        static __device__ u64 photon_sub(u64* r, const u64* a, const u64* b)
        {
            u64 borrow = 0;
            for (int j = 0; j < L; ++j) {
                u64 d = a[j] - b[j];
                u64 first = a[j] < b[j];
                r[j] = d - borrow;
                borrow = first | (d < borrow);
            }
            return borrow;
        }

        static __device__ void photon_mul(u64* r, const u64* a, const u64* b)
        {
            u64 t[L];
            for (int j = 0; j < L; ++j) t[j] = 0;
            for (int i = 0; i < L; ++i) {
                u64 carry = 0;
                for (int j = 0; i + j < L; ++j) t[i + j] = photon_mac(a[j], b[i], t[i + j], &carry);
            }
            for (int j = 0; j < L; ++j) r[j] = t[j];
        }

        // r = keep ? x : y for a mask of all ones or zeros.
        static __device__ __forceinline__ void photon_select(u64* r, const u64* x, const u64* y, u64 keep)
        {
            for (int j = 0; j < L; ++j) r[j] = (x[j] & keep) | (y[j] & ~keep);
        }

        static __device__ void photon_below(const u64* a, const u64* m, int* status)
        {
            u64 d[L];
            if (!photon_sub(d, a, m)) atomicExch(status, 8);
        }

        static __device__ void photon_modadd(u64* r, const u64* a, const u64* b, const u64* m)
        {
            u64 s[L], d[L];
            u64 carry = photon_add(s, a, b);
            u64 borrow = photon_sub(d, s, m);
            photon_select(r, d, s, (u64)0 - (carry | (borrow ^ 1)));
        }

        static __device__ void photon_modsub(u64* r, const u64* a, const u64* b, const u64* m)
        {
            u64 d[L], e[L];
            u64 borrow = photon_sub(d, a, b);
            photon_add(e, d, m);
            photon_select(r, e, d, (u64)0 - borrow);
        }

        // r = a b / 2^(64 L) mod m with CIOS; r may alias a or b.
        static __device__ void photon_mont(u64* r, const u64* a, const u64* b, const u64* m, u64 inverse)
        {
            u64 t[L + 2];
            for (int j = 0; j < L + 2; ++j) t[j] = 0;
            for (int i = 0; i < L; ++i) {
                u64 carry = 0;
                for (int j = 0; j < L; ++j) t[j] = photon_mac(a[j], b[i], t[j], &carry);
                u64 s = t[L] + carry;
                t[L + 1] = s < carry;
                t[L] = s;
                u64 q = t[0] * inverse;
                carry = 0;
                photon_mac(q, m[0], t[0], &carry);
                for (int j = 1; j < L; ++j) t[j - 1] = photon_mac(q, m[j], t[j], &carry);
                s = t[L] + carry;
                t[L - 1] = s;
                t[L] = t[L + 1] + (s < carry);
            }
            u64 d[L];
            u64 borrow = photon_sub(d, t, m);
            photon_select(r, d, t, (u64)0 - ((t[L] | (borrow ^ 1)) & 1));
        }

        static __device__ __forceinline__ void photon_swap(u64* x, u64* y, u64 swap)
        {
            for (int j = 0; j < L; ++j) {
                u64 delta = (x[j] ^ y[j]) & swap;
                x[j] ^= delta;
                y[j] ^= delta;
            }
        }

        static __device__ void photon_modpow(u64* r, const u64* base, const u64* exponent, const u64* m, const u64* r2, u64 inverse)
        {
            u64 one[L], x0[L], x1[L];
            for (int j = 0; j < L; ++j) one[j] = j == 0;
            photon_mont(x0, one, r2, m, inverse);
            photon_mont(x1, base, r2, m, inverse);
            for (int bit = 64 * L - 1; bit >= 0; --bit) {
                u64 swap = (u64)0 - ((exponent[bit >> 6] >> (bit & 63)) & 1);
                photon_swap(x0, x1, swap);
                photon_mont(x1, x0, x1, m, inverse);
                photon_mont(x0, x0, x0, m, inverse);
                photon_swap(x0, x1, swap);
            }
            photon_mont(r, x0, one, m, inverse);
        }

        extern "C" __global__ void {$entry}(
            $parameters,
            long long* out,
            unsigned long long n,
            int* status)
        {
            unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n / L) return;
            $pointers
            u64 r[L];
            $body
            for (int j = 0; j < L; ++j) out[i * L + j] = (long long)r[j];
        }

        CUDA;
    }

    /** @return list<string> */
    private static function kinds(string $layout): array
    {
        if (preg_match('/^(b|ts)+$/D', $layout) !== 1) {
            throw new \InvalidArgumentException('Invalid multiword layout');
        }
        preg_match_all('/b|ts/', $layout, $matches);
        return array_map(static fn (string $kind): string => $kind[0], $matches[0]);
    }
}
