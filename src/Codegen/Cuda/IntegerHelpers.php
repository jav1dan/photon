<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

/**
 * CUDA device functions for integer operators and the intrinsics in
 * src/functions.php. Each matches the PHP function bit for bit. Errors set
 * the status word: 1 division by zero, 2 modulo by zero, 3 negative shift,
 * 4 intdiv(PHP_INT_MIN, -1).
 */
final class IntegerHelpers
{
    /** Intrinsic or operator => helper names it needs, in dependency order. */
    private const DEPENDENCIES = [
        'mod_add' => ['mod_sum', 'mod_reduce', 'mod_add'],
        'mod_sub' => ['mod_sum', 'mod_reduce', 'mod_sub'],
        'mod_mul' => ['mod_sum', 'mod_reduce', 'mod_times', 'mod_mul'],
        'mod_pow' => ['mod_sum', 'mod_reduce', 'mod_times', 'mod_pow'],
    ];

    /** Helpers that take the status word as their last argument. */
    public const STATUS = ['shl', 'shr', 'mod', 'intdiv', 'u64_shr', 'mod_add', 'mod_sub', 'mod_mul', 'mod_pow'];

    private const LL = 'static __device__ __forceinline__ long long';
    private const ULL = 'static __device__ __forceinline__ unsigned long long';

    /** @return list<string> */
    public static function dependencies(string $name): array
    {
        return self::DEPENDENCIES[$name] ?? [$name];
    }

    public static function code(string $name): string
    {
        $ll = self::LL;
        $ull = self::ULL;
        $pair = '(long long a, long long b)';
        return match ($name) {
            'shl' => "$ll photon_shl(long long a, long long b, int* status)\n{\n"
                . "    if (b < 0) { atomicExch(status, 3); return 0; }\n"
                . "    return b >= 64 ? 0LL : (long long)((unsigned long long)a << b);\n}\n",
            'shr' => "$ll photon_shr(long long a, long long b, int* status)\n{\n"
                . "    if (b < 0) { atomicExch(status, 3); return 0; }\n"
                . "    return b >= 64 ? (a < 0 ? -1LL : 0LL) : a >> b;\n}\n",
            'mod' => "$ll photon_mod(long long a, long long b, int* status)\n{\n"
                . "    if (b == 0) { atomicExch(status, 2); return 0; }\n"
                . "    return b == -1 ? 0LL : a % b;\n}\n",
            'intdiv' => "$ll photon_intdiv(long long a, long long b, int* status)\n{\n"
                . "    if (b == 0) { atomicExch(status, 1); return 0; }\n"
                . "    if (b == -1 && a == (-9223372036854775807LL - 1)) { atomicExch(status, 4); return 0; }\n"
                . "    return a / b;\n}\n",
            'u8_add' => "$ll photon_u8_add$pair\n{\n    return (long long)(unsigned char)((unsigned int)a + (unsigned int)b);\n}\n",
            'u8_sub' => "$ll photon_u8_sub$pair\n{\n    return (long long)(unsigned char)((unsigned int)a - (unsigned int)b);\n}\n",
            'u8_mul' => "$ll photon_u8_mul$pair\n{\n    return (long long)(unsigned char)((unsigned int)a * (unsigned int)b);\n}\n",
            'u8_rotl' => "$ll photon_u8_rotl(long long x, long long n)\n{\n"
                . "    unsigned int v = (unsigned int)x & 0xFFu, k = (unsigned int)n & 7u;\n"
                . "    return (long long)(((v << k) | (v >> (8u - k))) & 0xFFu);\n}\n",
            'u8_rotr' => "$ll photon_u8_rotr(long long x, long long n)\n{\n"
                . "    unsigned int v = (unsigned int)x & 0xFFu, k = (8u - ((unsigned int)n & 7u)) & 7u;\n"
                . "    return (long long)(((v << k) | (v >> (8u - k))) & 0xFFu);\n}\n",
            'u32_add' => "$ll photon_u32_add$pair\n{\n    return (long long)((unsigned int)a + (unsigned int)b);\n}\n",
            'u32_sub' => "$ll photon_u32_sub$pair\n{\n    return (long long)((unsigned int)a - (unsigned int)b);\n}\n",
            'u32_mul' => "$ll photon_u32_mul$pair\n{\n    return (long long)((unsigned int)a * (unsigned int)b);\n}\n",
            'u32_mulhi' => "$ll photon_u32_mulhi$pair\n{\n    return (long long)__umulhi((unsigned int)a, (unsigned int)b);\n}\n",
            'u32_rotl' => "$ll photon_u32_rotl(long long x, long long n)\n{\n"
                . "    return (long long)__funnelshift_l((unsigned int)x, (unsigned int)x, (unsigned int)n);\n}\n",
            'u32_rotr' => "$ll photon_u32_rotr(long long x, long long n)\n{\n"
                . "    return (long long)__funnelshift_r((unsigned int)x, (unsigned int)x, (unsigned int)n);\n}\n",
            'u64_add' => "$ll photon_u64_add$pair\n{\n    return (long long)((unsigned long long)a + (unsigned long long)b);\n}\n",
            'u64_sub' => "$ll photon_u64_sub$pair\n{\n    return (long long)((unsigned long long)a - (unsigned long long)b);\n}\n",
            'u64_mul' => "$ll photon_u64_mul$pair\n{\n    return (long long)((unsigned long long)a * (unsigned long long)b);\n}\n",
            'u64_mulhi' => "$ll photon_u64_mulhi$pair\n{\n"
                . "    return (long long)__umul64hi((unsigned long long)a, (unsigned long long)b);\n}\n",
            'u64_shr' => "$ll photon_u64_shr(long long x, long long n, int* status)\n{\n"
                . "    if (n < 0) { atomicExch(status, 3); return 0; }\n"
                . "    return n >= 64 ? 0LL : (long long)((unsigned long long)x >> n);\n}\n",
            'u64_rotl' => "$ll photon_u64_rotl(long long x, long long n)\n{\n"
                . "    unsigned long long v = (unsigned long long)x;\n    unsigned int k = (unsigned int)n & 63u;\n"
                . "    return (long long)((v << k) | (v >> ((64u - k) & 63u)));\n}\n",
            'u64_rotr' => "$ll photon_u64_rotr(long long x, long long n)\n{\n"
                . "    unsigned long long v = (unsigned long long)x;\n    unsigned int k = (unsigned int)n & 63u;\n"
                . "    return (long long)((v >> k) | (v << ((64u - k) & 63u)));\n}\n",
            'u64_lt' => "static __device__ __forceinline__ bool photon_u64_lt$pair\n{\n"
                . "    return (unsigned long long)a < (unsigned long long)b;\n}\n",
            'ct_select' => "$ll photon_ct_select(bool c, long long a, long long b)\n{\n"
                . "    // A mask instead of a branch.\n"
                . "    return b ^ ((a ^ b) & -(long long)c);\n}\n",
            // Fixed operation sequences, as in src/functions.php. Masks select
            // between results instead of branches.
            'mod_sum' => "$ull photon_mod_sum(unsigned long long a, unsigned long long b, unsigned long long m)\n{\n"
                . "    unsigned long long gap = m - b;\n"
                . "    unsigned long long mask = 0ULL - (unsigned long long)(a >= gap);\n"
                . "    return ((a - gap) & mask) | ((a + b) & ~mask);\n}\n",
            'mod_reduce' => "$ull photon_mod_reduce(unsigned long long a, unsigned long long m)\n{\n"
                . "    unsigned long long r = 0;\n"
                . "    #pragma unroll 1\n"
                . "    for (int bit = 63; bit >= 0; --bit) {\n"
                . "        r = photon_mod_sum(r, r, m);\n"
                . "        r = photon_mod_sum(r, (a >> bit) & 1ULL, m);\n"
                . "    }\n    return r;\n}\n",
            // a below m, any b.
            'mod_times' => "$ull photon_mod_times(unsigned long long a, unsigned long long b, unsigned long long m)\n{\n"
                . "    unsigned long long r = 0;\n"
                . "    #pragma unroll 1\n"
                . "    for (int bit = 63; bit >= 0; --bit) {\n"
                . "        r = photon_mod_sum(r, r, m);\n"
                . "        unsigned long long mask = 0ULL - ((b >> bit) & 1ULL);\n"
                . "        r = (photon_mod_sum(r, a, m) & mask) | (r & ~mask);\n"
                . "    }\n    return r;\n}\n",
            'mod_add' => "$ll photon_mod_add(long long a, long long b, long long m, int* status)\n{\n"
                . "    if (m == 0) { atomicExch(status, 2); return 0; }\n"
                . "    unsigned long long u = (unsigned long long)m;\n"
                . "    return (long long)photon_mod_sum(photon_mod_reduce(a, u), photon_mod_reduce(b, u), u);\n}\n",
            'mod_sub' => "$ll photon_mod_sub(long long a, long long b, long long m, int* status)\n{\n"
                . "    if (m == 0) { atomicExch(status, 2); return 0; }\n"
                . "    unsigned long long u = (unsigned long long)m;\n"
                . "    unsigned long long y = photon_mod_reduce(b, u);\n"
                . "    return (long long)photon_mod_sum(photon_mod_reduce(a, u), photon_mod_reduce(u - y, u), u);\n}\n",
            'mod_mul' => "$ll photon_mod_mul(long long a, long long b, long long m, int* status)\n{\n"
                . "    if (m == 0) { atomicExch(status, 2); return 0; }\n"
                . "    unsigned long long u = (unsigned long long)m;\n"
                . "    return (long long)photon_mod_times(photon_mod_reduce(a, u), b, u);\n}\n",
            'mod_pow' => "$ll photon_mod_pow(long long base, long long e, long long m, int* status)\n{\n"
                . "    if (m == 0) { atomicExch(status, 2); return 0; }\n"
                . "    unsigned long long u = (unsigned long long)m;\n"
                . "    unsigned long long b = photon_mod_reduce(base, u), r = photon_mod_reduce(1, u);\n"
                . "    #pragma unroll 1\n"
                . "    for (int bit = 63; bit >= 0; --bit) {\n"
                . "        r = photon_mod_times(r, r, u);\n"
                . "        unsigned long long mask = 0ULL - (((unsigned long long)e >> bit) & 1ULL);\n"
                . "        r = (photon_mod_times(r, b, u) & mask) | (r & ~mask);\n"
                . "    }\n    return (long long)r;\n}\n",
            default => throw new \LogicException("Unknown integer helper $name"),
        };
    }
}
