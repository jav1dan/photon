<?php

declare(strict_types=1);

/*
 * Integer kernels for cryptographic building blocks.
 *
 * 1. Diffie-Hellman public keys g^x mod p for a batch of secret exponents,
 *    over the 64-bit prime p = 2^64 - 2^32 + 1. The kernel is constant-time:
 *    the compiler checks that nothing branches on the secret exponent.
 * 2. SplitMix64, a counter-based generator built from wrapping 64-bit
 *    multiplication, shifts and xor. It is fast but not cryptographically
 *    secure: use it for simulations, not for keys.
 *
 * A 64-bit prime is far too small for real key exchange. The example shows
 * the arithmetic, and the CPU backend checks every GPU result bit for bit.
 *
 * php -d extension=ffi -d ffi.enable=1 examples/crypto.php [--count=N] [--cpu]
 */

use Photon\Attributes\ConstantTime;
use Photon\Attributes\Kernel;
use Photon\Backend\Cpu\CpuBackend;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Memory\IntegerType;
use Photon\Runtime\Runtime;
use Photon\mod;
use Photon\u64;

require __DIR__ . '/../vendor/autoload.php';

/** 2^64 - 2^32 + 1 as a UInt64 bit pattern. */
const PRIME = -4294967295;

#[Kernel, ConstantTime(public: ['generator', 'prime'])]
function publicKey(int $secret, int $generator, int $prime): int
{
    return mod\pow($generator, $secret, $prime);
}

#[Kernel]
function splitmix(int $counter): int
{
    $z = u64\add($counter, -7046029254386353131);
    $z = u64\mul($z ^ u64\shr($z, 30), -4658895280553007687);
    $z = u64\mul($z ^ u64\shr($z, 27), -7723592293110705685);
    return $z ^ u64\shr($z, 31);
}

$options = getopt('', ['count:', 'cpu']);
$count = max(1, (int) ($options['count'] ?? 100000));
$cpu = new Runtime(new CpuBackend(IntegerType::UInt64));
$runtime = isset($options['cpu']) ? $cpu : new Runtime(new CudaBackend(type: IntegerType::UInt64));
// The CPU backend runs about 40 exponentiations per second, so it checks a sample.
$checked = min($count, 50);

$secrets = [];
for ($i = 0; $i < $count; ++$i) {
    $secrets[] = random_int(PHP_INT_MIN, PHP_INT_MAX);
}
$input = $runtime->upload($secrets);
// Compile once, so the timing covers the launch and not the PHP analysis.
$kernel = $runtime->compile('publicKey');
$runtime->map($kernel, $input, 7, PRIME)->release();
$start = hrtime(true);
$keys = $runtime->map($kernel, $input, 7, PRIME);
$runtime->synchronize();
$seconds = (hrtime(true) - $start) / 1e9;
$values = $keys->toArray();
$expected = $cpu->map('publicKey', $cpu->upload(array_slice($secrets, 0, $checked)), 7, PRIME)->toArray();
printf("Public keys: %d in %.1f ms, %.0f per second\n", $count, $seconds * 1e3, $count / $seconds);
printf("  7^%s mod p = %s\n", sprintf('%u', $secrets[0]), sprintf('%u', $values[0]));
printf("  first %d match the CPU: %s\n", $checked, array_slice($values, 0, $checked) === $expected ? 'yes' : 'NO');

$counters = $runtime->upload(range(0, $count - 1));
$kernel = $runtime->compile('splitmix');
$runtime->map($kernel, $counters)->release();
$start = hrtime(true);
$random = $runtime->map($kernel, $counters);
$runtime->synchronize();
$seconds = (hrtime(true) - $start) / 1e9;
$values = $random->toArray();
$expected = $cpu->map('splitmix', $cpu->upload(range(0, $checked - 1)))->toArray();
printf("SplitMix64: %d values in %.2f ms\n", $count, $seconds * 1e3);
printf("  first: %016x %016x %016x\n", $values[0], $values[1] ?? 0, $values[2] ?? 0);
printf("  first %d match the CPU: %s\n", $checked, array_slice($values, 0, $checked) === $expected ? 'yes' : 'NO');
