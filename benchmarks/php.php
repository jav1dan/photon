<?php

declare(strict_types=1);

use Photon\Benchmark\Inputs;

require dirname(__DIR__) . '/src/Exception/PhotonException.php';
require dirname(__DIR__) . '/src/Exception/BufferException.php';
require dirname(__DIR__) . '/src/Memory/BufferLayout.php';
require dirname(__DIR__) . '/src/Memory/FloatType.php';
require dirname(__DIR__) . '/src/Benchmark/Inputs.php';
require __DIR__ . '/kernels.php';

if (!isset($argv) || count($argv) !== 5) {
    exit(1);
}
[, $mode, $name, $size, $repeats] = $argv;
$status = function_exists('opcache_get_status') ? opcache_get_status(false) : false;
$config = $status['jit'] ?? null;
$jit = is_array($config) && ($config['on'] ?? false);
if ($jit !== ($mode === 'jit')) {
    fwrite(STDERR, "Requested JIT state unavailable\n");
    exit(1);
}
$function = 'Photon\\Benchmarks\\' . $name;
if (!is_callable($function)) {
    exit(1);
}
$data = new Inputs((int) $size);
for ($r = -1; $r < (int) $repeats; ++$r) {
    $start = hrtime(true);
    $output = '';
    for ($offset = 0; $offset < strlen($data->x); $offset += 65536) {
        $x = unpack('e*', substr($data->x, $offset, 65536));
        $y = unpack('e*', substr($data->y, $offset, 65536));
        if ($x === false || $y === false) {
            throw new RuntimeException('Invalid input block');
        }
        $values = [];
        foreach ($x as $i => $value) {
            $values[] = $function($value, $y[$i]);
        }
        $output .= pack('e*', ...$values);
    }
    $elapsed = (hrtime(true) - $start) / 1e6;
    $data->validate($output, $function);
    if ($r >= 0) {
        echo json_encode(['total' => $elapsed, 'peak_bytes' => memory_get_peak_usage(true)], JSON_THROW_ON_ERROR), "\n";
    }
    unset($output);
}
