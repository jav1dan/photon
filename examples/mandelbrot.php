<?php

declare(strict_types=1);

/*
 * Render the Mandelbrot set to a PNG file:
 *
 *     php -d ffi.enable=1 examples/mandelbrot.php
 *     php -d ffi.enable=1 examples/mandelbrot.php --center=-0.7436447860,0.1318252536 --scale=0.00003 --out=valley.png
 *
 * Options: --width, --height, --center=x,y, --scale (width of the view in the
 * complex plane), --float32, --cpu and --out. Without a CUDA device the demo
 * runs on the CPU backend at a smaller default size.
 */

use Photon\Attributes\Kernel;
use Photon\Backend\Cpu\CpuBackend;
use Photon\Backend\Cuda\CudaBackend;
use Photon\Memory\FloatType;
use Photon\Runtime\Reduction;
use Photon\Runtime\Runtime;

require __DIR__ . '/../vendor/autoload.php';

/**
 * Smooth escape time of c = cx + i·cy after at most 1,000 iterations, or -1.0
 * inside the set. Iteration stops changing z once |z|² exceeds 2^16.
 */
#[Kernel]
function mandelbrot(float $cx, float $cy): float
{
    $x = 0.0;
    $y = 0.0;
    $r2 = 0.0;
    $n = 0.0;
    for ($i = 0; $i < 1000; $i++) {
        if ($r2 <= 65536.0) {
            $t = $x * $x - $y * $y + $cx;
            $y = 2.0 * $x * $y + $cy;
            $x = $t;
            $r2 = $x * $x + $y * $y;
            $n += 1.0;
        }
    }
    $smooth = -1.0;
    if ($r2 > 65536.0) {
        $smooth = $n + 1.0 - log(0.5 * log($r2)) / log(2.0);
    }
    return $smooth;
}

#[Kernel]
function inside(float $escape): bool
{
    return $escape < 0.0;
}

function span(float $from, float $to): float
{
    return $to - $from;
}

/**
 * @param array{int, int, int} $from
 * @param array{int, int, int} $to
 */
function blend(array $from, array $to, float $f): string
{
    return pack('C3', ...array_map(static fn (int $p, int $q): int => (int) round($p + ($q - $p) * $f), $from, $to));
}

$options = getopt('', ['width:', 'height:', 'center:', 'scale:', 'out:', 'float32', 'cpu']);
$option = static fn (string $name, string $default): string => is_string($options[$name] ?? null) ? $options[$name] : $default;
$cuda = !isset($options['cpu']) && CudaBackend::isAvailable();
$type = isset($options['float32']) ? FloatType::Float32 : FloatType::Float64;
$width = (int) $option('width', $cuda ? '1600' : '320');
$height = (int) $option('height', $cuda ? '1000' : '200');
[$centerX, $centerY] = array_map(floatval(...), explode(',', $option('center', '-0.75,0')) + [1 => '0']);
$scale = (float) $option('scale', '3.2');
$out = $option('out', 'mandelbrot.png');
if ($width < 1 || $height < 1 || $scale <= 0.0) {
    fwrite(STDERR, "Expected a positive size and scale\n");
    exit(2);
}

$runtime = new Runtime($cuda ? new CudaBackend(type: $type) : new CpuBackend());
$type = $cuda ? $type : FloatType::Float64;
$format = $type === FloatType::Float32 ? 'g' : 'e';
$step = $scale / $width;
$left = $centerX - $scale / 2 + $step / 2;
$top = $centerY + $step * $height / 2 - $step / 2;

// One row of real parts repeats for every row; each imaginary part fills a row.
$start = hrtime(true);
$row = pack("$format*", ...array_map(static fn (int $i): float => $left + $i * $step, range(0, $width - 1)));
$real = $runtime->uploadBinary(str_repeat($row, $height));
$imaginary = $runtime->uploadBinary(implode('', array_map(
    static fn (int $j): string => str_repeat(pack($format, $top - $j * $step), $width),
    range(0, $height - 1),
)));
$kernel = $runtime->compile('mandelbrot');
$compiled = hrtime(true);
$escape = $runtime->map($kernel, $real, $imaginary);
// The count stays on the device: a fused map-reduce sums a bool kernel.
$count = $runtime->mapReduce(Reduction::Sum, 'inside', $escape)->toArray()[0];
$counted = hrtime(true);
$values = unpack("$format*", $escape->toBinary());
$computed = hrtime(true);

// Cyclic palette from deep blue through white and amber to black.
$positions = [0.0, 0.16, 0.42, 0.6425, 0.8575, 1.0];
$colors = [[0, 7, 100], [32, 107, 203], [237, 255, 255], [255, 170, 0], [0, 2, 0], [0, 7, 100]];
$palette = [];
for ($k = 0, $s = 1; $k < 1024; ++$k) {
    $t = $k / 1024;
    while ($positions[$s] < $t) {
        ++$s;
    }
    $palette[] = blend($colors[$s - 1], $colors[$s], ($t - $positions[$s - 1]) / span($positions[$s - 1], $positions[$s]));
}
$pixels = '';
foreach (array_chunk($values ?: [], $width) as $line) {
    $pixels .= "\0";
    foreach ($line as $value) {
        $escaped = is_float($value) && $value >= 0.0;
        $pixels .= $escaped ? $palette[(int) (sqrt($value) * 64) & 1023] : "\0\0\0";
    }
}

$chunk = static fn (string $kind, string $data): string => pack('N', strlen($data)) . $kind . $data . pack('N', crc32($kind . $data));
file_put_contents($out, "\x89PNG\r\n\x1a\n"
    . $chunk('IHDR', pack('NNCCCCC', $width, $height, 8, 2, 0, 0, 0))
    . $chunk('IDAT', (string) gzcompress($pixels, 6))
    . $chunk('IEND', ''));
$written = hrtime(true);

printf(
    "%s, %s: %d×%d pixels, up to 1,000 iterations\n",
    $cuda ? $runtime->getDeviceInfo()->name : 'CPU backend',
    $type->name,
    $width,
    $height,
);
printf(
    "Upload and compile %.1f ms · compute %.1f ms (%.3g Mpixel/s) · download %.1f ms · color and PNG %.1f ms\n",
    ($compiled - $start) / 1e6,
    ($counted - $compiled) / 1e6,
    $width * $height / (($counted - $compiled) / 1e3),
    ($computed - $counted) / 1e6,
    ($written - $computed) / 1e6,
);
printf("Inside the set: %d pixels, area ≈ %.5g\n", $count, $count * $step * $step);
echo "Wrote $out\n";
