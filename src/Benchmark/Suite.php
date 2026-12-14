<?php

declare(strict_types=1);

namespace Photon\Benchmark;

use Photon\Backend\Cuda\NativeBridge;
use Photon\Exception\PhotonException;
use Photon\Memory\FloatType;

final class Suite
{
    private const CASES = ['add', 'multiply', 'norm', 'polynomial', 'trig', 'iterate'];
    private const SIZES = [1000, 10000, 100000, 1000000, 10000000];

    /** @param list<string> $options */
    public function run(array $options): string
    {
        $cases = self::CASES;
        $sizes = self::SIZES;
        $cpu = false;
        $compare = false;
        $repeats = 10;
        foreach ($options as $option) {
            if ($option === '--cpu') {
                $cpu = true;
            } elseif ($option === '--compare-precision') {
                $compare = true;
            } elseif (str_starts_with($option, '--case=') && in_array(substr($option, 7), self::CASES, true)) {
                $cases = [substr($option, 7)];
            } elseif (preg_match('/^--size=(10{3,8})$/D', $option, $match)) {
                $sizes = [(int) $match[1]];
            } elseif (preg_match('/^--repeat=([3-9]|[1-9][0-9]|100)$/D', $option, $match)) {
                $repeats = (int) $match[1];
            } else {
                throw new PhotonException("Invalid benchmark option $option");
            }
        }
        if ($compare && $cpu) {
            throw new PhotonException('--compare-precision requires CUDA');
        }
        require_once dirname(__DIR__, 2) . '/benchmarks/kernels.php';
        $bridge = $cpu ? null : new NativeBridge(0);
        $device = $bridge?->info();
        $cpuInfo = (string) @file_get_contents('/proc/cpuinfo');
        preg_match('/^model name\s*:\s*(.+)$/m', $cpuInfo, $model);
        $report = [
            'cpu' => $model[1] ?? null, 'os' => php_uname('s') . ' ' . php_uname('r'),
            'php' => PHP_VERSION, 'device' => $device, 'nvrtc' => $bridge?->nvrtcVersion(),
            'repetitions' => $repeats, 'time_unit' => 'ms', 'results' => [],
        ];
        foreach ($sizes as $size) {
            $this->checkMemory($size, $bridge?->freeMemory());
        }
        $modes = ['php', 'jit', 'cpp', 'parallel'];
        if (!$cpu) {
            array_push($modes, 'cuda', 'photon');
        }
        if ($compare) {
            $modes[] = 'photon_f32';
        }
        foreach ($cases as $case) {
            $function = 'Photon\\Benchmarks\\' . $case;
            if (!$cpu) {
                $report['compilation'][$case] = (new Compilation())->measure($function, $repeats)->summary();
            }
            foreach ($sizes as $size) {
                $baseline = null;
                foreach ($modes as $mode) {
                    $type = $mode === 'photon_f32' ? FloatType::Float32 : FloatType::Float64;
                    $stats = match ($mode) {
                        'photon', 'photon_f32' => (new Execution($type))->measure($function, $size, $repeats),
                        default => (new Reference())->measure($mode, $case, $size, $repeats),
                    };
                    $row = $stats->summary();
                    $ms = $row['total']['median'];
                    if ($ms <= 0) {
                        throw new PhotonException('Timer resolution insufficient');
                    }
                    $baseline ??= $ms;
                    $report['results'][$case][$size][$mode] = $row + [
                        'elements_per_second' => 1000 * $size / $ms,
                        'speedup_vs_php' => $baseline / $ms,
                        'payload_bytes' => 3 * $type->bytes($size),
                    ];
                    if ($mode === 'photon' && $ms < $baseline) {
                        $report['first_faster_size'][$case] ??= $size;
                    }
                }
            }
        }
        return json_encode($report, JSON_PRETTY_PRINT | JSON_THROW_ON_ERROR);
    }

    private function checkMemory(int $size, ?int $vram): void
    {
        $limit = ini_parse_quantity((string) ini_get('memory_limit'));
        $required = 40 * $size + 67108864;
        if ($limit >= 0 && $limit < $required) {
            throw new PhotonException("Insufficient PHP memory_limit for $size elements, need $required bytes");
        }
        if ($size === 100000000) {
            $info = (string) @file_get_contents('/proc/meminfo');
            $maximum = trim((string) @file_get_contents('/sys/fs/cgroup/memory.max'));
            $current = (int) @file_get_contents('/sys/fs/cgroup/memory.current');
            if ((is_numeric($maximum) && (int) $maximum - $current < $required)
                || !preg_match('/MemAvailable:\s+(\d+)/', $info, $match) || (int) $match[1] * 1024 < $required
                || ($vram !== null && $vram < 32 * $size)) {
                throw new PhotonException('Insufficient memory for 100M elements');
            }
        }
    }
}
