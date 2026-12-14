<?php

declare(strict_types=1);

namespace Photon\Benchmark;

use Photon\Backend\Cuda\CudaBackend;
use Photon\Memory\FloatType;
use Photon\Runtime\Runtime;

final class Execution
{
    public function __construct(private readonly FloatType $type = FloatType::Float64)
    {
    }

    /** @param callable-string $function */
    public function measure(string $function, int $size, int $repeats): Statistics
    {
        $backend = new CudaBackend(type: $this->type);
        $runtime = new Runtime($backend);
        $kernel = $runtime->compile($function);
        $data = new Inputs($size, $this->type);
        $stats = new Statistics();
        for ($i = -1; $i < $repeats; ++$i) {
            memory_reset_peak_usage();
            $start = hrtime(true);
            $x = $runtime->uploadBinary($data->x);
            $y = $runtime->uploadBinary($data->y);
            $ready = hrtime(true);
            $out = $runtime->map($kernel, $x, $y);
            $done = hrtime(true);
            $bytes = $out->toBinary();
            $end = hrtime(true);
            $peak = memory_get_peak_usage(true);
            $data->validate($bytes, $function);
            unset($bytes, $out);
            $device = $backend->profileMilliseconds($kernel, $x, $y);
            unset($x, $y);
            if ($i >= 0) {
                $stats->record([
                    'upload' => ($ready - $start) / 1e6,
                    'resident' => ($done - $ready) / 1e6,
                    'download' => ($end - $done) / 1e6,
                    'total' => ($end - $start) / 1e6,
                    'kernel' => $device,
                    'peak_bytes' => $peak,
                ]);
            }
        }
        return $stats;
    }
}
