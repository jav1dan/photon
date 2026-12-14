<?php

declare(strict_types=1);

namespace Photon\Benchmark;

use Photon\Backend\Cuda\NativeBridge;
use Photon\Cache\KernelCache;
use Photon\Compiler\Frontend;
use Photon\Compiler\Lowering\Compiler;
use Photon\Compiler\Timings;
use Photon\Exception\PhotonException;
use Photon\Runtime\KernelDefinition;

final class Compilation
{
    public function measure(string $function, int $repeats): Statistics
    {
        $dir = '/tmp/photon-' . bin2hex(random_bytes(16));
        if (!mkdir($dir, 0700)) {
            throw new PhotonException('Cannot create isolated compilation cache');
        }
        $cache = new KernelCache($dir);
        $stats = new Statistics();
        try {
            for ($i = -1; $i < $repeats; ++$i) {
                $cache->clear();
                $trace = new Timings();
                $bridge = new NativeBridge(0, cache: $cache, timings: $trace);
                $compiler = new Compiler(new Frontend(timings: $trace));
                $start = hrtime(true);
                $kernel = new KernelDefinition($function, $compiler);
                $trace->end('ir');
                $bridge->load($kernel);
                $cold = (hrtime(true) - $start) / 1e6;
                $start = hrtime(true);
                $bridge->load(new KernelDefinition($function));
                $warm = (hrtime(true) - $start) / 1e6;
                unset($bridge);
                $reader = new NativeBridge(0, cache: new KernelCache($dir));
                $start = hrtime(true);
                $reader->load(new KernelDefinition($function));
                $disk = (hrtime(true) - $start) / 1e6;
                unset($reader);
                if ($i >= 0) {
                    $stats->record($trace->take() + compact('cold', 'warm', 'disk'));
                }
            }
        } finally {
            $cache->clear();
            unlink("$dir/.photon.lock");
            rmdir($dir);
        }
        return $stats;
    }
}
