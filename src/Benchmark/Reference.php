<?php

declare(strict_types=1);

namespace Photon\Benchmark;

use Photon\Exception\PhotonException;

final class Reference
{
    public function measure(string $mode, string $case, int $size, int $repeats): Statistics
    {
        $root = dirname(__DIR__, 2);
        $command = ["$root/build/photon_reference"];
        $php = $mode === 'php' || $mode === 'jit';
        if ($php) {
            $command = [PHP_BINARY, '-n', '-d', 'memory_limit=' . ini_get('memory_limit')];
            if ($mode === 'jit') {
                if (PHP_VERSION_ID < 80500) {
                    array_push($command, '-d', 'zend_extension=opcache');
                }
                array_push($command, '-d', 'opcache.enable_cli=1', '-d', 'opcache.jit=tracing', '-d', 'opcache.jit_buffer_size=64M');
            }
            $command[] = "$root/benchmarks/php.php";
        } elseif (!is_executable($command[0])) {
            throw new PhotonException('Build with -DPHOTON_BENCHMARKS=ON first');
        }
        array_push($command, $mode, $case, (string) $size, (string) $repeats);
        $process = proc_open($command, [1 => ['pipe', 'w']], $pipes);
        if (!is_resource($process)) {
            throw new PhotonException("Cannot start $mode");
        }
        $lines = [];
        while (($line = fgets($pipes[1])) !== false) {
            $lines[] = $line;
        }
        fclose($pipes[1]);
        if (proc_close($process) !== 0 || count($lines) !== $repeats) {
            throw new PhotonException("Benchmark failed for $mode/$case");
        }
        $stats = new Statistics();
        foreach ($lines as $index => $line) {
            $row = json_decode($line, true);
            if (!is_array($row) || !isset($row['total'])) {
                throw new PhotonException("Missing measurement from $mode");
            }
            if (!$php && $index === 0) {
                $period = $row['period'] ?? null;
                $function = 'Photon\\Benchmarks\\' . $case;
                if (!is_array($period) || count($period) !== 250 || !is_callable($function)) {
                    throw new PhotonException('Missing native validation data');
                }
                $bytes = '';
                foreach ($period as $value) {
                    if (!is_float($value) && !is_int($value)) {
                        throw new PhotonException('Invalid native result');
                    }
                    $bytes .= pack('e', $value);
                }
                (new Inputs(250))->validate($bytes, $function);
                unset($row['period']);
            }
            $values = [];
            foreach ($row as $key => $value) {
                if (!is_string($key) || !(is_int($value) || is_float($value))) {
                    throw new PhotonException("Invalid measurement from $mode");
                }
                $values[$key] = $value;
            }
            $stats->record($values);
        }
        return $stats;
    }
}
