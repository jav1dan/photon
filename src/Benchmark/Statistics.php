<?php

declare(strict_types=1);

namespace Photon\Benchmark;

use Photon\Exception\PhotonException;

final class Statistics
{
    /** @var array<string, non-empty-list<float>> */
    private array $samples = [];

    /** @param array<string, float|int> $row */
    public function record(array $row): void
    {
        foreach ($row as $key => $value) {
            if (!is_finite($value) || $value < 0) {
                throw new PhotonException("Invalid measurement for $key");
            }
            $this->samples[$key][] = (float) $value;
        }
    }

    /** @return array<string, array{median: float, p95: float}> */
    public function summary(): array
    {
        $result = [];
        foreach ($this->samples as $key => $values) {
            sort($values, SORT_NUMERIC);
            $n = count($values);
            $result[$key] = [
                'median' => ($values[intdiv($n - 1, 2)] + $values[intdiv($n, 2)]) / 2,
                'p95' => $values[(int) ceil(0.95 * $n) - 1],
            ];
        }
        return $result;
    }
}
