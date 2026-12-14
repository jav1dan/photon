<?php

declare(strict_types=1);

namespace Photon\Compiler;

/** @internal Optional per-compilation phase measurements in milliseconds. */
final class Timings
{
    /** @var array<string, float> */
    private array $milliseconds = [];
    private float $start;

    /** @return array<string, float> */
    public function take(): array
    {
        $values = $this->milliseconds;
        $this->milliseconds = [];
        return $values;
    }

    public function begin(): void
    {
        $this->start = hrtime(true);
    }

    public function end(string $phase): void
    {
        $now = hrtime(true);
        $this->milliseconds[$phase] = ($now - $this->start) / 1e6;
        $this->start = $now;
    }
}
