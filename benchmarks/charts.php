<?php

declare(strict_types=1);

/*
 * Render the README benchmark charts from a `bin/photon benchmark` JSON file:
 *
 *     php benchmarks/charts.php docs/benchmarks/rtx3060-0.2.0.json docs/images
 *
 * Each chart has a light and a dark file. The README selects one with a
 * <picture> element, which GitHub matches to the viewer's theme. The README
 * tables below each chart carry the exact values.
 */

const FONT = '-apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Helvetica, Arial, sans-serif';
// Categorical slots in fixed order, light then dark, validated on the GitHub surfaces.
const SERIES = [
    ['#257de0', '#338ced'],
    ['#f47230', '#e76624'],
    ['#00b894', '#00a888'],
    ['#f2a600', '#d28e05'],
    ['#ee7fac', '#e24d8b'],
    ['#008a17', '#0aac23'],
];
const MODES = [
    'php' => 'PHP',
    'jit' => 'PHP JIT',
    'cpp' => 'C++',
    'parallel' => 'OpenMP (4)',
    'cuda' => 'Handwritten CUDA',
    'photon' => 'PHoton',
];

/** Median end-to-end times of one benchmark sweep. */
final readonly class Sweep
{
    /**
     * @param array<string, array<int, array<string, float>>> $times Workload, size and mode to milliseconds.
     */
    private function __construct(public array $times, public string $hardware)
    {
    }

    public static function load(string $path): self
    {
        $report = json_decode((string) file_get_contents($path), true, flags: JSON_THROW_ON_ERROR);
        if (!is_array($report) || !is_array($report['results'] ?? null) || !is_array($report['device'] ?? null)) {
            throw new UnexpectedValueException("$path is not a benchmark report");
        }
        $times = [];
        foreach ($report['results'] as $workload => $sizes) {
            foreach (is_array($sizes) ? $sizes : [] as $size => $modes) {
                foreach (is_array($modes) ? $modes : [] as $mode => $row) {
                    $median = is_array($row) && is_array($row['total'] ?? null) ? $row['total']['median'] ?? null : null;
                    if (!is_float($median) && !is_int($median)) {
                        throw new UnexpectedValueException("Missing median for $workload, $size, $mode");
                    }
                    $times[(string) $workload][(int) $size][(string) $mode] = (float) $median;
                }
            }
        }
        $text = static fn (mixed $value): string => is_string($value) ? $value : '';
        $cpu = (string) preg_replace(['/^\d+th Gen /', '/\((R|TM)\)/'], '', $text($report['cpu'] ?? ''));
        return new self($times, sprintf('%s · %s · PHP %s', $text($report['device']['name'] ?? ''), $cpu, $text($report['php'] ?? '')));
    }

    public function time(string $workload, int $size, string $mode): float
    {
        return $this->times[$workload][$size][$mode] ?? throw new UnexpectedValueException("Missing $mode for $workload, $size");
    }

    public function speedup(string $workload, int $size): float
    {
        return $this->time($workload, $size, 'php') / $this->time($workload, $size, 'photon');
    }

    /** @return list<string> */
    public function workloads(): array
    {
        return array_map(strval(...), array_keys($this->times));
    }

    /** @return list<int> */
    public function sizes(): array
    {
        $first = array_key_first($this->times);
        return $first === null ? [] : array_keys($this->times[$first]);
    }
}

function style(bool $dark): string
{
    $series = '';
    foreach (SERIES as $slot => $colors) {
        $series .= sprintf(' --s%d: %s;', $slot + 1, $colors[(int) $dark]);
    }
    $roles = $dark
        ? '--text: #f0f6fc; --muted: #9198a1; --grid: #3d444d; --axis: #656c76; --neutral: #6e7681; --surface: #0d1117;'
        : '--text: #1f2328; --muted: #59636e; --grid: #d1d9e0; --axis: #818b98; --neutral: #8c959f; --surface: #ffffff;';
    $font = FONT;
    return <<<CSS
    <style>
      svg { $roles$series }
      text { font-family: $font; fill: var(--muted); font-size: 12px; }
      .title { fill: var(--text); font-size: 16px; font-weight: 600; }
      .label { fill: var(--text); }
      .grid { stroke: var(--grid); stroke-width: 1; }
      .axis { stroke: var(--axis); stroke-width: 1; }
    </style>
    CSS;
}

function document(bool $dark, int $width, int $height, string $title, string $description, string $body): string
{
    $style = style($dark);
    $title = htmlspecialchars($title);
    $description = htmlspecialchars($description);
    return <<<SVG
    <svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height" role="img" aria-labelledby="title desc">
    <title id="title">$title</title>
    <desc id="desc">$description</desc>
    $style
    $body
    </svg>

    SVG;
}

function label(float $x, float $y, string $value, string $class = '', string $anchor = 'start', string $extra = ''): string
{
    $class = $class === '' ? '' : " class=\"$class\"";
    return sprintf('<text x="%.1f" y="%.1f" text-anchor="%s"%s%s>%s</text>', $x, $y, $anchor, $class, $extra, htmlspecialchars($value));
}

function heading(string $title, string $subtitle): string
{
    return label(0, 18, $title, 'title') . "\n" . label(0, 38, $subtitle) . "\n";
}

/** @param list<string> $names */
function legend(float $x, float $y, array $names, bool $line): string
{
    $out = '';
    foreach ($names as $slot => $name) {
        $color = 'var(--s' . ($slot + 1) . ')';
        $out .= $line
            ? sprintf(
                '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="2"/><circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>',
                $x,
                $y - 4,
                $x + 16,
                $y - 4,
                $color,
                $x + 8,
                $y - 4,
                $color,
            )
            : sprintf('<rect x="%.1f" y="%.1f" width="12" height="12" rx="2" fill="%s"/>', $x, $y - 10, $color);
        $out .= label($x + 22, $y, $name, 'label') . "\n";
        $x += 22 + strlen($name) * 7 + 18;
    }
    return $out;
}

function size(int $size): string
{
    return match (true) {
        $size >= 1_000_000 => intdiv($size, 1_000_000) . 'M',
        $size >= 1_000 => intdiv($size, 1_000) . 'K',
        default => (string) $size,
    };
}

function number(float $value): string
{
    return sprintf($value >= 100 ? '%.0f' : ($value >= 10 ? '%.1f' : '%.2f'), $value);
}

/** Speedup over plain PHP by input size, one line per workload. */
function speedup(Sweep $sweep, bool $dark): string
{
    $workloads = $sweep->workloads();
    $sizes = $sweep->sizes();
    [$width, $height] = [760, 400];
    [$left, $right, $top, $bottom] = [56, 24, 92, 352];
    [$low, $high] = [1.0, 100.0];
    $x = static fn (int $i): float => $left + $i * ($width - $left - $right) / max(1, count($sizes) - 1);
    $y = static fn (float $v): float => $bottom - (log10($v) - log10($low)) / (log10($high) - log10($low)) * ($bottom - $top);
    $body = heading('Speedup over plain PHP', "Median end-to-end time, transfers included, Float64 · $sweep->hardware");
    $body .= legend(0, 66, $workloads, true);
    foreach ([1, 2, 5, 10, 20, 50, 100] as $tick) {
        $body .= sprintf('<line class="grid" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>', $left, $width - $right, $y($tick), $y($tick));
        $body .= label($left - 8, $y($tick) + 4, $tick . '×', '', 'end') . "\n";
    }
    $body .= sprintf('<line class="axis" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>', $left, $width - $right, $y(1), $y(1));
    foreach ($sizes as $i => $size) {
        $body .= label($x($i), $bottom + 20, size($size), '', 'middle') . "\n";
    }
    $body .= label(($left + $width - $right) / 2, $bottom + 42, 'Elements per input buffer (log scale)', '', 'middle') . "\n";
    foreach ($workloads as $slot => $workload) {
        $points = [];
        foreach ($sizes as $i => $size) {
            $points[] = sprintf('%.1f,%.1f', $x($i), $y($sweep->speedup($workload, $size)));
        }
        $color = 'var(--s' . ($slot + 1) . ')';
        $body .= sprintf('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round"/>', implode(' ', $points), $color);
        foreach ($points as $point) {
            [$px, $py] = explode(',', $point);
            $body .= sprintf('<circle cx="%s" cy="%s" r="4" fill="%s" stroke="var(--surface)" stroke-width="2"/>', $px, $py, $color);
        }
        $body .= "\n";
    }
    return document(
        $dark,
        $width,
        $height,
        'Speedup of PHoton over plain PHP',
        'Line chart of the median speedup for six workloads at five input sizes. The table below the chart lists every value.',
        $body,
    );
}

/** Median time for one million elements, one panel per workload. */
function million(Sweep $sweep, bool $dark): string
{
    [$width, $columns, $rowHeight, $gap] = [760, 2, 22, 28];
    $panelWidth = ($width - $gap) / $columns;
    [$labelWidth, $valueWidth] = [112, 40];
    [$low, $high] = [0.1, 1000.0];
    $panelHeight = 24 + count(MODES) * $rowHeight + 22;
    $top = 64;
    $workloads = $sweep->workloads();
    $height = (int) ($top + ceil(count($workloads) / $columns) * ($panelHeight + 16) + 4);
    $body = heading('Time for one million elements', "Median end-to-end time in ms, log scale · lower is faster · $sweep->hardware");
    foreach ($workloads as $index => $workload) {
        $ox = ($index % $columns) * ($panelWidth + $gap);
        $oy = $top + intdiv($index, $columns) * ($panelHeight + 16);
        $plotLeft = $ox + $labelWidth;
        $plotRight = $ox + $panelWidth - $valueWidth;
        $x = static fn (float $v): float => $plotLeft + (log10($v) - log10($low)) / (log10($high) - log10($low)) * ($plotRight - $plotLeft);
        $body .= label($ox, $oy + 14, $workload, 'label', 'start', ' font-weight="600"') . "\n";
        $rowsTop = $oy + 24;
        $rowsBottom = $rowsTop + count(MODES) * $rowHeight;
        foreach ([0.1, 1, 10, 100, 1000] as $tick) {
            $body .= sprintf('<line class="grid" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>', $x($tick), $x($tick), $rowsTop, $rowsBottom);
            $body .= label($x($tick), $rowsBottom + 14, (string) $tick, '', 'middle') . "\n";
        }
        $row = 0;
        foreach (MODES as $mode => $name) {
            $cy = $rowsTop + $row++ * $rowHeight + $rowHeight / 2;
            $value = $sweep->time($workload, 1_000_000, $mode);
            $ours = $mode === 'photon';
            $body .= label($ox, $cy + 4, $name, $ours ? 'label' : '', 'start', $ours ? ' font-weight="600"' : '');
            $body .= sprintf('<line class="grid" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke-dasharray="2 3"/>', $plotLeft, $x($value), $cy, $cy);
            $body .= sprintf(
                '<circle cx="%.1f" cy="%.1f" r="5" fill="%s" stroke="var(--surface)" stroke-width="2"/>',
                $x($value),
                $cy,
                $ours ? 'var(--s1)' : 'var(--neutral)',
            );
            $body .= label($x($value) + 10, $cy + 4, number($value), $ours ? 'label' : '') . "\n";
        }
    }
    return document(
        $dark,
        $width,
        $height,
        'Median time for one million elements',
        'Dot plots of the median time of six implementations for six workloads on a log scale. PHoton is highlighted.'
            . ' The table below the chart lists every value.',
        $body,
    );
}

/** Float64 and Float32 PHoton times for one million elements. */
function precision(Sweep $sweep, bool $dark): string
{
    $workloads = array_values(array_filter(
        $sweep->workloads(),
        static fn (string $w): bool => isset($sweep->times[$w][1_000_000]['photon_f32']),
    ));
    [$width, $height] = [760, 330];
    [$left, $right, $top, $bottom] = [48, 8, 96, 290];
    $high = 8.0;
    $y = static fn (float $v): float => $bottom - $v / $high * ($bottom - $top);
    $group = ($width - $left - $right) / max(1, count($workloads));
    $bar = 28;
    $body = heading(
        'Float32 and Float64 on the GPU',
        "PHoton median time for one million elements in ms · labels: Float32 speedup · $sweep->hardware",
    );
    $body .= legend(0, 66, ['Float64', 'Float32'], false);
    foreach ([0, 2, 4, 6, 8] as $tick) {
        $body .= sprintf('<line class="%s" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>', $tick === 0 ? 'axis' : 'grid', $left, $width - $right, $y($tick), $y($tick));
        $body .= label($left - 8, $y($tick) + 4, (string) $tick, '', 'end') . "\n";
    }
    foreach ($workloads as $i => $workload) {
        $values = [$sweep->time($workload, 1_000_000, 'photon'), $sweep->time($workload, 1_000_000, 'photon_f32')];
        $center = $left + ($i + 0.5) * $group;
        foreach ($values as $slot => $value) {
            // Rounded data end, square at the baseline, 2px surface gap between the pair.
            $bx = $center - $bar - 1 + $slot * ($bar + 2);
            $by = $y($value);
            $r = min(4.0, $bottom - $by);
            $body .= sprintf(
                '<path d="M%.1f,%.1f V%.1f Q%.1f,%.1f %.1f,%.1f H%.1f Q%.1f,%.1f %.1f,%.1f V%.1f Z" fill="var(--s%d)"/>',
                $bx,
                $bottom,
                $by + $r,
                $bx,
                $by,
                $bx + $r,
                $by,
                $bx + $bar - $r,
                $bx + $bar,
                $by,
                $bx + $bar,
                $by + $r,
                $bottom,
                $slot + 1,
            );
        }
        $body .= label($center, $y(max($values)) - 8, sprintf('%.2f×', $values[0] / $values[1]), 'label', 'middle') . "\n";
        $body .= label($center, $bottom + 20, $workload, '', 'middle') . "\n";
    }
    return document(
        $dark,
        $width,
        $height,
        'Float32 and Float64 PHoton times',
        'Grouped bar chart of Float64 and Float32 PHoton times for six workloads, labeled with the Float32 speedup.'
            . ' The table below the chart lists every value.',
        $body,
    );
}

/** @param list<string> $arguments */
function main(array $arguments): int
{
    if (count($arguments) !== 3) {
        fwrite(STDERR, "Usage: php benchmarks/charts.php <benchmark.json> <output directory>\n");
        return 2;
    }
    $sweep = Sweep::load($arguments[1]);
    $directory = rtrim($arguments[2], '/');
    if (!is_dir($directory) && !mkdir($directory, 0777, true)) {
        fwrite(STDERR, "Cannot create $directory\n");
        return 1;
    }
    foreach (['light' => false, 'dark' => true] as $scheme => $dark) {
        foreach (['speedup' => speedup(...), 'million' => million(...), 'precision' => precision(...)] as $name => $render) {
            $file = "$directory/benchmark-$name-$scheme.svg";
            file_put_contents($file, $render($sweep, $dark));
            echo "$file\n";
        }
    }
    return 0;
}

$arguments = $_SERVER['argv'] ?? [];
exit(main(array_values(array_filter(is_array($arguments) ? $arguments : [], is_string(...)))));
