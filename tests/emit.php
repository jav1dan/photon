<?php

declare(strict_types=1);

use Photon\Codegen\Cuda\Generator;
use Photon\Compiler\Lowering\Compiler;

require __DIR__ . '/../vendor/autoload.php';

[$file, $name] = match ($argv[1] ?? 'add') {
    'add' => ['Fixtures/functions.php', 'First\add'],
    'norm' => ['../examples/norm.php', 'calculate'],
    'series' => ['Fixtures/control.php', 'Analysis\series'],
    'zero' => ['Fixtures/control.php', 'Analysis\zero'],
    'guarded', 'math', 'iterate', 'divide' => ['Fixtures/functions.php', 'Second\\' . $argv[1]],
    default => throw new InvalidArgumentException('Unknown test kernel'),
};

echo (new Generator())->generate((new Compiler())->compileFile(__DIR__ . '/' . $file, $name));
