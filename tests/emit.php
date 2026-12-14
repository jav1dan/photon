<?php

declare(strict_types=1);

use Photon\Codegen\Cuda\Generator;
use Photon\Compiler\Lowering\Compiler;

require __DIR__ . '/../vendor/autoload.php';
require __DIR__ . '/Fixtures/functions.php';

echo (new Generator())->generate((new Compiler())->compile('First\add'));
