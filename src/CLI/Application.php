<?php

declare(strict_types=1);

namespace Photon\CLI;

use Photon\Backend\Cuda\NativeBridge;
use Photon\Benchmark\Suite;
use Photon\Cache\KernelCache;
use Photon\Codegen\Cuda\Generator;
use Photon\Compiler\Frontend;
use Photon\Compiler\IR\Printer;
use Photon\Compiler\Lowering\Compiler;
use Photon\Exception\PhotonException;
use PhpParser\NodeDumper;

final class Application
{
    public const string USAGE = <<<'HELP'
        photon doctor | devices | cache:clear
        photon build [--cuda=/opt/cuda] [--directory=DIR]
        photon benchmark [--cpu|--compare-precision] [--case=norm] [--size=1000] [--repeat=10]
        photon compile FILE FUNCTION [--arch=compute_86]
        photon inspect FILE FUNCTION --ast|--ir|--cuda|--ptx [--arch=compute_86 for PTX]
        HELP;

    /** @param list<string> $args */
    public function run(array $args): string
    {
        if (($args[0] ?? null) === 'benchmark') {
            return (new Suite())->run(array_slice($args, 1));
        }
        if (($args[0] ?? null) === 'build') {
            return (new Builder())->build(array_slice($args, 1));
        }
        return match ($args) {
            [], ['--help'], ['help'] => self::USAGE,
            ['doctor'] => (new Doctor())->check(),
            ['devices'] => (new Doctor())->devices(new NativeBridge()),
            ['cache:clear'] => sprintf('Removed %d cached programs', (new KernelCache())->clear()),
            default => $this->compile($args),
        };
    }

    /** @param list<string> $args */
    private function compile(array $args): string
    {
        $command = array_shift($args);
        $file = array_shift($args);
        $name = array_shift($args);
        $format = $command === 'inspect' ? array_shift($args) : null;
        if (!$file || !$name || ($command !== 'compile' && ($command !== 'inspect' || !$format))) {
            throw new PhotonException(self::USAGE);
        }
        if ($args === [] && $format === '--ast') {
            return (new NodeDumper())->dump((new Frontend())->analyzeFile($file, $name)->function);
        }
        $target = null;
        if ($args !== []) {
            if (count($args) !== 1 || !in_array($format, [null, '--ptx'], true)
                || !preg_match('/^--arch=(compute_[1-9][0-9]{1,2})$/D', $args[0], $match)) {
                throw new PhotonException(self::USAGE);
            }
            $target = $match[1];
        }
        $kernel = (new Compiler())->compileFile($file, $name);
        if ($format === '--ir') {
            return (new Printer())->print($kernel);
        }
        if ($format === '--cuda') {
            return (new Generator())->generate($kernel);
        }
        if ($format !== null && $format !== '--ptx') {
            throw new PhotonException(self::USAGE);
        }
        $program = (new NativeBridge())->compile($kernel, $target);
        return $format === '--ptx' ? $program->ptx : sprintf(
            'Cached %s (%s, %d bytes PTX)',
            $program->key->hash,
            $program->key->metadata['target'],
            strlen($program->ptx),
        );
    }
}
