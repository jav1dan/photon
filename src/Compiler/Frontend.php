<?php

declare(strict_types=1);

namespace Photon\Compiler;

use Photon\Compiler\Parser\FunctionParser;
use Photon\Compiler\Semantic\Analyzer;
use Photon\Compiler\Semantic\ConstantTimeChecker;
use Photon\Compiler\Source\KernelSource;
use Photon\Compiler\Source\SourceResolver;
use Photon\Compiler\TypeSystem\TypeAnalyzer;

final readonly class Frontend
{
    public function __construct(
        private FunctionParser $parser = new FunctionParser(),
        private Analyzer $semantic = new Analyzer(),
        private TypeAnalyzer $types = new TypeAnalyzer(),
        private ?Timings $timings = null,
    ) {
    }

    public function analyze(string $function): KernelSource
    {
        $this->timings?->begin();
        $source = (new SourceResolver($this->parser))->resolve($function);
        $this->timings?->end('parse');
        $validated = $this->validate($source);
        $this->timings?->end('analysis');
        return $validated;
    }

    public function analyzeFile(string $file, string $function): KernelSource
    {
        return $this->validate($this->parser->parse($file, $function));
    }

    private function validate(KernelSource $source): KernelSource
    {
        $this->semantic->validate($source);
        $this->types->check($source);
        (new ConstantTimeChecker())->check($source);
        return $source;
    }
}
