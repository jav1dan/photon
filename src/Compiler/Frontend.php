<?php

declare(strict_types=1);

namespace Photon\Compiler;

use Photon\Compiler\Parser\FunctionParser;
use Photon\Compiler\Semantic\Analyzer;
use Photon\Compiler\Source\KernelSource;
use Photon\Compiler\Source\SourceResolver;
use Photon\Compiler\TypeSystem\TypeAnalyzer;

final readonly class Frontend
{
    public function __construct(
        private FunctionParser $parser = new FunctionParser(),
        private Analyzer $semantic = new Analyzer(),
        private TypeAnalyzer $types = new TypeAnalyzer(),
    ) {
    }

    public function analyze(string $function): KernelSource
    {
        return $this->validate((new SourceResolver($this->parser))->resolve($function));
    }

    public function analyzeFile(string $file, string $function): KernelSource
    {
        return $this->validate($this->parser->parse($file, $function));
    }

    private function validate(KernelSource $source): KernelSource
    {
        $this->semantic->validate($source);
        $this->types->check($source);
        return $source;
    }
}
