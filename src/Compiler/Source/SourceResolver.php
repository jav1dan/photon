<?php

declare(strict_types=1);

namespace Photon\Compiler\Source;

use PhpParser\Node\Stmt\Function_;
use Photon\Attributes\Kernel;
use Photon\Compiler\Parser\FunctionParser;
use Photon\Exception\CompilationException;

final readonly class SourceResolver
{
    public function __construct(private FunctionParser $parser = new FunctionParser())
    {
    }

    public function resolve(string $name): Function_
    {
        if (!function_exists($name)) {
            throw new CompilationException('PHT1001', '<unknown>', 0, "Unknown function $name");
        }
        $reflection = new \ReflectionFunction($name);
        $file = $reflection->getFileName();
        $line = $reflection->getStartLine() ?: 0;
        if (!$file || !is_file($file) || count($reflection->getAttributes(Kernel::class)) !== 1) {
            throw new CompilationException('PHT1002', $file ?: '<internal>', $line, "Expected file-backed #[Kernel] $name");
        }
        $node = $this->parser->parse($file, $reflection->getName(), $line);
        $node->setAttribute('file', $file);
        return $node;
    }
}
