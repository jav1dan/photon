<?php

declare(strict_types=1);

namespace Photon\Compiler\Parser;

use PhpParser\Node\Stmt\Function_;
use PhpParser\NodeFinder;
use PhpParser\NodeTraverser;
use PhpParser\NodeVisitor\NameResolver;
use PhpParser\ParserFactory;
use Photon\Exception\CompilationException;

final class FunctionParser
{
    public function parse(string $file, string $name, int $line): Function_
    {
        $source = @file_get_contents($file);
        if ($source !== false) {
            try {
                $nodes = (new ParserFactory())->createForHostVersion()->parse($source);
                $tree = (new NodeTraverser(new NameResolver()))->traverse($nodes ?? []);
                foreach ((new NodeFinder())->findInstanceOf($tree, Function_::class) as $function) {
                    if ((string) $function->namespacedName === $name && $function->name->getStartLine() >= $line
                        && $function->getStartLine() <= $line) {
                        return $function;
                    }
                }
            } catch (\PhpParser\Error $error) {
                throw new CompilationException('PHT1001', $file, $error->getStartLine(), $error->getMessage());
            }
        }
        throw new CompilationException('PHT1001', $file, $line, "Cannot locate source for $name");
    }
}
