<?php

declare(strict_types=1);

namespace Photon\Compiler\Parser;

use PhpParser\Error;
use PhpParser\Node\Stmt\Function_;
use PhpParser\NodeFinder;
use PhpParser\NodeTraverser;
use PhpParser\NodeVisitor\NameResolver;
use PhpParser\ParserFactory;
use Photon\Compiler\Source\KernelSource;
use Photon\Exception\SourceResolutionException;

final class FunctionParser
{
    public function parse(string $file, string $name, ?int $line = null): KernelSource
    {
        $path = realpath($file);
        $source = $path && is_file($path) ? @file_get_contents($path) : false;
        if ($source === false) {
            throw new SourceResolutionException('PHT1001', $file, 0, 'Cannot read kernel source');
        }
        try {
            $nodes = (new ParserFactory())->createForHostVersion()->parse($source);
            $tree = (new NodeTraverser(new NameResolver()))->traverse($nodes ?? []);
        } catch (Error $error) {
            throw new SourceResolutionException('PHT1001', $file, $error->getStartLine(), $error->getMessage());
        }

        $declarations = [];
        $matches = [];
        foreach ((new NodeFinder())->findInstanceOf($tree, Function_::class) as $function) {
            $qualified = (string) $function->namespacedName;
            $declarations[strtolower($qualified)] = true;
            if (strcasecmp($qualified, ltrim($name, '\\')) !== 0) {
                continue;
            }
            if ($line === null || ($function->getStartLine() <= $line && $function->name->getStartLine() >= $line)) {
                $matches[] = $function;
            }
        }
        if (count($matches) !== 1) {
            throw new SourceResolutionException('PHT1001', $file, $line ?? 0, "Expected one declaration of $name");
        }
        return new KernelSource($file, $matches[0], $declarations);
    }
}
