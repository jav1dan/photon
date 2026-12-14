<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

use PhpParser\Node\Expr\BinaryOp\Plus;
use PhpParser\Node\Expr\Variable;
use PhpParser\Node\Stmt\Function_;
use PhpParser\Node\Stmt\Return_;
use Photon\Attributes\Kernel;
use Photon\Exception\CompilationException;

final class Analyzer
{
    public function validate(Function_ $function, string $file): Plus
    {
        $line = $function->getStartLine();
        $attribute = $function->attrGroups[0]->attrs[0] ?? null;
        if (count($function->attrGroups) !== 1 || count($function->attrGroups[0]->attrs) !== 1
            || !$attribute || strcasecmp((string) $attribute->name, Kernel::class) !== 0 || $attribute->args !== []) {
            throw new CompilationException('PHT1002', $file, $line, 'Expected only #[Kernel] without arguments');
        }
        if ($function->byRef || count($function->params) !== 2) {
            throw new CompilationException('PHT1003', $file, $line, 'Expected two parameters and a value return');
        }
        foreach ($function->params as $param) {
            if ($param->byRef || $param->variadic || $param->default !== null || $param->attrGroups !== []) {
                throw new CompilationException('PHT1003', $file, $param->getStartLine(), 'Expected plain parameters');
            }
        }
        $stmt = $function->stmts[0] ?? null;
        if (count($function->stmts) !== 1 || !$stmt instanceof Return_ || !$stmt->expr instanceof Plus
            || !$stmt->expr->left instanceof Variable || !$stmt->expr->right instanceof Variable) {
            throw new CompilationException('PHT1004', $file, $stmt?->getStartLine() ?? $line, 'Expected only return $a + $b');
        }
        return $stmt->expr;
    }
}
