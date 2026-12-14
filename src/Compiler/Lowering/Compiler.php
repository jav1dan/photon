<?php

declare(strict_types=1);

namespace Photon\Compiler\Lowering;

use Photon\Compiler\Frontend;
use Photon\Compiler\IR\Float64Addition;
use Photon\Exception\CompilationException;
use PhpParser\Node\Expr\BinaryOp\Plus;
use PhpParser\Node\Expr\Variable;
use PhpParser\Node\Stmt\Return_;

final readonly class Compiler
{
    public function __construct(private Frontend $frontend = new Frontend())
    {
    }

    public function compile(string $name): Float64Addition
    {
        $source = $this->frontend->analyze($name);
        $node = $source->function;
        $file = $source->file;
        $stmt = $node->stmts[0];
        if (count($node->params) !== 2) {
            throw new CompilationException('PHT1003', $file, $node->getStartLine(), 'CUDA prototype requires two inputs');
        }
        if (count($node->stmts) !== 1 || !$stmt instanceof Return_ || !$stmt->expr instanceof Plus
            || !$stmt->expr->left instanceof Variable || !$stmt->expr->right instanceof Variable) {
            throw new CompilationException('PHT1004', $file, $stmt->getStartLine(), 'CUDA prototype supports only addition');
        }
        $sum = $stmt->expr;
        $parameters = [];
        foreach ($node->params as $param) {
            if ($param->var instanceof Variable) {
                $parameters[] = $param->var->name;
            }
        }
        $order = [$stmt->expr->left->name, $stmt->expr->right->name];
        if ($order !== $parameters && $order !== array_reverse($parameters)) {
            throw new CompilationException('PHT1005', $file, $sum->getStartLine(), 'Add each parameter exactly once');
        }
        return new Float64Addition((string) $node->namespacedName, $file, $sum->getStartLine(), $order !== $parameters);
    }
}
