<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

use PhpParser\Node\Expr;
use PhpParser\Node\Expr\BinaryOp;
use PhpParser\Node\Scalar\Int_;
use PhpParser\Node\Stmt\For_;
use Photon\Exception\SemanticException;

final readonly class LoopBounds
{
    private function __construct(
        public string $counter,
        public int $first,
        public int $step,
        public int $iterations,
    ) {
    }

    public static function analyze(For_ $loop, string $file): self
    {
        $start = $loop->init[0] ?? null;
        $test = $loop->cond[0] ?? null;
        $step = $loop->loop[0] ?? null;
        $ascending = $test instanceof BinaryOp\Smaller || $test instanceof BinaryOp\SmallerOrEqual;
        $descending = $test instanceof BinaryOp\Greater || $test instanceof BinaryOp\GreaterOrEqual;
        $increment = $step instanceof Expr\PostInc || $step instanceof Expr\PreInc;
        $decrement = $step instanceof Expr\PostDec || $step instanceof Expr\PreDec;
        if (count($loop->init) !== 1 || count($loop->cond) !== 1 || count($loop->loop) !== 1
            || !$start instanceof Expr\Assign || !$start->var instanceof Expr\Variable
            || !is_string($start->var->name)
            || !(($ascending && $increment) || ($descending && $decrement))
            || !$test->left instanceof Expr\Variable
            || !$step->var instanceof Expr\Variable || $test->left->name !== $start->var->name
            || $step->var->name !== $start->var->name) {
            throw new SemanticException('PHT3001', $file, $loop->getStartLine(), 'Expected a bounded integer for loop');
        }
        $first = self::literal($start->expr, $file);
        $last = self::literal($test->right, $file);
        $inclusive = $test instanceof BinaryOp\SmallerOrEqual || $test instanceof BinaryOp\GreaterOrEqual;
        $distance = $ascending ? $last - $first : $first - $last;
        if ($distance > 10000 - (int) $inclusive || ($ascending && $inclusive && $last === PHP_INT_MAX)) {
            throw new SemanticException('PHT3002', $file, $loop->getStartLine(), 'Counter overflow or over 10000 iterations');
        }
        return new self($start->var->name, $first, $ascending ? 1 : -1, $distance < 0 ? 0 : $distance + (int) $inclusive);
    }

    private static function literal(Expr $expr, string $file): int
    {
        if ($expr instanceof Int_) {
            return $expr->value;
        }
        if ($expr instanceof Expr\UnaryMinus && $expr->expr instanceof Int_) {
            return -$expr->expr->value;
        }
        throw new SemanticException('PHT3001', $file, $expr->getStartLine(), 'Expected a literal integer loop bound');
    }
}
