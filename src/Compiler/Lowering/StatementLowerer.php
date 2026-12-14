<?php

declare(strict_types=1);

namespace Photon\Compiler\Lowering;

use Photon\Compiler\IR;
use Photon\Compiler\Semantic\LoopBounds;
use PhpParser\Node\Expr;
use PhpParser\Node\Stmt;

final readonly class StatementLowerer
{
    public function __construct(private ExpressionLowerer $expressions)
    {
    }

    /**
     * @param array<Stmt> $statements
     * @return list<IR\Statement>
     */
    public function block(array $statements): array
    {
        $result = [];
        foreach ($statements as $stmt) {
            $result[] = match (true) {
                $stmt instanceof Stmt\Expression => $this->assignment($stmt->expr),
                $stmt instanceof Stmt\If_ => $this->branch($stmt),
                $stmt instanceof Stmt\For_ => $this->loop($stmt),
                $stmt instanceof Stmt\Return_ && $stmt->expr !== null => new IR\ReturnStatement(
                    $this->expressions->position($stmt),
                    $this->expressions->lower($stmt->expr),
                ),
                default => throw new \LogicException('Unexpected statement ' . $stmt->getType()),
            };
        }
        return $result;
    }

    private function assignment(Expr $expr): IR\Assignment
    {
        if (!$expr instanceof Expr\Assign && !$expr instanceof Expr\AssignOp) {
            throw new \LogicException('Expected an assignment');
        }
        $at = $this->expressions->position($expr);
        $target = $this->expressions->variable($expr->var);
        $value = $this->expressions->lower($expr->expr);
        if ($expr instanceof Expr\AssignOp) {
            $operator = match (true) {
                $expr instanceof Expr\AssignOp\Plus => IR\Arithmetic::Add,
                $expr instanceof Expr\AssignOp\Minus => IR\Arithmetic::Subtract,
                $expr instanceof Expr\AssignOp\Mul => IR\Arithmetic::Multiply,
                $expr instanceof Expr\AssignOp\Div => IR\Arithmetic::Divide,
                default => throw new \LogicException('Unexpected assignment operator'),
            };
            $value = new IR\BinaryOperation($at, $operator, $target, $this->expressions->promote($value));
        }
        return new IR\Assignment($at, $target, $value);
    }

    private function branch(Stmt\If_ $stmt): IR\IfStatement
    {
        $else = $this->block($stmt->else->stmts ?? []);
        foreach (array_reverse($stmt->elseifs) as $branch) {
            $else = [new IR\IfStatement(
                $this->expressions->position($branch),
                $this->expressions->lower($branch->cond),
                $this->block($branch->stmts),
                $else,
            )];
        }
        return new IR\IfStatement(
            $this->expressions->position($stmt),
            $this->expressions->lower($stmt->cond),
            $this->block($stmt->stmts),
            $else,
        );
    }

    private function loop(Stmt\For_ $stmt): IR\ForLoop
    {
        $bounds = $stmt->getAttribute('photon.loop');
        $init = $stmt->init[0];
        if (!$bounds instanceof LoopBounds || !$init instanceof Expr\Assign) {
            throw new \LogicException('Expected a validated loop');
        }
        return new IR\ForLoop(
            $this->expressions->position($stmt),
            $this->expressions->variable($init->var),
            $bounds->first,
            $bounds->step,
            $bounds->iterations,
            $this->block($stmt->stmts),
        );
    }
}
