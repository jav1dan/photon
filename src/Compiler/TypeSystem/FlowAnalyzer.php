<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

use PhpParser\Node\Expr;
use PhpParser\Node\Expr\AssignOp;
use PhpParser\Node\Stmt;
use Photon\Compiler\Semantic\LoopBounds;
use Photon\Exception\SemanticException;
use Photon\Exception\TypeMismatchException;
use Photon\Exception\UnsupportedSyntaxException;

final readonly class FlowAnalyzer
{
    public function __construct(private string $file, private ExpressionAnalyzer $expressions)
    {
    }

    /**
     * @param array<Stmt> $statements
     * @param array<string, ScalarType> $scope
     * @return array<string, ScalarType>
     */
    public function block(array $statements, array $scope, ?string $counter = null): array
    {
        foreach ($statements as $stmt) {
            if ($stmt instanceof Stmt\Expression) {
                $this->assign($stmt->expr, $scope, $counter);
            } elseif ($stmt instanceof Stmt\If_) {
                $paths = [];
                foreach ([$stmt, ...$stmt->elseifs] as $branch) {
                    $condition = $this->expressions->infer($branch->cond, $scope);
                    $this->expressions->expect($branch->cond, $condition, ScalarType::Boolean);
                    $paths[] = $this->block($branch->stmts, $scope, $counter);
                }
                $merged = $this->block($stmt->else->stmts ?? [], $scope, $counter);
                foreach ($paths as $path) {
                    $merged = array_intersect_key($merged, $path);
                    foreach ($merged as $name => $type) {
                        $this->expressions->expect($stmt, $path[$name], $type);
                    }
                }
                $scope = $merged;
            } elseif ($stmt instanceof Stmt\For_ && $counter === null) {
                $scope = $this->loop($stmt, $scope);
            } else {
                throw new UnsupportedSyntaxException(
                    'PHT1004',
                    $this->file,
                    $stmt->getStartLine(),
                    'Unsupported statement ' . $stmt->getType()
                );
            }
        }
        return $scope;
    }

    /**
     * @param array<string, ScalarType> $scope
     * @return array<string, ScalarType>
     */
    private function loop(Stmt\For_ $stmt, array $scope): array
    {
        $loop = LoopBounds::analyze($stmt, $this->file);
        $stmt->setAttribute('photon.loop', $loop);
        if (isset($scope[$loop->counter])) {
            $this->expressions->expect($stmt, $scope[$loop->counter], ScalarType::Int64);
        }
        $scope[$loop->counter] = ScalarType::Int64;
        foreach ([$stmt->init[0], $stmt->loop[0]] as $operation) {
            if ($operation instanceof Expr\Assign || $operation instanceof Expr\PreInc
                || $operation instanceof Expr\PostInc || $operation instanceof Expr\PreDec
                || $operation instanceof Expr\PostDec) {
                if ($operation instanceof Expr\Assign) {
                    $this->expressions->infer($operation->expr, $scope);
                }
                $operation->setAttribute('photon.type', ScalarType::Int64);
                $this->expressions->infer($operation->var, $scope);
            }
        }
        $this->expressions->infer($stmt->cond[0], $scope);
        $after = $this->block($stmt->stmts, $scope, $loop->counter);
        return $loop->iterations > 0 ? $after : $scope;
    }

    /** @param array<string, ScalarType> $scope */
    private function assign(Expr $assignment, array &$scope, ?string $counter): void
    {
        if (!$assignment instanceof Expr\Assign && !$assignment instanceof AssignOp\Plus
            && !$assignment instanceof AssignOp\Minus && !$assignment instanceof AssignOp\Mul
            && !$assignment instanceof AssignOp\Div) {
            throw new UnsupportedSyntaxException(
                'PHT1004',
                $this->file,
                $assignment->getStartLine(),
                'Expected a local assignment'
            );
        }
        $name = $this->expressions->variable($assignment->var);
        $line = $assignment->getStartLine();
        if ($name === $counter) {
            throw new SemanticException('PHT3003', $this->file, $line, 'Loop counter is read-only');
        }
        $type = $this->expressions->infer($assignment->expr, $scope);
        if ($assignment instanceof AssignOp) {
            $target = $this->expressions->infer($assignment->var, $scope);
            $this->expressions->expect($assignment, $target, ScalarType::Float64);
            if ($type === ScalarType::Boolean) {
                throw new TypeMismatchException('PHT2003', $this->file, $line, 'Expected numeric operand');
            }
            $type = ScalarType::Float64;
        }
        if ($type === ScalarType::Int64) {
            throw new TypeMismatchException('PHT2003', $this->file, $line, 'Integer locals are limited to loop counters');
        }
        if (isset($scope[$name])) {
            $this->expressions->expect($assignment, $type, $scope[$name]);
        }
        $scope[$name] = $type;
        $assignment->var->setAttribute('photon.type', $type);
        $assignment->setAttribute('photon.type', $type);
    }
}
