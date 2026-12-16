<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

use PhpParser\Node\Expr;
use PhpParser\Node\Expr\AssignOp;
use PhpParser\Node\Stmt;
use Photon\Compiler\Semantic\LoopBounds;
use Photon\Exception\SemanticException;
use Photon\Exception\UnsupportedSyntaxException;

final readonly class FlowAnalyzer
{
    public function __construct(
        private string $file,
        private ExpressionAnalyzer $expressions,
        private ScalarType $returns,
    ) {
    }

    /** At most this many iterations of the innermost body per thread, across nested loops. */
    public const MAX_ITERATIONS = 1_000_000;

    /**
     * @param array<Stmt> $statements
     * @param array<string, ScalarType> $scope
     * @param list<string> $counters Counters of the enclosing loops, which the statements may not assign.
     * @param int $iterations Product of the iteration counts of the enclosing loops.
     * @return array<string, ScalarType>|null The scope after the statements, or null when every path returns.
     */
    public function block(array $statements, array $scope, array $counters = [], int $iterations = 1): ?array
    {
        foreach ($statements as $stmt) {
            if ($scope === null) {
                throw new UnsupportedSyntaxException('PHT1004', $this->file, $stmt->getStartLine(), 'Unreachable statement after return');
            }
            if ($stmt instanceof Stmt\Expression) {
                $this->assign($stmt->expr, $scope, $counters);
            } elseif ($stmt instanceof Stmt\Return_) {
                if ($stmt->expr === null) {
                    throw new UnsupportedSyntaxException('PHT1004', $this->file, $stmt->getStartLine(), 'Expected a return value');
                }
                $this->expressions->expect($stmt, $this->expressions->infer($stmt->expr, $scope), $this->returns);
                $scope = null;
            } elseif ($stmt instanceof Stmt\If_) {
                $paths = [];
                foreach ([$stmt, ...$stmt->elseifs] as $branch) {
                    $condition = $this->expressions->infer($branch->cond, $scope);
                    $this->expressions->expect($branch->cond, $condition, ScalarType::Boolean);
                    $paths[] = $this->block($branch->stmts, $scope, $counters, $iterations);
                }
                $paths[] = $this->block($stmt->else->stmts ?? [], $scope, $counters, $iterations);
                // Paths that return do not reach the next statement.
                $paths = array_values(array_filter($paths, static fn (?array $path): bool => $path !== null));
                $merged = $paths[0] ?? null;
                foreach ($paths as $path) {
                    $merged = array_intersect_key($merged ?? [], $path);
                    foreach ($merged as $name => $type) {
                        $this->expressions->expect($stmt, $path[$name], $type);
                    }
                }
                $scope = $merged;
            } elseif ($stmt instanceof Stmt\For_) {
                $scope = $this->loop($stmt, $scope, $counters, $iterations);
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
     * @param list<string> $counters
     * @return array<string, ScalarType>
     */
    private function loop(Stmt\For_ $stmt, array $scope, array $counters, int $iterations): array
    {
        $loop = LoopBounds::analyze($stmt, $this->file);
        if (in_array($loop->counter, $counters, true)) {
            throw new SemanticException('PHT3003', $this->file, $stmt->getStartLine(), 'Loop counter is read-only');
        }
        $iterations *= max(1, $loop->iterations);
        if ($iterations > self::MAX_ITERATIONS) {
            throw new SemanticException('PHT3002', $this->file, $stmt->getStartLine(), 'Nested loops run over ' . self::MAX_ITERATIONS . ' iterations');
        }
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
        $after = $this->block($stmt->stmts, $scope, [...$counters, $loop->counter], $iterations);
        return $loop->iterations > 0 && $after !== null ? $after : $scope;
    }

    /** The binary operation that a compound assignment applies, or null for another expression. */
    private static function operation(Expr $assignment): ?Expr\BinaryOp
    {
        if (!$assignment instanceof AssignOp) {
            return null;
        }
        $class = match (true) {
            $assignment instanceof AssignOp\Plus => Expr\BinaryOp\Plus::class,
            $assignment instanceof AssignOp\Minus => Expr\BinaryOp\Minus::class,
            $assignment instanceof AssignOp\Mul => Expr\BinaryOp\Mul::class,
            $assignment instanceof AssignOp\Div => Expr\BinaryOp\Div::class,
            $assignment instanceof AssignOp\Mod => Expr\BinaryOp\Mod::class,
            $assignment instanceof AssignOp\BitwiseAnd => Expr\BinaryOp\BitwiseAnd::class,
            $assignment instanceof AssignOp\BitwiseOr => Expr\BinaryOp\BitwiseOr::class,
            $assignment instanceof AssignOp\BitwiseXor => Expr\BinaryOp\BitwiseXor::class,
            $assignment instanceof AssignOp\ShiftLeft => Expr\BinaryOp\ShiftLeft::class,
            $assignment instanceof AssignOp\ShiftRight => Expr\BinaryOp\ShiftRight::class,
            default => null,
        };
        if ($class === null) {
            return null;
        }
        $operation = $assignment->getAttribute('photon.operation');
        if (!$operation instanceof Expr\BinaryOp) {
            $operation = new $class($assignment->var, $assignment->expr, $assignment->getAttributes());
            $assignment->setAttribute('photon.operation', $operation);
        }
        return $operation;
    }

    /**
     * @param array<string, ScalarType> $scope
     * @param list<string> $counters
     */
    private function assign(Expr $assignment, array &$scope, array $counters): void
    {
        $operation = self::operation($assignment);
        if (!$assignment instanceof Expr\Assign && !$assignment instanceof AssignOp || (!$assignment instanceof Expr\Assign && $operation === null)) {
            throw new UnsupportedSyntaxException(
                'PHT1004',
                $this->file,
                $assignment->getStartLine(),
                'Expected a local assignment'
            );
        }
        $name = $this->expressions->variable($assignment->var);
        $line = $assignment->getStartLine();
        if (in_array($name, $counters, true)) {
            throw new SemanticException('PHT3003', $this->file, $line, 'Loop counter is read-only');
        }
        if ($operation !== null) {
            // $x op= $y has the type of $x op $y, which must keep the type of $x.
            $type = $this->expressions->infer($operation, $scope);
            $this->expressions->expect($assignment, $type, $scope[$name] ?? $type);
        } else {
            $type = $this->expressions->infer($assignment->expr, $scope);
        }
        if (isset($scope[$name])) {
            $this->expressions->expect($assignment, $type, $scope[$name]);
        }
        $scope[$name] = $type;
        $assignment->var->setAttribute('photon.type', $type);
        $assignment->setAttribute('photon.type', $type);
    }
}
