<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

use Photon\Memory\IntegerType;
use PhpParser\Node\Expr;
use PhpParser\Node\Expr\BinaryOp as Op;
use PhpParser\Node\Scalar;
use PhpParser\Node\Stmt;
use Photon\Compiler\Semantic\LoopBounds;
use Photon\Exception\TypeMismatchException;

/**
 * Interval analysis of int values. PHP turns an int `+`, `-`, `*` or negation
 * that overflows into a float, which CUDA cannot reproduce, so the kernel
 * compiles only if every such operation provably stays within 64 bits.
 *
 * Parameters start with their declared range, such as #[UInt32], or the full
 * int range. Literals, masks, shifts, `%`, `intdiv()` and the intrinsics
 * narrow ranges. Branches join their ranges. Loops repeat once per
 * iteration, or until the ranges stop changing; past a budget of body
 * evaluations, ranges that keep growing widen to the full int range.
 */
final class RangeAnalyzer
{
    private const TOP = [PHP_INT_MIN, PHP_INT_MAX];
    /** Loop body evaluations per kernel before growing ranges widen. */
    private const BUDGET = 20000;

    private int $rounds = 0;

    /** @var array<string, array{int, int}> */
    private array $env = [];
    private bool $report = true;
    /** @var list<array{int, int}|null> Ranges of the returns of the called function being analyzed. */
    private array $returned = [];
    /** @var array<string, array{int, int}|null> Results of called functions by function, argument ranges and reporting. */
    private array $calls = [];

    public function __construct(private string $file)
    {
    }

    public function check(Stmt\Function_ $function): void
    {
        $env = [];
        foreach ($function->params as $param) {
            if ($param->var instanceof Expr\Variable && is_string($param->var->name)
                && $param->var->getAttribute('photon.type') === ScalarType::Int64) {
                $range = $param->getAttribute('photon.range');
                $env[$param->var->name] = is_array($range) && is_int($range[0] ?? null) && is_int($range[1] ?? null)
                    ? [$range[0], $range[1]]
                    : self::TOP;
            }
        }
        $this->report = true;
        $this->rounds = 0;
        $this->block($function->stmts, $env);
    }

    /**
     * @param array<Stmt> $statements
     * @param array<string, array{int, int}> $env
     * @return array<string, array{int, int}>|null The ranges after the statements, or null when every path returns.
     */
    private function block(array $statements, array $env): ?array
    {
        foreach ($statements as $stmt) {
            $this->env = $env;
            if ($stmt instanceof Stmt\Expression) {
                $env = $this->assign($stmt->expr, $env);
            } elseif ($stmt instanceof Stmt\Return_ && $stmt->expr !== null) {
                $this->returned[] = $this->range($stmt->expr);
                return null;
            } elseif ($stmt instanceof Stmt\If_) {
                $paths = [];
                foreach ([$stmt, ...$stmt->elseifs] as $branch) {
                    $this->env = $env;
                    $this->range($branch->cond);
                    // Each branch sees the condition hold; later ones see it fail.
                    $paths[] = $this->block($branch->stmts, $this->narrow($branch->cond, $env, true));
                    $env = $this->narrow($branch->cond, $env, false);
                }
                $paths[] = $this->block($stmt->else->stmts ?? [], $env);
                $paths = array_values(array_filter($paths, static fn (?array $path): bool => $path !== null));
                if ($paths === []) {
                    return null;
                }
                $env = array_reduce(array_slice($paths, 1), self::joinAll(...), $paths[0]);
            } elseif ($stmt instanceof Stmt\For_) {
                $env = $this->loop($stmt, $env);
            }
        }
        return $env;
    }

    /**
     * @param array<string, array{int, int}> $env
     * @return array<string, array{int, int}>
     */
    private function assign(Expr $expr, array $env): array
    {
        if (!$expr instanceof Expr\Assign && !$expr instanceof Expr\AssignOp) {
            return $env;
        }
        $operation = $expr->getAttribute('photon.operation');
        $value = $expr instanceof Expr\AssignOp && $operation instanceof Expr ? $operation : $expr->expr;
        $range = $this->range($value);
        if ($expr->var instanceof Expr\Variable && is_string($expr->var->name)) {
            if ($range !== null) {
                $env[$expr->var->name] = $range;
            } else {
                unset($env[$expr->var->name]);
            }
        }
        return $env;
    }

    /**
     * @param array<string, array{int, int}> $env
     * @return array<string, array{int, int}>
     */
    private function loop(Stmt\For_ $stmt, array $env): array
    {
        $bounds = $stmt->getAttribute('photon.loop');
        if (!$bounds instanceof LoopBounds) {
            return $env;
        }
        // The counter ends one step past the last iteration.
        $after = $bounds->first + $bounds->step * $bounds->iterations;
        $env[$bounds->counter] = [min($bounds->first, $after), max($bounds->first, $after)];
        if ($bounds->iterations === 0) {
            $this->block($stmt->stmts, $env);
            return $env;
        }
        $report = $this->report;
        $this->report = false;
        // Round r joins the states at the head of iterations 0 to r, so
        // after as many rounds as the loop runs, the state covers every
        // iteration exactly: a counter that adds 1 per iteration stays
        // within the iteration count. Once the analysis has spent its
        // budget, ranges that still grow widen to the full int range.
        $state = $env;
        for ($round = 0; $round < self::BUDGET; ++$round) {
            ++$this->rounds;
            $next = self::joinAll($env, $this->block($stmt->stmts, $state) ?? $env);
            if ($next === $state) {
                break;
            }
            $exact = $this->rounds <= self::BUDGET;
            if ($exact && $round + 1 >= $bounds->iterations) {
                $state = $next;
                break;
            }
            if (!$exact && $round >= 2) {
                foreach ($next as $name => $range) {
                    if (($state[$name] ?? null) !== $range) {
                        $next[$name] = self::TOP;
                    }
                }
            }
            $state = $next;
        }
        $this->report = $report;
        // Variables first assigned in the body keep their ranges after the loop.
        $out = $this->block($stmt->stmts, $state) ?? $state;
        return self::joinAll($state, $out) + $out;
    }

    /**
     * Analyze a called function with the ranges of its arguments, as if
     * inlined, and return the join of the ranges it returns.
     *
     * @param list<array{int, int}> $arguments
     * @return array{int, int}|null
     */
    private function helper(\Photon\Compiler\Source\KernelSource $source, array $arguments): ?array
    {
        // A call chain that calls each function twice would otherwise take
        // exponential time. A result computed while reporting has passed
        // every check; one computed without may not be reused when reporting.
        $key = $source->function->namespacedName . '|' . json_encode($arguments) . '|' . (int) $this->report;
        if (array_key_exists($key, $this->calls)) {
            return $this->calls[$key];
        }
        return $this->calls[$key] = $this->analyzeCall($source, $arguments);
    }

    /**
     * @param list<array{int, int}> $arguments
     * @return array{int, int}|null
     */
    private function analyzeCall(\Photon\Compiler\Source\KernelSource $source, array $arguments): ?array
    {
        $env = [];
        foreach ($source->function->params as $index => $param) {
            if ($param->var instanceof Expr\Variable && is_string($param->var->name)
                && $param->var->getAttribute('photon.type') === ScalarType::Int64) {
                $env[$param->var->name] = $arguments[$index] ?? self::TOP;
            }
        }
        $saved = [$this->env, $this->returned, $this->file];
        $this->returned = [];
        $this->file = $source->file;
        $this->block($source->function->stmts, $env);
        /** @var list<array{int, int}|null> $returned Filled by the returns of the analyzed body. */
        $returned = $this->returned;
        [$this->env, $this->returned, $this->file] = $saved;
        $range = null;
        foreach ($returned as $each) {
            if ($each === null) {
                return null;
            }
            $range = $range === null ? $each : [min($range[0], $each[0]), max($range[1], $each[1])];
        }
        return $range;
    }

    /**
     * The ranges where a condition has the given truth. Comparisons of an
     * int variable with an int expression bound the variable; !, && and ||
     * combine them. Other conditions leave the ranges unchanged.
     *
     * @param array<string, array{int, int}> $env
     * @return array<string, array{int, int}>
     */
    private function narrow(Expr $condition, array $env, bool $truth): array
    {
        if ($condition instanceof Expr\BooleanNot) {
            return $this->narrow($condition->expr, $env, !$truth);
        }
        if (($condition instanceof Op\BooleanAnd && $truth) || ($condition instanceof Op\BooleanOr && !$truth)) {
            return $this->narrow($condition->right, $this->narrow($condition->left, $env, $truth), $truth);
        }
        if ($condition instanceof Op\BooleanAnd || $condition instanceof Op\BooleanOr) {
            // Either operand decides: keep what both outcomes allow.
            $left = $this->narrow($condition->left, $env, $truth);
            $right = $this->narrow($condition->right, $this->narrow($condition->left, $env, !$truth), $truth);
            return self::joinAll($left, $right);
        }
        $relation = match (true) {
            $condition instanceof Op\Smaller => '<',
            $condition instanceof Op\SmallerOrEqual => '<=',
            $condition instanceof Op\Greater => '>',
            $condition instanceof Op\GreaterOrEqual => '>=',
            $condition instanceof Op\Identical, $condition instanceof Op\Equal => '==',
            $condition instanceof Op\NotIdentical, $condition instanceof Op\NotEqual => '!=',
            default => null,
        };
        if ($relation === null
            || $condition->left->getAttribute('photon.type') !== ScalarType::Int64
            || $condition->right->getAttribute('photon.type') !== ScalarType::Int64) {
            return $env;
        }
        if (!$truth) {
            $relation = ['<' => '>=', '<=' => '>', '>' => '<=', '>=' => '<', '==' => '!=', '!=' => '=='][$relation];
        }
        // The condition was already checked; this pass only reads its ranges.
        $saved = [$this->env, $this->report];
        $this->env = $env;
        $this->report = false;
        $sides = [[$condition->left, $this->range($condition->right), $relation]];
        // b < a bounds a from the other side.
        $mirror = ['<' => '>', '<=' => '>=', '>' => '<', '>=' => '<=', '==' => '==', '!=' => '!='][$relation];
        $sides[] = [$condition->right, $this->range($condition->left), $mirror];
        [$this->env, $this->report] = $saved;
        foreach ($sides as [$variable, $bound, $operator]) {
            if (!$variable instanceof Expr\Variable || !is_string($variable->name) || $bound === null) {
                continue;
            }
            [$low, $high] = $env[$variable->name] ?? self::TOP;
            [$c, $d] = $bound;
            match ($operator) {
                '<' => $high = $d === PHP_INT_MIN ? $high : min($high, $d - 1),
                '<=' => $high = min($high, $d),
                '>' => $low = $c === PHP_INT_MAX ? $low : max($low, $c + 1),
                '>=' => $low = max($low, $c),
                '==' => [$low, $high] = [max($low, $c), min($high, $d)],
                '!=' => null,
            };
            // An empty range means the path is unreachable; keep the old range.
            if ($low <= $high) {
                $env[$variable->name] = [$low, $high];
            }
        }
        return $env;
    }

    /** @return array{int, int}|null The range of an int expression, or null for other types. */
    private function range(Expr $expr): ?array
    {
        $int = $expr->getAttribute('photon.type') === ScalarType::Int64;
        if ($expr instanceof Expr\Variable) {
            return $int && is_string($expr->name) ? $this->env[$expr->name] ?? self::TOP : null;
        }
        if ($expr instanceof Scalar\Int_) {
            return [$expr->value, $expr->value];
        }
        if ($expr instanceof Expr\UnaryMinus) {
            $operand = $this->range($expr->expr);
            if (!$int || $operand === null) {
                return null;
            }
            if ($operand[0] === PHP_INT_MIN) {
                return $this->overflow($expr, '-', $operand);
            }
            return [-$operand[1], -$operand[0]];
        }
        if ($expr instanceof Expr\BitwiseNot) {
            $operand = $this->range($expr->expr) ?? self::TOP;
            return [~$operand[1], ~$operand[0]];
        }
        if ($expr instanceof Expr\BooleanNot) {
            $this->range($expr->expr);
            return null;
        }
        if ($expr instanceof Expr\Cast) {
            $operand = $this->range($expr->expr);
            $type = $expr->expr->getAttribute('photon.type');
            return match (true) {
                !$expr instanceof Expr\Cast\Int_ => null,
                $type === ScalarType::Int64 => $operand,
                $type === ScalarType::Boolean => [0, 1],
                default => self::TOP,
            };
        }
        if ($expr instanceof Expr\Ternary && $expr->if !== null) {
            $this->range($expr->cond);
            $env = $this->env;
            $this->env = $this->narrow($expr->cond, $env, true);
            $then = $this->range($expr->if);
            $this->env = $this->narrow($expr->cond, $env, false);
            $else = $this->range($expr->else);
            $this->env = $env;
            return $int && $then !== null && $else !== null ? [min($then[0], $else[0]), max($then[1], $else[1])] : null;
        }
        if ($expr instanceof Op) {
            $left = $this->range($expr->left);
            $right = $this->range($expr->right);
            return $int && $left !== null && $right !== null ? $this->binary($expr, $left, $right) : null;
        }
        if ($expr instanceof Expr\ArrayDimFetch) {
            if ($expr->dim !== null) {
                $this->range($expr->dim);
            }
            $element = $expr->getAttribute('photon.table');
            return $int ? ($element instanceof IntegerType ? $element->range() : null) ?? self::TOP : null;
        }
        if ($expr instanceof Expr\FuncCall) {
            $arguments = [];
            foreach ($expr->getArgs() as $arg) {
                $arguments[] = $this->range($arg->value) ?? self::TOP;
            }
            $helper = $expr->getAttribute('photon.helper');
            if ($helper instanceof \Photon\Compiler\Source\KernelSource) {
                $range = $this->helper($helper, $arguments);
                return $int ? $range : null;
            }
            $name = $expr->getAttribute('photon.builtin');
            return $int && is_string($name) ? self::call($name, $arguments) : null;
        }
        return null;
    }

    /**
     * @param array{int, int} $left
     * @param array{int, int} $right
     * @return array{int, int}
     */
    private function binary(Op $op, array $left, array $right): array
    {
        [$a, $b] = $left;
        [$c, $d] = $right;
        if ($op instanceof Op\Plus || $op instanceof Op\Minus || $op instanceof Op\Mul) {
            // PHP returns a float for an int result that overflows.
            /** @var list<int|float> $candidates */
            $candidates = match (true) {
                $op instanceof Op\Plus => [$a + $c, $b + $d],
                $op instanceof Op\Minus => [$a - $d, $b - $c],
                default => [$a * $c, $a * $d, $b * $c, $b * $d],
            };
            foreach ($candidates as $candidate) {
                if (!is_int($candidate)) {
                    return $this->overflow($op, $op->getOperatorSigil(), $left, $right);
                }
            }
            /** @var non-empty-list<int> $candidates */
            return [min($candidates), max($candidates)];
        }
        return match (true) {
            $op instanceof Op\BitwiseAnd => match (true) {
                $a >= 0 && $c >= 0 => [0, min($b, $d)],
                $a >= 0 => [0, $b],
                $c >= 0 => [0, $d],
                default => self::TOP,
            },
            $op instanceof Op\BitwiseOr => $a >= 0 && $c >= 0 ? [max($a, $c), self::mask(max($b, $d))] : self::TOP,
            $op instanceof Op\BitwiseXor => $a >= 0 && $c >= 0 ? [0, self::mask(max($b, $d))] : self::TOP,
            $op instanceof Op\ShiftLeft => self::shiftLeft($left, $right),
            $op instanceof Op\ShiftRight => self::shiftRight($left, $right),
            $op instanceof Op\Mod => self::remainder($left, $right),
            default => self::TOP,
        };
    }

    /**
     * @param array{int, int} $value
     * @param array{int, int} $amount
     * @return array{int, int}
     */
    private static function shiftLeft(array $value, array $amount): array
    {
        $low = max(0, $amount[0]);
        $high = $amount[1];
        if ($high < 0 || $high > 62 || $value[0] < 0) {
            return self::TOP;
        }
        // Exact when the largest value keeps all its bits.
        if ((($value[1] << $high) >> $high) !== $value[1]) {
            return self::TOP;
        }
        return [$value[0] << $low, $value[1] << max($low, $high)];
    }

    /**
     * @param array{int, int} $value
     * @param array{int, int} $amount
     * @return array{int, int}
     */
    private static function shiftRight(array $value, array $amount): array
    {
        // Shifts by 64 or more act like shifts by 63.
        $low = min(63, max(0, $amount[0]));
        $high = min(63, max(0, $amount[1]));
        return [
            min($value[0] >> $low, $value[0] >> $high),
            max($value[1] >> $low, $value[1] >> $high),
        ];
    }

    /**
     * @param array{int, int} $value
     * @param array{int, int} $divisor
     * @return array{int, int}
     */
    private static function remainder(array $value, array $divisor): array
    {
        if ($divisor[0] === PHP_INT_MIN) {
            return [max($value[0], -PHP_INT_MAX), min($value[1], PHP_INT_MAX)];
        }
        // |a % b| < |b|, with the sign of a.
        $bound = max(abs($divisor[0]), abs($divisor[1])) - 1;
        if ($bound < 0) {
            return [0, 0];
        }
        return match (true) {
            $value[0] >= 0 => [0, min($value[1], $bound)],
            $value[1] <= 0 => [max($value[0], -$bound), 0],
            default => [max($value[0], -$bound), min($value[1], $bound)],
        };
    }

    /**
     * @param list<array{int, int}> $arguments
     * @return array{int, int}
     */
    private static function call(string $name, array $arguments): array
    {
        $first = $arguments[0] ?? self::TOP;
        $second = $arguments[1] ?? self::TOP;
        return match (true) {
            str_starts_with($name, 'photon\u8\\') => [0, 0xFF],
            str_starts_with($name, 'photon\u32\\') => [0, 0xFFFFFFFF],
            $name === 'photon\u64\shr' => $second[0] >= 1 ? [0, PHP_INT_MAX >> min(63, $second[0] - 1)] : self::TOP,
            // Results lie below the modulus, read as unsigned.
            str_starts_with($name, 'photon\mod\\') => ($arguments[2] ?? self::TOP)[0] >= 1
                ? [0, ($arguments[2] ?? self::TOP)[1] - 1]
                : self::TOP,
            $name === 'photon\ct\select' => [min($second[0], ($arguments[2] ?? self::TOP)[0]), max($second[1], ($arguments[2] ?? self::TOP)[1])],
            $name === 'intdiv' => self::quotient($first, $second),
            default => self::TOP,
        };
    }

    /**
     * @param array{int, int} $value
     * @param array{int, int} $divisor
     * @return array{int, int}
     */
    private static function quotient(array $value, array $divisor): array
    {
        if ($value[0] >= 0 && $divisor[0] > 0) {
            return [intdiv($value[0], $divisor[1]), intdiv($value[1], $divisor[0])];
        }
        // |a / b| <= |a| / min |b|, and |PHP_INT_MIN| exceeds PHP_INT_MAX by one.
        $smallest = $divisor[0] > 0 ? $divisor[0] : ($divisor[1] < 0 ? -max($divisor[1], -PHP_INT_MAX) : 1);
        $largest = max($value[0] === PHP_INT_MIN ? PHP_INT_MAX : abs($value[0]), abs($value[1]));
        if ($value[0] === PHP_INT_MIN && $smallest === 1) {
            // Dividing by one keeps PHP_INT_MIN, and adding one below would yield a float.
            return self::TOP;
        }
        $magnitude = min(PHP_INT_MAX, intdiv($largest, $smallest) + ($value[0] === PHP_INT_MIN ? 1 : 0));
        return [-$magnitude, $magnitude];
    }

    /** The smallest 2^k - 1 that is at least $value, for $value >= 0. */
    private static function mask(int $value): int
    {
        $mask = 0;
        while ($mask < $value) {
            $mask = ($mask << 1) | 1;
        }
        return $mask;
    }

    /**
     * @param array<string, array{int, int}> $left
     * @param array<string, array{int, int}> $right
     * @return array<string, array{int, int}>
     */
    private static function joinAll(array $left, array $right): array
    {
        $joined = [];
        foreach ($left as $name => $range) {
            if (isset($right[$name])) {
                $joined[$name] = [min($range[0], $right[$name][0]), max($range[1], $right[$name][1])];
            }
        }
        ksort($joined);
        return $joined;
    }

    /**
     * @param array{int, int} ...$operands
     * @return array{int, int}
     */
    private function overflow(Expr $expr, string $operator, array ...$operands): array
    {
        if (!$this->report) {
            return self::TOP;
        }
        $ranges = implode(' and ', array_map(static fn (array $r): string => "[$r[0], $r[1]]", $operands));
        throw new TypeMismatchException(
            'PHT2004',
            $this->file,
            $expr->getStartLine(),
            "Integer $operator may overflow to float with operands in $ranges; narrow the operands with a mask "
                . 'or #[UInt32]-style parameter ranges, or use the wrapping functions in Photon\u64',
        );
    }
}
