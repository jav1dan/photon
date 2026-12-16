<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

use PhpParser\Node;
use PhpParser\Node\Expr;
use PhpParser\Node\Expr\BinaryOp;
use PhpParser\Node\Stmt;
use PhpParser\NodeFinder;
use Photon\Compiler\Source\KernelSource;
use Photon\Exception\SemanticException;

/**
 * Source checks for #[ConstantTime] kernels. Parameters are secret unless
 * listed as public, and every value computed from a secret is secret.
 * Branches, short-circuit operators, division, shift amounts, moduli and
 * float math functions must not depend on secrets. Every thread reads its
 * own buffer elements, and table indexes must be public, so memory
 * addresses never depend on secrets. The PTX check repeats the analysis on
 * the generated code.
 */
final class ConstantTimeChecker
{
    /** Argument positions that must be public, by intrinsic. */
    private const PUBLIC_ARGUMENTS = [
        'photon\u64\shr' => [1],
        'photon\mod\add' => [2],
        'photon\mod\sub' => [2],
        'photon\mod\mul' => [2],
        'photon\mod\pow' => [2],
    ];

    /** @var array<string, true> */
    private array $secrets = [];
    /** @var array<string, true> Called functions already checked, by function and argument secrecy. */
    private array $checked = [];

    public function check(KernelSource $source): void
    {
        $function = $source->function;
        $public = $function->getAttribute('photon.public');
        if (!is_array($public)) {
            return;
        }
        $secret = [];
        foreach ($function->params as $param) {
            $secret[] = !($param->var instanceof Expr\Variable && in_array($param->var->name, $public, true));
        }
        $this->inspectFunction($source, $secret);
    }

    /**
     * Check a kernel, or a function it calls, whose parameters are secret
     * as listed. A called function is checked at each call with the
     * secrecy of its arguments, as if inlined; its result counts as secret
     * when any argument is.
     *
     * @param list<bool> $secret
     */
    private function inspectFunction(KernelSource $source, array $secret): void
    {
        $function = $source->function;
        $this->secrets = [];
        foreach ($function->params as $index => $param) {
            if (($secret[$index] ?? true) && $param->var instanceof Expr\Variable && is_string($param->var->name)) {
                $this->secrets[$param->var->name] = true;
            }
        }
        // Loops and branches can carry a secret into a variable assigned
        // earlier in the source, so repeat until no variable changes.
        do {
            $count = count($this->secrets);
            $this->propagate($function->stmts);
        } while (count($this->secrets) !== $count);
        $finder = new NodeFinder();
        foreach ($finder->find($function->stmts, static fn (Node $node): bool => true) as $node) {
            $this->inspect($source, $node);
        }
    }

    /** @param array<Stmt> $statements */
    private function propagate(array $statements): void
    {
        foreach ((new NodeFinder())->findInstanceOf($statements, Expr\Assign::class) as $assign) {
            $this->taint($assign->var, $this->secret($assign->expr));
        }
        foreach ((new NodeFinder())->findInstanceOf($statements, Expr\AssignOp::class) as $assign) {
            $this->taint($assign->var, $this->secret($assign->expr));
        }
    }

    private function taint(Expr $target, bool $secret): void
    {
        if ($secret && $target instanceof Expr\Variable && is_string($target->name)) {
            $this->secrets[$target->name] = true;
        }
    }

    private function secret(Node $node): bool
    {
        if ($node instanceof Expr\Variable) {
            return is_string($node->name) && isset($this->secrets[$node->name]);
        }
        foreach ((new NodeFinder())->findInstanceOf([$node], Expr\Variable::class) as $variable) {
            if (is_string($variable->name) && isset($this->secrets[$variable->name])) {
                return true;
            }
        }
        return false;
    }

    private function inspect(KernelSource $source, Node $node): void
    {
        $fail = static function (string $code, string $message) use ($source, $node): never {
            throw new SemanticException($code, $source->file, $node->getStartLine(), "Constant-time kernel: $message");
        };
        if (($node instanceof Stmt\If_ || $node instanceof Stmt\ElseIf_) && $this->secret($node->cond)) {
            $fail('PHT5001', 'the condition depends on secret data; use Photon\ct\select()');
        }
        if ($node instanceof Expr\Cast\Int_ && $node->expr->getAttribute('photon.type') === \Photon\Compiler\TypeSystem\ScalarType::Float64
            && $this->secret($node->expr)) {
            $fail('PHT5002', '(int) of a secret float branches on its magnitude');
        }
        if ($node instanceof Expr\Ternary && $this->secret($node->cond)) {
            $fail('PHT5001', 'the ternary condition depends on secret data; use Photon\ct\select()');
        }
        if (($node instanceof BinaryOp\BooleanAnd || $node instanceof BinaryOp\BooleanOr) && $this->secret($node)) {
            $fail('PHT5001', $node->getOperatorSigil() . ' on secret data short-circuits; use Photon\ct\select()');
        }
        if (($node instanceof BinaryOp\Div || $node instanceof BinaryOp\Mod
            || $node instanceof Expr\AssignOp\Div || $node instanceof Expr\AssignOp\Mod) && $this->secret($node)) {
            $fail('PHT5002', 'division takes data-dependent time on secret operands');
        }
        if (($node instanceof BinaryOp\ShiftLeft || $node instanceof BinaryOp\ShiftRight) && $this->secret($node->right)) {
            $fail('PHT5003', 'the shift amount depends on secret data');
        }
        if (($node instanceof Expr\AssignOp\ShiftLeft || $node instanceof Expr\AssignOp\ShiftRight) && $this->secret($node->expr)) {
            $fail('PHT5003', 'the shift amount depends on secret data');
        }
        if ($node instanceof Expr\ArrayDimFetch && $node->dim !== null && $this->secret($node->dim)) {
            $fail('PHT5004', 'the table index depends on secret data, and the address reaches the cache');
        }
        if (!$node instanceof Expr\FuncCall) {
            return;
        }
        $helper = $node->getAttribute('photon.helper');
        if ($helper instanceof KernelSource) {
            $secret = array_values(array_map(fn ($argument): bool => $this->secret($argument->value), $node->getArgs()));
            $key = $helper->function->namespacedName . '|' . implode('', array_map(intval(...), $secret));
            if (!isset($this->checked[$key])) {
                $child = new self();
                $child->checked = &$this->checked;
                $child->inspectFunction($helper, $secret);
                $this->checked[$key] = true;
            }
            return;
        }
        $name = $node->getAttribute('photon.builtin');
        if (!is_string($name)) {
            return;
        }
        $arguments = $node->getArgs();
        if ($name === 'intdiv' && $this->secret($node)) {
            $fail('PHT5002', 'division takes data-dependent time on secret operands');
        }
        if (!isset(IntegerFunctions::SIGNATURES[$name]) && $this->secret($node)) {
            $fail('PHT5002', "$name may branch on secret arguments");
        }
        foreach (self::PUBLIC_ARGUMENTS[$name] ?? [] as $index) {
            if (isset($arguments[$index]) && $this->secret($arguments[$index]->value)) {
                $fail('PHT5003', "argument " . ($index + 1) . " of $name must be public");
            }
        }
    }
}
