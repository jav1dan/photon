<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

use PhpParser\Node\Expr\FuncCall;
use PhpParser\Node\Expr\Variable;
use PhpParser\Node\Name;
use PhpParser\Node\Stmt\Return_;
use PhpParser\NodeFinder;
use Photon\Attributes\ConstantTime;
use Photon\Attributes\Kernel;
use Photon\Compiler\Source\KernelSource;
use Photon\Exception\SemanticException;
use Photon\Exception\UnsupportedSyntaxException;

final class Analyzer
{
    public function validate(KernelSource $source): void
    {
        $function = $source->function;
        $file = $source->file;
        $line = $function->getStartLine();
        $kernel = 0;
        $public = null;
        foreach ($function->attrGroups as $group) {
            foreach ($group->attrs as $attribute) {
                if (strcasecmp((string) $attribute->name, Kernel::class) === 0 && $attribute->args === []) {
                    ++$kernel;
                } elseif (strcasecmp((string) $attribute->name, ConstantTime::class) === 0 && $public === null) {
                    $public = $this->publicNames($source, $attribute);
                } else {
                    $kernel = 2;
                }
            }
        }
        if ($kernel !== 1) {
            throw new SemanticException('PHT1002', $file, $line, 'Expected #[Kernel] without arguments and at most #[ConstantTime]');
        }
        if ($function->byRef || !$function->params) {
            throw new SemanticException('PHT1003', $file, $line, 'Expected parameters and a value return');
        }
        $names = [];
        foreach ($public ?? [] as $name) {
            $known = array_filter($function->params, static fn ($param): bool
                => $param->var instanceof Variable && $param->var->name === $name);
            if ($known === []) {
                throw new SemanticException('PHT1002', $file, $line, "Unknown public parameter \$$name");
            }
        }
        if ($public !== null) {
            $function->setAttribute('photon.public', $public);
        }
        foreach ($function->params as $param) {
            if ($param->byRef || $param->variadic || $param->default !== null || $param->attrGroups !== []
                || !$param->var instanceof Variable || !is_string($param->var->name) || isset($names[$param->var->name])) {
                throw new SemanticException('PHT1003', $file, $param->getStartLine(), 'Expected distinct plain parameters');
            }
            $names[$param->var->name] = true;
        }
        $last = $function->stmts[array_key_last($function->stmts)] ?? null;
        if (!$last instanceof Return_ || !$last->expr) {
            throw new SemanticException('PHT1004', $file, $function->getEndLine(), 'Expected a final return value');
        }
        foreach ((new NodeFinder())->findInstanceOf($function->stmts, FuncCall::class) as $call) {
            $this->resolveCall($source, $call);
        }
    }

    /** @return list<string> Parameter names that ConstantTime lists as public. */
    private function publicNames(KernelSource $source, \PhpParser\Node\Attribute $attribute): array
    {
        $line = $attribute->getStartLine();
        if ($attribute->args === []) {
            return [];
        }
        $argument = $attribute->args[0];
        $names = [];
        if (count($attribute->args) === 1 && ($argument->name === null || $argument->name->toString() === 'public')
            && $argument->value instanceof \PhpParser\Node\Expr\Array_) {
            foreach ($argument->value->items as $item) {
                if ($item->key !== null || $item->byRef || $item->unpack
                    || !$item->value instanceof \PhpParser\Node\Scalar\String_) {
                    break;
                }
                $names[] = $item->value->value;
            }
            if (count($names) === count($argument->value->items)) {
                return array_values(array_unique($names));
            }
        }
        throw new SemanticException('PHT1002', $source->file, $line, 'Expected #[ConstantTime(public: [names])] with string literals');
    }

    private function resolveCall(KernelSource $source, FuncCall $call): void
    {
        $name = $call->name;
        $line = $call->getStartLine();
        if (!$name instanceof Name || $call->isFirstClassCallable()) {
            throw new UnsupportedSyntaxException('PHT1010', $source->file, $line, 'Expected a direct math call');
        }
        $global = strtolower((string) $name);
        // Qualified and imported names are already resolved to Photon\...
        if (isset(IntegerFunctions::SIGNATURES[$global]) && str_starts_with($global, 'photon\\')) {
            if (isset($source->declarations[$global]) || !function_exists($global)) {
                throw new SemanticException('PHT1010', $source->file, $line, "Unsupported function $name");
            }
            $arity = count(IntegerFunctions::SIGNATURES[$global][0]);
            $this->checkArguments($source, $call, (string) $name, $arity, $arity);
            $call->setAttribute('photon.builtin', $global);
            return;
        }
        $qualified = $name->getAttribute('namespacedName');
        $local = $qualified instanceof Name ? strtolower((string) $qualified) : '';
        if (($local !== '' && (isset($source->declarations[$local]) || function_exists($local)))
            || !(isset(MathFunctions::ARITY[$global]) || $global === 'intdiv') || isset($source->declarations[$global])
            || !function_exists($global) || !(new \ReflectionFunction($global))->isInternal()) {
            throw new SemanticException('PHT1010', $source->file, $line, "Unsupported function $name");
        }
        [$minimum, $maximum] = MathFunctions::ARITY[$global] ?? [2, 2];
        $this->checkArguments($source, $call, (string) $name, $minimum, $maximum);
        $call->setAttribute('photon.builtin', $global);
    }

    private function checkArguments(KernelSource $source, FuncCall $call, string $name, int $minimum, ?int $maximum): void
    {
        $line = $call->getStartLine();
        if (count($call->args) < $minimum || ($maximum !== null && count($call->args) > $maximum)) {
            throw new SemanticException('PHT1011', $source->file, $line, "Wrong argument count for $name");
        }
        foreach ($call->getArgs() as $arg) {
            if ($arg->byRef || $arg->unpack || $arg->name !== null) {
                throw new SemanticException('PHT1011', $source->file, $line, 'Expected positional arguments');
            }
        }
    }
}
