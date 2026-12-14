<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

use PhpParser\Node\Expr\FuncCall;
use PhpParser\Node\Expr\Variable;
use PhpParser\Node\Name;
use PhpParser\Node\Stmt\Return_;
use PhpParser\NodeFinder;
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
        $attribute = $function->attrGroups[0]->attrs[0] ?? null;
        if (count($function->attrGroups) !== 1 || count($function->attrGroups[0]->attrs) !== 1
            || !$attribute || strcasecmp((string) $attribute->name, Kernel::class) !== 0 || $attribute->args !== []) {
            throw new SemanticException('PHT1002', $file, $line, 'Expected only #[Kernel] without arguments');
        }
        if ($function->byRef || !$function->params) {
            throw new SemanticException('PHT1003', $file, $line, 'Expected parameters and a value return');
        }
        $names = [];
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
