<?php

declare(strict_types=1);

namespace Photon\Compiler\Semantic;

use PhpParser\Node\Expr\FuncCall;
use PhpParser\Node\Expr\Variable;
use PhpParser\Node\Name;
use PhpParser\Node\Stmt\Return_;
use PhpParser\NodeFinder;
use Photon\Attributes\ConstantTime;
use Photon\Attributes\Output;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Attributes\Int32;
use Photon\Attributes\NotSecret;
use Photon\Attributes\Range;
use Photon\Attributes\Secret;
use Photon\Attributes\Table;
use Photon\Attributes\UInt16;
use Photon\Attributes\UInt32;
use Photon\Attributes\UInt8;
use Photon\Attributes\Kernel;
use Photon\Compiler\Source\KernelSource;
use Photon\Exception\SemanticException;
use Photon\Exception\UnsupportedSyntaxException;

final class Analyzer
{
    /** Range attribute class => its inclusive bounds. */
    private const RANGES = [
        UInt8::class => [0, 0xFF],
        UInt16::class => [0, 0xFFFF],
        UInt32::class => [0, 0xFFFFFFFF],
        Int32::class => [-0x80000000, 0x7FFFFFFF],
    ];

    /** Read #[Output(FloatType::X)] or #[Table(IntegerType::X)], positional or named type. */
    private static function elementType(KernelSource $source, \PhpParser\Node\Attribute $attribute, string $name): FloatType|IntegerType
    {
        $argument = $attribute->args[0] ?? null;
        $value = $argument?->value;
        if (
            count($attribute->args) === 1
            && $argument !== null
            && ($argument->name === null || $argument->name->toString() === 'type')
            && $value instanceof \PhpParser\Node\Expr\ClassConstFetch
            && $value->class instanceof \PhpParser\Node\Name
            && $value->name instanceof \PhpParser\Node\Identifier
        ) {
            $enum = $value->class->toString();
            $cases = match (strtolower(ltrim($enum, '\\'))) {
                'photon\\memory\\floattype' => FloatType::cases(),
                'photon\\memory\\integertype' => IntegerType::cases(),
                default => [],
            };
            foreach ($cases as $case) {
                if ($case->name === $value->name->toString()) {
                    return $case;
                }
            }
        }
        throw new SemanticException(
            'PHT1002',
            $source->file,
            $attribute->getStartLine(),
            "Expected #[$name] with a FloatType or IntegerType case",
        );
    }

    public function validate(KernelSource $source): void
    {
        $function = $source->function;
        $file = $source->file;
        $line = $function->getStartLine();
        $kernel = 0;
        $constant = false;
        $output = null;
        foreach ($function->attrGroups as $group) {
            foreach ($group->attrs as $attribute) {
                $name = (string) $attribute->name;
                if (strcasecmp($name, Kernel::class) === 0 && $attribute->args === []) {
                    ++$kernel;
                } elseif (strcasecmp($name, ConstantTime::class) === 0 && $attribute->args === [] && !$constant) {
                    $constant = true;
                } elseif (strcasecmp($name, Output::class) === 0 && $output === null) {
                    $output = self::elementType($source, $attribute, 'Output');
                } else {
                    $kernel = 2;
                }
            }
        }
        if ($kernel !== 1) {
            throw new SemanticException('PHT1002', $file, $line, 'Expected #[Kernel] without arguments and at most one #[ConstantTime] and #[Output]');
        }
        $function->setAttribute('photon.output', $output);
        if ($function->byRef || !$function->params) {
            throw new SemanticException('PHT1003', $file, $line, 'Expected parameters and a value return');
        }
        $names = [];
        $secret = [];
        $public = [];
        foreach ($function->params as $param) {
            if ($param->byRef || $param->variadic || $param->default !== null
                || !$param->var instanceof Variable || !is_string($param->var->name) || isset($names[$param->var->name])) {
                throw new SemanticException('PHT1003', $file, $param->getStartLine(), 'Expected distinct plain parameters');
            }
            $name = $param->var->name;
            $names[$name] = true;
            [$secrecy, $range, $table] = $this->parameterAttributes($source, $param);
            if ($secrecy === Secret::class) {
                $secret[] = $name;
            } elseif ($secrecy === NotSecret::class) {
                $public[] = $name;
            }
            if ($range !== null) {
                $param->setAttribute('photon.range', $range);
            }
            if ($table !== null) {
                $param->setAttribute('photon.table', $table);
            }
        }
        if ($constant || $secret !== []) {
            // #[ConstantTime] makes every parameter secret unless marked
            // #[NotSecret]. Without it, only #[Secret] parameters are secret.
            $function->setAttribute('photon.public', $constant
                ? $public
                : array_values(array_diff(array_keys($names), $secret)));
        } elseif ($public !== []) {
            throw new SemanticException('PHT1002', $file, $line, '#[NotSecret] requires #[ConstantTime] or a #[Secret] parameter');
        }
        if (!self::returns($function->stmts)) {
            throw new SemanticException('PHT1004', $file, $function->getEndLine(), 'Expected a return value at the end of every path');
        }
        foreach ((new NodeFinder())->findInstanceOf($function->stmts, FuncCall::class) as $call) {
            $this->resolveCall($source, $call);
        }
    }

    /**
     * Whether every path through the statements ends with a return: a
     * final return, or a final if with an else whose branches all return.
     *
     * @param array<\PhpParser\Node\Stmt> $statements
     */
    private static function returns(array $statements): bool
    {
        $last = $statements[array_key_last($statements) ?? 0] ?? null;
        if ($last instanceof Return_) {
            return true;
        }
        if (!$last instanceof \PhpParser\Node\Stmt\If_ || $last->else === null) {
            return false;
        }
        foreach ([$last, ...$last->elseifs, $last->else] as $branch) {
            if (!self::returns($branch->stmts)) {
                return false;
            }
        }
        return true;
    }

    /**
     * @return array{?string, ?array{int, int}, FloatType|IntegerType|null} The secrecy attribute class, the declared range and the table element type.
     */
    private function parameterAttributes(KernelSource $source, \PhpParser\Node\Param $param): array
    {
        $secrecy = null;
        $range = null;
        $table = null;
        $line = $param->getStartLine();
        foreach ($param->attrGroups as $group) {
            foreach ($group->attrs as $attribute) {
                $name = ltrim((string) $attribute->name, '\\');
                $class = null;
                foreach ([Secret::class, NotSecret::class, Table::class, Range::class, ...array_keys(self::RANGES)] as $candidate) {
                    if (strcasecmp($name, $candidate) === 0) {
                        $class = $candidate;
                    }
                }
                if ($class === Secret::class || $class === NotSecret::class) {
                    if ($secrecy !== null || $attribute->args !== []) {
                        throw new SemanticException('PHT1003', $source->file, $line, 'Expected one #[Secret] or #[NotSecret] without arguments');
                    }
                    $secrecy = $class;
                } elseif ($class === Table::class && $table === null) {
                    $table = self::elementType($source, $attribute, 'Table');
                } elseif ($class !== null && $class !== Table::class && $range === null) {
                    $range = $class === Range::class ? $this->rangeArguments($source, $attribute) : self::RANGES[$class];
                    if ($class !== Range::class && $attribute->args !== []) {
                        throw new SemanticException('PHT1003', $source->file, $line, 'Expected a range attribute without arguments');
                    }
                } else {
                    throw new SemanticException('PHT1003', $source->file, $line, "Unsupported parameter attribute $name");
                }
            }
        }
        if ($range !== null && $table !== null) {
            throw new SemanticException('PHT1003', $source->file, $line, 'A #[Table] parameter takes no range attribute');
        }
        return [$secrecy, $range, $table];
    }

    /** @return array{int, int} */
    private function rangeArguments(KernelSource $source, \PhpParser\Node\Attribute $attribute): array
    {
        $values = [];
        foreach ($attribute->args as $index => $argument) {
            $key = $argument->name?->toString() ?? ($index === 0 ? 'min' : 'max');
            $value = $argument->value;
            $negative = $value instanceof \PhpParser\Node\Expr\UnaryMinus;
            if ($negative) {
                $value = $value->expr;
            }
            if (!in_array($key, ['min', 'max'], true) || isset($values[$key]) || !$value instanceof \PhpParser\Node\Scalar\Int_) {
                break;
            }
            $values[$key] = $negative ? -$value->value : $value->value;
        }
        if (count($values) !== 2 || count($attribute->args) !== 2 || !isset($values['min'], $values['max'])
            || $values['min'] > $values['max']) {
            throw new SemanticException('PHT1003', $source->file, $attribute->getStartLine(), 'Expected #[Range(min, max)] with int literals and min <= max');
        }
        return [$values['min'], $values['max']];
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
