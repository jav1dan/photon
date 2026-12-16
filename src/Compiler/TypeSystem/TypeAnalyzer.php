<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

use PhpParser\Node\Expr\Variable;
use PhpParser\Node\Identifier;
use Photon\Compiler\Source\KernelSource;
use Photon\Exception\TypeMismatchException;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

final class TypeAnalyzer
{
    public function check(KernelSource $source): void
    {
        $function = $source->function;
        $tables = [];
        foreach ($function->params as $param) {
            $table = $param->getAttribute('photon.table');
            if (!$table instanceof FloatType && !$table instanceof IntegerType) {
                continue;
            }
            if (!$param->type instanceof Identifier || strtolower($param->type->name) !== 'array'
                || !$param->var instanceof Variable || !is_string($param->var->name)) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), 'A #[Table] parameter must be declared as array');
            }
            $tables[$param->var->name] = $table;
        }
        $expressions = new ExpressionAnalyzer($source->file, $tables, $this->helper(...));
        $scope = [];
        foreach ($function->params as $param) {
            if ($param->var instanceof Variable && is_string($param->var->name) && isset($tables[$param->var->name])) {
                continue;
            }
            $type = self::parameterType($param->type);
            if ($type === null || !$param->var instanceof Variable) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), 'Expected float or int parameter, or an array with #[Table]');
            }
            if ($type !== ScalarType::Int64 && $param->getAttribute('photon.index') !== null) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), '#[Row] and #[Column] require an int parameter');
            }
            if ($type !== ScalarType::Int64 && $param->getAttribute('photon.range') !== null) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), 'Range attributes require an int parameter');
            }
            $scope[$expressions->variable($param->var)] = $type;
            $param->var->setAttribute('photon.type', $type);
        }
        $returns = self::returnType($function->returnType)
            ?? throw new TypeMismatchException('PHT2001', $source->file, $function->getStartLine(), 'Expected float, int or bool return type');
        $output = $function->getAttribute('photon.output');
        if (
            ($output instanceof IntegerType && $returns === ScalarType::Float64)
            || ($output instanceof FloatType && $returns === ScalarType::Int64)
        ) {
            throw new TypeMismatchException(
                'PHT2001',
                $source->file,
                $function->getStartLine(),
                $returns === ScalarType::Int64 ? 'An int result requires an IntegerType output' : 'A float result requires a FloatType output',
            );
        }
        if ((new FlowAnalyzer($source->file, $expressions, $returns))->block($function->stmts, $scope) !== null) {
            throw new \LogicException('Semantic validation must precede type checking');
        }
        (new RangeAnalyzer($source->file))->check($function);
    }

    /**
     * Type-check a called user function once and return its parameter and
     * return types. Its ranges are checked at each call, with the ranges of
     * the arguments.
     *
     * @return array{list<ScalarType>, ScalarType}
     */
    private function helper(KernelSource $source): array
    {
        $function = $source->function;
        $signature = $function->getAttribute('photon.signature');
        if (is_array($signature)) {
            /** @var array{list<ScalarType>, ScalarType} $signature */
            return $signature;
        }
        $expressions = new ExpressionAnalyzer($source->file, [], $this->helper(...));
        $scope = [];
        $parameters = [];
        foreach ($function->params as $param) {
            $type = self::parameterType($param->type);
            if ($type === null || !$param->var instanceof Variable || !is_string($param->var->name)) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), 'Expected float or int parameter');
            }
            $scope[$param->var->name] = $type;
            $param->var->setAttribute('photon.type', $type);
            $parameters[] = $type;
        }
        $returns = self::returnType($function->returnType)
            ?? throw new TypeMismatchException('PHT2001', $source->file, $function->getStartLine(), 'Expected float, int or bool return type');
        if ((new FlowAnalyzer($source->file, $expressions, $returns))->block($function->stmts, $scope) !== null) {
            throw new \LogicException('Semantic validation must precede type checking');
        }
        $signature = [$parameters, $returns];
        $function->setAttribute('photon.signature', $signature);
        return $signature;
    }

    public static function parameterType(?\PhpParser\Node $type): ?ScalarType
    {
        return match ($type instanceof Identifier ? strtolower($type->name) : null) {
            'float' => ScalarType::Float64,
            'int' => ScalarType::Int64,
            default => null,
        };
    }

    /** Float and int kernels compute values. Bool kernels are predicates for filters. */
    public static function returnType(?\PhpParser\Node $type): ?ScalarType
    {
        return $type instanceof Identifier && strtolower($type->name) === 'bool'
            ? ScalarType::Boolean
            : self::parameterType($type);
    }
}
