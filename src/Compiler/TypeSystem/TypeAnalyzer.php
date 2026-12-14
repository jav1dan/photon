<?php

declare(strict_types=1);

namespace Photon\Compiler\TypeSystem;

use PhpParser\Node\Expr\Variable;
use PhpParser\Node\Identifier;
use Photon\Compiler\Source\KernelSource;
use Photon\Exception\TypeMismatchException;

final class TypeAnalyzer
{
    public function check(KernelSource $source): void
    {
        $function = $source->function;
        $expressions = new ExpressionAnalyzer($source->file);
        $scope = [];
        foreach ($function->params as $param) {
            $type = self::parameterType($param->type);
            if ($type === null || !$param->var instanceof Variable) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), 'Expected float or int parameter');
            }
            if ($type !== ScalarType::Int64 && $param->getAttribute('photon.range') !== null) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), 'Range attributes require an int parameter');
            }
            $scope[$expressions->variable($param->var)] = $type;
            $param->var->setAttribute('photon.type', $type);
        }
        $returns = self::returnType($function->returnType)
            ?? throw new TypeMismatchException('PHT2001', $source->file, $function->getStartLine(), 'Expected float, int or bool return type');
        // A backend owns buffers of one element type, so kernels are float or integer throughout.
        $kinds = array_unique(array_map(static fn (ScalarType $type): string => $type->name, $scope));
        if (count($kinds) > 1) {
            throw new TypeMismatchException('PHT2001', $source->file, $function->getStartLine(), 'Expected all float or all int parameters');
        }
        if ($returns !== ScalarType::Boolean && $kinds !== [] && $returns->name !== reset($kinds)) {
            throw new TypeMismatchException(
                'PHT2001',
                $source->file,
                $function->getStartLine(),
                'Expected a ' . ($returns === ScalarType::Int64 ? 'float' : 'int') . ' or bool return type for these parameters',
            );
        }
        $body = $function->stmts;
        $return = array_pop($body);
        if (!$return instanceof \PhpParser\Node\Stmt\Return_ || !$return->expr) {
            throw new \LogicException('Semantic validation must precede type checking');
        }
        $flow = new FlowAnalyzer($source->file, $expressions);
        $scope = $flow->block($body, $scope);
        $expressions->expect($return, $expressions->infer($return->expr, $scope), $returns);
        (new RangeAnalyzer($source->file))->check($function);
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
