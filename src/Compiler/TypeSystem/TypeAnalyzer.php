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
            if (!$param->type instanceof Identifier || strtolower($param->type->name) !== 'float'
                || !$param->var instanceof Variable) {
                throw new TypeMismatchException('PHT2001', $source->file, $param->getStartLine(), 'Expected float parameter');
            }
            $scope[$expressions->variable($param->var)] = ScalarType::Float64;
            $param->var->setAttribute('photon.type', ScalarType::Float64);
        }
        $returns = self::returnType($function->returnType)
            ?? throw new TypeMismatchException('PHT2001', $source->file, $function->getStartLine(), 'Expected float or bool return type');
        $body = $function->stmts;
        $return = array_pop($body);
        if (!$return instanceof \PhpParser\Node\Stmt\Return_ || !$return->expr) {
            throw new \LogicException('Semantic validation must precede type checking');
        }
        $flow = new FlowAnalyzer($source->file, $expressions);
        $scope = $flow->block($body, $scope);
        $expressions->expect($return, $expressions->infer($return->expr, $scope), $returns);
    }

    /** Float kernels compute values. Bool kernels are predicates for filters. */
    public static function returnType(?\PhpParser\Node $type): ?ScalarType
    {
        return match ($type instanceof Identifier ? strtolower($type->name) : null) {
            'float' => ScalarType::Float64,
            'bool' => ScalarType::Boolean,
            default => null,
        };
    }
}
