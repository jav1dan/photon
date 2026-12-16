<?php

declare(strict_types=1);

namespace Photon\Compiler\Lowering;

use Photon\Compiler\Frontend;
use Photon\Compiler\IR\KernelFunction;
use Photon\Compiler\IR\Parameter;
use Photon\Compiler\IR\Position;
use Photon\Compiler\Source\KernelSource;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Compiler\TypeSystem\TypeAnalyzer;
use PhpParser\Node\Expr\Variable;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;

final readonly class Compiler
{
    public function __construct(private Frontend $frontend = new Frontend())
    {
    }

    public function compile(string $name): KernelFunction
    {
        return $this->lower($this->frontend->analyze($name));
    }

    public function compileFile(string $file, string $name): KernelFunction
    {
        return $this->lower($this->frontend->analyzeFile($file, $name));
    }

    private function lower(KernelSource $source): KernelFunction
    {
        $helpers = [];
        $this->helpers($source, $helpers);
        $kernel = $this->function($source);
        return new KernelFunction(
            $kernel->position,
            $kernel->name,
            $kernel->parameters,
            $kernel->returnType,
            $kernel->body,
            $kernel->public,
            $kernel->output,
            $helpers,
        );
    }

    /**
     * Lower the user functions that a function calls, callees first.
     *
     * @param array<string, KernelFunction> $helpers
     */
    private function helpers(KernelSource $source, array &$helpers): void
    {
        $calls = (new \PhpParser\NodeFinder())->findInstanceOf($source->function->stmts, \PhpParser\Node\Expr\FuncCall::class);
        foreach ($calls as $call) {
            $helper = $call->getAttribute('photon.helper');
            if (!$helper instanceof KernelSource) {
                continue;
            }
            $name = (string) $helper->function->namespacedName;
            if (!isset($helpers[$name])) {
                $this->helpers($helper, $helpers);
                $helpers[$name] = $this->function($helper);
            }
        }
    }

    private function function(KernelSource $source): KernelFunction
    {
        $function = $source->function;
        $parameters = [];
        foreach ($function->params as $parameter) {
            if (!$parameter->var instanceof Variable || !is_string($parameter->var->name)) {
                throw new \LogicException('Expected a validated parameter');
            }
            $table = self::output($parameter->getAttribute('photon.table'));
            $parameters[] = new Parameter(
                new Position($source->file, $parameter->getStartLine()),
                $parameter->var->name,
                match (true) {
                    $table instanceof IntegerType => ScalarType::Int64,
                    $table instanceof FloatType => ScalarType::Float64,
                    default => TypeAnalyzer::parameterType($parameter->type) ?? throw new \LogicException('Expected a validated parameter type'),
                },
                self::range($parameter->getAttribute('photon.range')),
                $table,
                match ($parameter->getAttribute('photon.index')) {
                    'row' => 'row',
                    'column' => 'column',
                    default => null,
                },
            );
        }
        $statements = new StatementLowerer(new ExpressionLowerer($source->file));
        return new KernelFunction(
            new Position($source->file, $function->getStartLine()),
            (string) $function->namespacedName,
            $parameters,
            TypeAnalyzer::returnType($function->returnType) ?? throw new \LogicException('Expected a validated return type'),
            $statements->block($function->stmts),
            self::publicNames($function->getAttribute('photon.public')),
            self::output($function->getAttribute('photon.output')),
        );
    }

    private static function output(mixed $type): FloatType|IntegerType|null
    {
        return $type instanceof FloatType || $type instanceof IntegerType ? $type : null;
    }

    /** @return array{int, int}|null */
    private static function range(mixed $range): ?array
    {
        return is_array($range) && is_int($range[0] ?? null) && is_int($range[1] ?? null) ? [$range[0], $range[1]] : null;
    }

    /** @return list<string>|null */
    private static function publicNames(mixed $names): ?array
    {
        if (!is_array($names)) {
            return null;
        }
        return array_values(array_filter($names, is_string(...)));
    }
}
