<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

final class Printer
{
    public function print(KernelFunction $kernel): string
    {
        $text = '';
        foreach ($kernel->helpers as $helper) {
            $text .= $this->print($helper) . "\n";
        }
        return $text . $this->function($kernel);
    }

    private function function(KernelFunction $kernel): string
    {
        $parameters = array_map(
            static fn (Parameter $param): string => '%' . $param->name . ':'
                . ($param->table === null ? $param->type->name : "table<{$param->table->name}>")
                . ($param->index === null ? '' : " {$param->index}"),
            $kernel->parameters,
        );
        return sprintf(
            "function %s(%s) -> %s {\n%s}\n",
            $kernel->name,
            implode(', ', $parameters),
            $kernel->returnType->name,
            $this->block($kernel->body, '  '),
        );
    }

    /** @param list<Statement> $statements */
    private function block(array $statements, string $indent): string
    {
        $text = '';
        $nested = $indent . '  ';
        foreach ($statements as $stmt) {
            $text .= $indent;
            if ($stmt instanceof Assignment) {
                $text .= $this->expression($stmt->target) . ' = ' . $this->expression($stmt->value);
            } elseif ($stmt instanceof ReturnStatement) {
                $text .= 'return ' . $this->expression($stmt->value);
            } elseif ($stmt instanceof IfStatement) {
                $text .= 'if ' . $this->expression($stmt->condition) . " {\n";
                $text .= $this->block($stmt->then, $nested) . $indent . '}';
                if ($stmt->else !== []) {
                    $text .= " else {\n" . $this->block($stmt->else, $nested) . $indent . '}';
                }
            } elseif ($stmt instanceof ForLoop) {
                $text .= sprintf(
                    "for %s from %d step %d count %d {\n",
                    $this->expression($stmt->counter),
                    $stmt->first,
                    $stmt->step,
                    $stmt->iterations,
                );
                $text .= $this->block($stmt->body, $nested) . $indent . '}';
            } else {
                throw new \LogicException('Unknown statement ' . $stmt::class);
            }
            $text .= "\n";
        }
        return $text;
    }

    private function expression(Expression $expr): string
    {
        $value = match (true) {
            $expr instanceof Variable => '%' . $expr->name,
            $expr instanceof Constant => $this->literal($expr->value),
            $expr instanceof TypeConversion => 'convert(' . $this->expression($expr->operand) . ')',
            $expr instanceof UnaryOperation => $expr->operator->value . '(' . $this->expression($expr->operand) . ')',
            $expr instanceof BinaryOperation, $expr instanceof Comparison, $expr instanceof LogicalOperation
                => sprintf(
                    '%s(%s, %s)',
                    $expr->operator->value,
                    $this->expression($expr->left),
                    $this->expression($expr->right),
                ),
            $expr instanceof Truncation => 'truncate(' . $this->expression($expr->operand) . ')',
            $expr instanceof Conditional => sprintf(
                'select(%s, %s, %s)',
                $this->expression($expr->condition),
                $this->expression($expr->then),
                $this->expression($expr->else),
            ),
            $expr instanceof Index => '%' . $expr->table . '[' . $this->expression($expr->index) . ']',
            $expr instanceof Call => 'call ' . $expr->function . '('
                . implode(', ', array_map($this->expression(...), $expr->arguments)) . ')',
            $expr instanceof FunctionCall => $expr->name . '('
                . implode(', ', array_map($this->expression(...), $expr->arguments)) . ')',
            default => throw new \LogicException('Unknown expression ' . $expr::class),
        };
        return $value . ':' . $expr->type->name;
    }

    private function literal(float|int|bool $value): string
    {
        return match (true) {
            is_bool($value) => $value ? 'true' : 'false',
            is_int($value) => (string) $value,
            default => sprintf('%.17h', $value),
        };
    }
}
