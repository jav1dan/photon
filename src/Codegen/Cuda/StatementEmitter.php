<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Compiler\IR;

final readonly class StatementEmitter
{
    private ExpressionEmitter $expressions;

    /** @param string $result Format for the final return value, such as 'return %s;'. */
    public function __construct(private Symbols $symbols, private string $result = 'out[i] = %s;')
    {
        $this->expressions = new ExpressionEmitter($symbols);
    }

    /** @param list<IR\Statement> $statements */
    public function block(array $statements, string $indent = '    '): string
    {
        $lines = [];
        foreach ($statements as $stmt) {
            $lines[] = $indent . match (true) {
                $stmt instanceof IR\Assignment => $this->symbols->variable($stmt->target)
                    . ' = ' . $this->expressions->emit($stmt->value) . ';',
                $stmt instanceof IR\ReturnStatement => sprintf($this->result, $this->expressions->emit($stmt->value)),
                $stmt instanceof IR\IfStatement => $this->branch($stmt, $indent),
                $stmt instanceof IR\ForLoop => $this->loop($stmt, $indent),
                default => throw new \LogicException('Unknown statement ' . $stmt::class),
            };
        }
        return implode("\n", $lines);
    }

    private function branch(IR\IfStatement $stmt, string $indent): string
    {
        $condition = $this->expressions->emit($stmt->condition);
        $then = $this->block($stmt->then, $indent . '    ');
        $code = "if ($condition) {\n$then\n$indent}";
        if ($stmt->else !== []) {
            $else = $this->block($stmt->else, $indent . '    ');
            $code .= " else {\n$else\n$indent}";
        }
        return $code;
    }

    private function loop(IR\ForLoop $stmt, string $indent): string
    {
        $counter = $this->symbols->variable($stmt->counter);
        $body = $this->block($stmt->body, $indent . '    ');
        $step = $stmt->step === 1 ? '++' : '--';
        return "{$counter} = {$stmt->first}LL;\n"
            . "{$indent}for (int k = 0; k < {$stmt->iterations}; ++k, $step$counter) {\n$body\n$indent}";
    }
}
