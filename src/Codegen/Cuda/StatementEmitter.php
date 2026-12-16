<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Compiler\IR;

final readonly class StatementEmitter
{
    private ExpressionEmitter $expressions;

    /** @param string $result Format for a return statement, such as 'return %s;'. */
    public function __construct(private Symbols $symbols, private string $result = 'out[i] = %s;')
    {
        $this->expressions = new ExpressionEmitter($symbols);
    }

    /**
     * @param list<IR\Statement> $statements
     * @param bool $body Whether these are the function's own statements, whose final return needs no exit.
     */
    public function block(array $statements, string $indent = '    ', bool $body = true): string
    {
        $lines = [];
        $last = array_key_last($statements);
        foreach ($statements as $key => $stmt) {
            $lines[] = $indent . match (true) {
                $stmt instanceof IR\Assignment => $this->symbols->variable($stmt->target)
                    . ' = ' . $this->expressions->emit($stmt->value) . ';',
                $stmt instanceof IR\ReturnStatement => $this->result($stmt, $body && $key === $last),
                $stmt instanceof IR\IfStatement => $this->branch($stmt, $indent),
                $stmt instanceof IR\ForLoop => $this->loop($stmt, $indent),
                default => throw new \LogicException('Unknown statement ' . $stmt::class),
            };
        }
        if ($body && str_starts_with($this->result, 'return') && $last !== null && !$statements[$last] instanceof IR\ReturnStatement) {
            // Every branch of the final if returns; tell the compiler so.
            $lines[] = $indent . '__builtin_unreachable();';
        }
        return implode("\n", $lines);
    }

    private function result(IR\ReturnStatement $stmt, bool $final): string
    {
        $code = sprintf($this->result, $this->expressions->emit($stmt->value));
        // A map stores its result and leaves; the final store leaves anyway.
        return $final && str_ends_with($code, ' return;') ? substr($code, 0, -8) : $code;
    }

    private function branch(IR\IfStatement $stmt, string $indent): string
    {
        $condition = $this->expressions->emit($stmt->condition);
        $then = $this->block($stmt->then, $indent . '    ', false);
        $code = "if ($condition) {\n$then\n$indent}";
        if ($stmt->else !== []) {
            $else = $this->block($stmt->else, $indent . '    ', false);
            $code .= " else {\n$else\n$indent}";
        }
        return $code;
    }

    private function loop(IR\ForLoop $stmt, string $indent): string
    {
        $counter = $this->symbols->variable($stmt->counter);
        $body = $this->block($stmt->body, $indent . '    ', false);
        $step = $stmt->step === 1 ? '++' : '--';
        return "{$counter} = {$stmt->first}LL;\n"
            . "{$indent}for (int k = 0; k < {$stmt->iterations}; ++k, $step$counter) {\n$body\n$indent}";
    }
}
