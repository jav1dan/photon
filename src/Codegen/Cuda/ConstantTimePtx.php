<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

/**
 * Taint analysis of the PTX for a constant-time map. Secret inputs taint the
 * registers loaded from them, and taint flows through every instruction that
 * reads a tainted register, including predicated ones. The analysis ignores
 * control flow, so a register is secret if any of its definitions is. It
 * reports branches on secret predicates, memory accesses at secret
 * addresses, and division or calls with secret operands.
 *
 * It checks the PTX that NVRTC returns. The driver translates PTX to machine
 * code later, which this check cannot see.
 */
final class ConstantTimePtx
{
    /**
     * @param list<bool> $secret Whether each kernel input slot is secret, in slot order.
     * @param string $layout The argument layout: 'b' for buffers, 's' for broadcast scalars, 't' for tables, '' for all buffers.
     * @return list<string> One message per violation, with its PTX line.
     */
    public static function violations(string $ptx, array $secret, string $layout = ''): array
    {
        $instructions = self::parse($ptx);
        /** @var array<string, true> $tainted */
        $tainted = [];
        /** @var array<string, array<int, true>> $pointers Registers derived from input buffer addresses. */
        $pointers = [];
        $secretBuffer = static fn (int $k): bool
            => ($secret[$k] ?? false) && in_array($layout[$k] ?? 'b', ['b', 't'], true);
        do {
            $changed = false;
            foreach ($instructions as [, $guard, $opcode, $operands]) {
                $kind = strtok($opcode, '.');
                if (in_array($kind, ['st', 'red', 'bra', 'brx', 'ret', 'exit', 'bar', 'membar', 'call'], true)) {
                    continue;
                }
                $targets = self::registers($operands[0] ?? '');
                $sources = $guard === null ? [] : [$guard];
                $origin = [];
                $secretValue = false;
                if ($kind === 'ld' && str_starts_with($opcode, 'ld.param')) {
                    if (preg_match('/_param_(\d+)\]/', $operands[1] ?? '', $match) === 1) {
                        $k = (int) $match[1];
                        if (in_array($layout[$k] ?? 'b', ['b', 't'], true) && $k < count($secret)) {
                            $origin[$k] = true;
                        } else {
                            $secretValue = $secret[$k] ?? false;
                        }
                    }
                } elseif ($kind === 'ld' || $kind === 'atom') {
                    $address = self::registers($operands[1] ?? '');
                    foreach ($address as $register) {
                        foreach (array_keys($pointers[$register] ?? []) as $k) {
                            $secretValue = $secretValue || $secretBuffer($k);
                        }
                    }
                    $sources = [...$sources, ...$address, ...self::registers(implode(',', array_slice($operands, 2)))];
                } else {
                    $sources = [...$sources, ...self::registers(implode(',', array_slice($operands, 1)))];
                    foreach ($sources as $register) {
                        $origin += $pointers[$register] ?? [];
                    }
                }
                foreach ($sources as $register) {
                    $secretValue = $secretValue || isset($tainted[$register]);
                }
                foreach ($targets as $register) {
                    if ($secretValue && !isset($tainted[$register])) {
                        $tainted[$register] = true;
                        $changed = true;
                    }
                    $merged = ($pointers[$register] ?? []) + $origin;
                    if (count($merged) !== count($pointers[$register] ?? [])) {
                        $pointers[$register] = $merged;
                        $changed = true;
                    }
                }
            }
        } while ($changed);

        $violations = [];
        foreach ($instructions as [$line, $guard, $opcode, $operands]) {
            $kind = strtok($opcode, '.');
            $secretGuard = $guard !== null && isset($tainted[$guard]);
            $message = match (true) {
                in_array($kind, ['bra', 'brx', 'ret', 'exit', 'call'], true) && $secretGuard
                    => 'branch on a secret predicate',
                in_array($kind, ['ld', 'st', 'atom', 'red'], true) && $secretGuard
                    => 'memory access under a secret predicate',
                in_array($kind, ['ld', 'atom'], true) && self::anyTainted(self::registers($operands[1] ?? ''), $tainted)
                    => 'memory access at a secret address',
                in_array($kind, ['st', 'red'], true) && self::anyTainted(self::registers($operands[0] ?? ''), $tainted)
                    => 'memory access at a secret address',
                in_array($kind, ['div', 'rem'], true) && self::anyTainted(self::registers(implode(',', array_slice($operands, 1))), $tainted)
                    => 'division of secret operands',
                $kind === 'call' && self::anyTainted(self::registers(implode(',', $operands)), $tainted)
                    => 'call with secret operands',
                default => null,
            };
            if ($message !== null) {
                $violations[] = "line $line: $message: " . trim($opcode . ' ' . implode(', ', $operands));
            }
        }
        return $violations;
    }

    /**
     * @param list<string> $registers
     * @param array<string, true> $tainted
     */
    private static function anyTainted(array $registers, array $tainted): bool
    {
        foreach ($registers as $register) {
            if (isset($tainted[$register])) {
                return true;
            }
        }
        return false;
    }

    /** @return list<array{int, ?string, string, list<string>}> Line, guard register, opcode and operands. */
    private static function parse(string $ptx): array
    {
        $instructions = [];
        foreach (explode("\n", $ptx) as $index => $text) {
            $text = trim((string) preg_replace('~//.*$~', '', $text));
            if ($text === '' || !str_ends_with($text, ';') || $text[0] === '.') {
                continue;
            }
            $text = rtrim($text, ';');
            $guard = null;
            if (preg_match('/^@!?(%\w+)\s+/', $text, $match) === 1) {
                $guard = $match[1];
                $text = substr($text, strlen($match[0]));
            }
            $parts = preg_split('/\s+/', $text, 2) ?: [$text];
            $operands = isset($parts[1]) ? self::split($parts[1]) : [];
            $instructions[] = [$index + 1, $guard, $parts[0], $operands];
        }
        return $instructions;
    }

    /**
     * Split operands at commas outside braces, brackets and parentheses.
     *
     * @return list<string>
     */
    private static function split(string $text): array
    {
        $operands = [];
        $depth = 0;
        $current = '';
        foreach (str_split($text) as $char) {
            if ($char === ',' && $depth === 0) {
                $operands[] = trim($current);
                $current = '';
                continue;
            }
            $depth += match ($char) {
                '{', '[', '(' => 1,
                '}', ']', ')' => -1,
                default => 0,
            };
            $current .= $char;
        }
        $operands[] = trim($current);
        return $operands;
    }

    /** @return list<string> Registers such as %rd12, ignoring special registers such as %tid.x. */
    private static function registers(string $operand): array
    {
        preg_match_all('/%[a-z]+\d+\b(?!\.)/', $operand, $matches);
        return $matches[0];
    }
}
