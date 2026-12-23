<?php

declare(strict_types=1);

namespace Photon\Codegen\Cuda;

use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Compiler\IR;
use Photon\Compiler\Semantic\PairExtrema;
use Photon\Compiler\TypeSystem\ScalarType;

/** Per-kernel names and declarations, in first-use order. */
final class Symbols
{
    /** @var array<string, string> */
    private array $names = [];
    /** @var list<string> */
    private array $declarations = [];
    /** @var array<string, true> */
    private array $helpers = [];
    /** @var array<string, true> */
    private array $integers = [];
    /** @var array<string, array{int, FloatType|IntegerType}> First input slot and element type of each table. */
    private array $tables = [];

    /** C type of float values. */
    public readonly string $scalar;
    /** C type of buffer elements. */
    public readonly string $element;

    /**
     * @param bool|null $frameless Whether two-argument min and max follow PHP's frameless calls; null follows this process.
     */
    public function __construct(
        public readonly FloatType|IntegerType $type = FloatType::Float64,
        private readonly ?bool $frameless = null,
    ) {
        $this->scalar = $type === FloatType::Float32 ? 'float' : 'double';
        $this->element = self::element($type);
    }

    public static function element(FloatType|IntegerType $type): string
    {
        return match ($type) {
            FloatType::Float32 => 'float',
            FloatType::Float64 => 'double',
            IntegerType::UInt8 => 'unsigned char',
            IntegerType::Int32 => 'int',
            IntegerType::UInt32 => 'unsigned int',
            IntegerType::Int64, IntegerType::UInt64 => 'long long',
        };
    }

    /** Return the device function for an integer operator or intrinsic, emitted once. */
    public function integer(string $name): string
    {
        foreach (IntegerHelpers::dependencies($name) as $helper) {
            $this->integers[$helper] = true;
        }
        return "photon_$name";
    }

    /**
     * Return the device helper for min() or max() with this many operands,
     * emitted once before the kernel.
     *
     * Both keep the running result a unless comparing the next operand b
     * selects it. PHP compiles two-argument calls to frameless calls that
     * compare a with b, unless an extension such as Xdebug disables them.
     * The rules differ only for NaN and signed zeros. CUDA follows the
     * process that compiles the kernel, so CUDA and the CPU backend agree.
     */
    public function extremum(string $name, int $operands): string
    {
        $helper = $operands === 2 && ($this->frameless ?? PairExtrema::frameless()) ? "{$name}2" : $name;
        $this->helpers[$helper] = true;
        return "photon_$helper";
    }

    /**
     * Read element $index of a table. Indexes outside the table set status 6
     * and read zero, as other kernel errors continue with a placeholder.
     */
    public function table(IR\Index $read, string $index): string
    {
        [$slot, $element] = $this->tables[$read->table] ?? throw new \LogicException("Unbound table $read->table");
        $name = 'table_' . strtolower($element->name);
        $this->helpers[$name] = true;
        $length = $slot + 1;
        return "photon_$name(input$slot, input$length, $index, status)";
    }

    /** The device function for `(int)` of a float, emitted once. */
    public function truncation(): string
    {
        $this->helpers['truncate'] = true;
        return 'photon_truncate';
    }

    public function helpers(): string
    {
        $bodies = [
            'min' => 'b < a ? b : a',
            'max' => 'b > a ? b : a',
            'min2' => 'a < b ? a : b',
            'max2' => 'a >= b ? a : b',
        ];
        $code = '';
        foreach (array_keys($this->integers) as $name) {
            $code .= "\n" . IntegerHelpers::code($name);
        }
        foreach (array_keys($this->helpers) as $name) {
            if ($name === 'truncate') {
                // PHP: NaN and infinities give 0, other floats outside the int
                // range wrap modulo 2^64. Such floats are multiples of 2048, so
                // fmod and the additions below are exact.
                $code .= "\nstatic __device__ __forceinline__ long long photon_truncate(double x)\n{\n"
                    . "    if (!isfinite(x)) return 0;\n"
                    . "    if (x >= -9223372036854775808.0 && x < 9223372036854775808.0) return (long long)x;\n"
                    . "    double m = fmod(x, 18446744073709551616.0);\n"
                    . "    if (m < 0.0) m += 18446744073709551616.0;\n"
                    . "    return (long long)(unsigned long long)m;\n}\n";
                continue;
            }
            if (str_starts_with($name, 'table_')) {
                $code .= $this->tableHelper(substr($name, 6));
                continue;
            }
            $code .= "\nstatic __device__ __forceinline__ {$this->scalar} photon_$name({$this->scalar} a, {$this->scalar} b)\n"
                . "{\n    return {$bodies[$name]};\n}\n";
        }
        return $code;
    }

    /** @param FloatType|IntegerType|null $element Element type of a buffer parameter; the backend type by default. */
    public function bind(IR\Parameter $parameter, int $index, bool $broadcast = false, FloatType|IntegerType|null $element = null): void
    {
        $element ??= $this->type;
        if ($parameter->table !== null) {
            $this->tables[$parameter->name] = [$index, $parameter->table];
            return;
        }
        $key = $parameter->type->name . ':' . $parameter->name;
        $name = 'v' . count($this->names);
        $this->names[$key] = $name;
        if ($parameter->type === ScalarType::Int64) {
            // Unsigned elements zero-extend and Int32 sign-extends, as decode() does.
            $value = $broadcast ? "(long long)input$index" : "(long long)input{$index}[i]";
            if ($parameter->index !== null) {
                // The argument is the row length.
                $value = $parameter->index === 'row' ? "(long long)(i / input$index)" : "(long long)(i % input$index)";
            }
            $this->declarations[] = "    long long $name = $value;";
            $range = $parameter->range;
            $stored = $element instanceof IntegerType && !$broadcast ? $element->range() : null;
            // Skip the check when the element type already implies the range.
            if ($range !== null && ($stored === null || $stored[0] < $range[0] || $stored[1] > $range[1])) {
                $this->declarations[] = "    if ($name < {$this->integerLiteral($range[0])} || $name > {$this->integerLiteral($range[1])}) {"
                    . " atomicExch(status, 5); return; }";
            }
            return;
        }
        $value = "input{$index}[i]";
        if (self::element($element) !== $this->scalar) {
            // Float64 buffers round to float in Float32 kernels, and Float32 buffers widen exactly.
            $value = "({$this->scalar})$value";
        }
        if ($broadcast) {
            $value = $this->type === FloatType::Float32
                ? "__uint_as_float(static_cast<unsigned int>(input$index))"
                : "__longlong_as_double(input$index)";
        }
        $this->declarations[] = "    {$this->scalar} $name = $value;";
    }

    private function tableHelper(string $name): string
    {
        $element = null;
        foreach ([...FloatType::cases(), ...IntegerType::cases()] as $case) {
            if (strtolower($case->name) === $name) {
                $element = $case;
            }
        }
        if ($element === null) {
            throw new \LogicException("Unknown table type $name");
        }
        $result = $element instanceof IntegerType ? 'long long' : $this->scalar;
        $stored = self::element($element);
        $zero = $element instanceof IntegerType ? '0' : "($result)0";
        return "\nstatic __device__ __forceinline__ $result photon_table_$name(const $stored* table, unsigned long long length, long long k, int* status)\n"
            . "{\n"
            . "    if (k < 0 || (unsigned long long)k >= length) {\n"
            . "        atomicExch(status, 6);\n"
            . "        return $zero;\n"
            . "    }\n"
            . "    return ($result)table[k];\n"
            . "}\n";
    }

    private function integerLiteral(int $value): string
    {
        // -9223372036854775808LL does not parse as one literal.
        return $value === PHP_INT_MIN ? '(-9223372036854775807LL - 1)' : "{$value}LL";
    }

    public function variable(IR\Variable $variable): string
    {
        $key = $variable->type->name . ':' . $variable->name;
        if (!isset($this->names[$key])) {
            $type = $this->type($variable->type);
            $name = 'v' . count($this->names);
            $this->names[$key] = $name;
            $this->declarations[] = "    $type $name;";
        }
        return $this->names[$key];
    }

    /** The device function of a called user function. */
    public static function function(string $name): string
    {
        return 'photon_fn_' . preg_replace('/[^A-Za-z0-9]/', '_', $name) . '_' . substr(hash('crc32b', strtolower($name)), 0, 8);
    }

    /** Name a parameter of a called user function and return its C declaration. */
    public function parameter(IR\Parameter $parameter): string
    {
        $name = 'v' . count($this->names);
        $this->names[$parameter->type->name . ':' . $parameter->name] = $name;
        return $this->type($parameter->type) . " $name";
    }

    public function type(ScalarType $type): string
    {
        return match ($type) {
            ScalarType::Float64 => $this->scalar,
            ScalarType::Boolean => 'bool',
            ScalarType::Int64 => 'long long',
        };
    }

    /** Take over the helpers that the code of another symbol table uses. */
    public function absorb(self $other): void
    {
        $this->integers += $other->integers;
        $this->helpers += $other->helpers;
    }

    public function declarations(): string
    {
        return implode("\n", $this->declarations);
    }
}
