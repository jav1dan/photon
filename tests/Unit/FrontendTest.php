<?php

declare(strict_types=1);

use PhpParser\Node\Expr\Assign;
use PhpParser\Node\Expr\FuncCall;
use PhpParser\Node\Stmt\Expression;
use PhpParser\Node\Stmt\For_;
use PhpParser\Node\Stmt\Return_;
use PhpParser\NodeFinder;
use Photon\Compiler\Frontend;
use Photon\Compiler\Semantic\LoopBounds;
use Photon\Compiler\Source\KernelSource;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\CompilationException;
use Photon\Exception\SourceResolutionException;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

final class FrontendTest extends TestCase
{
    private string $file;

    protected function setUp(): void
    {
        $path = tempnam(sys_get_temp_dir(), 'photon-');
        self::assertNotFalse($path);
        $this->file = $path;
    }

    protected function tearDown(): void
    {
        unlink($this->file);
    }

    private function analyze(string $body, string $prefix = '', string $signature = '(float $x): float'): KernelSource
    {
        $text = <<<'PHP'
        <?php
        namespace Demo;
        use Photon\Attributes\Kernel as GPU;
        throw new \LogicException('This file must never be executed');
        PHP;
        file_put_contents($this->file, $text . "\n$prefix\n#[GPU]\nfunction compute$signature {\n$body\n}");
        return (new Frontend())->analyzeFile($this->file, '\\Demo\\COMPUTE');
    }

    public function testFileAnalysisPreservesOrderAndAnnotatesCalls(): void
    {
        $kernel = $this->analyze(<<<'PHP'
        $positive = $x > 0.0;
        if ($positive && !($x === 1.0)) {
            $v = root($x);
        } elseif ($x < -2.0 || $x !== 0.0) {
            $v = -$x;
        } else {
            $v = 0.0;
        }
        $v *= 2;
        $v /= 2.0;
        $v -= 1;
        return $v + \sqrt($x * $x);
        PHP, 'use function sqrt as root; function sqrt(float $a): float { return $a; }');
        self::assertSame('Demo\compute', (string) $kernel->function->namespacedName);
        $calls = (new NodeFinder())->findInstanceOf($kernel->function, FuncCall::class);
        self::assertCount(2, $calls);
        foreach ($calls as $call) {
            self::assertSame('sqrt', $call->getAttribute('photon.builtin'));
            self::assertSame(ScalarType::Float64, $call->getAttribute('photon.type'));
        }
    }

    public function testMathSignatures(): void
    {
        $source = $this->analyze(<<<'PHP'
        $y = abs($x) + sqrt($x) + sin($x) + cos($x) + tan($x);
        return exp($y) + log($y) + log10($y) + pow($y, 2) + floor($y) + ceil($y);
        PHP);
        $return = $source->function->stmts[1];
        self::assertInstanceOf(Return_::class, $return);
        self::assertSame(ScalarType::Float64, $return->expr?->getAttribute('photon.type'));
    }

    public function testExtendedMathSignatures(): void
    {
        $source = $this->analyze(<<<'PHP'
        $a = asin($x) + acos($x) + atan($x) + atan2($x, 1) + sinh($x) + cosh($x) + tanh($x);
        $b = asinh($x) + acosh($x) + atanh($x) + expm1($x) + log1p($x) + round(2) + fmod(7, $x);
        $c = fdiv($x, 0) + hypot(3, 4) + deg2rad($x) + rad2deg($x) + pi() + min($x, 1.0, $a) + max($x, $b);
        $special = is_nan($c) || is_infinite($c) || !is_finite(1);
        return $a + $b + $c;
        PHP);
        $special = $source->function->stmts[3];
        self::assertInstanceOf(Expression::class, $special);
        self::assertInstanceOf(Assign::class, $special->expr);
        self::assertSame(ScalarType::Boolean, $special->expr->expr->getAttribute('photon.type'));
        $return = $source->function->stmts[4];
        self::assertInstanceOf(Return_::class, $return);
        self::assertSame(ScalarType::Float64, $return->expr?->getAttribute('photon.type'));
    }

    public function testBoundedLoops(): void
    {
        $kernel = $this->analyze(<<<'PHP'
        $result = 0.0;
        for ($i = 0; $i < 10000; $i++) {
            $result += sin($x * $i);
        }
        for ($i = 1; $i >= -1; --$i) {
            $y = $x * $i;
        }
        return $result + $y;
        PHP);
        foreach ([1 => 10000, 2 => 3] as $index => $count) {
            $stmt = $kernel->function->stmts[$index];
            self::assertInstanceOf(For_::class, $stmt);
            $loop = $stmt->getAttribute('photon.loop');
            self::assertInstanceOf(LoopBounds::class, $loop);
            self::assertSame($count, $loop->iterations);
        }
    }

    /** @return iterable<string, array{string, string, 2?: string, 3?: string}> */
    public static function errors(): iterable
    {
        yield 'uninitialized' => ['return $y;', '2002'];
        yield 'one branch' => ['if ($x > 0.0) { $y = $x; } return $y;', '2002'];
        yield 'different branch types' => ['if (true) { $y = $x; } else { $y = false; } return $y;', '2003'];
        yield 'no bool coercion' => ['if ($x) {} return $x;', '2003'];
        yield 'unreachable after return' => ['return $x; $x = 1.0; return $x;', '1004'];
        yield 'unreachable after if' => ['if ($x > 0.0) { return $x; } else { return 1.0; } return $x;', '1004'];
        yield 'path without return' => ['if ($x > 0.0) { return $x; }', '1004'];
        yield 'elseif without return' => ['if ($x > 0.0) { return $x; } elseif ($x < 0.0) { $x = 1.0; } else { return 2.0; }', '1004'];
        yield 'loop without return after' => ['for ($i = 0; $i < 2; ++$i) { return $x; }', '1004'];
        yield 'empty return' => ['if ($x > 0.0) { return; } return $x;', '1004'];
        yield 'early return type' => ['if ($x > 0.0) { return 1; } return $x;', '2003'];
        yield 'variable from returned path' => ['if ($x > 0.0) { $y = 1.0; return $y; } return $y;', '2002'];
        yield 'short ternary' => ['return $x ?: 1.0;', '1004'];
        yield 'ternary operand types' => ['return $x > 0.0 ? $x : 1;', '2003'];
        yield 'ternary condition' => ['return $x ? $x : 1.0;', '2003'];
        yield 'no final return' => ['$x += 1;', '1004'];
        yield 'invalid return' => ['return $x > 1.0;', '2003'];
        yield 'integer division' => ['return $x + 2 / 3;', '2003'];
        yield 'integer overflow' => ['$i = 4611686018427387904; $i = $i + $i; return $x;', '2004'];
        yield 'compound read' => ['$y += $x; return $x;', '2002'];
        yield 'compound bool' => ['$x += true; return $x;', '2003'];
        yield 'strict comparison' => ['$b = $x === 1; return $x;', '2003'];
        yield 'float modulo' => ['return $x % 2;', '2003'];
        yield 'unsupported operator' => ['return $x ** 2;', '1004'];
        yield 'global' => ['global $a; return $a;', '1004'];
        yield 'superglobal' => ['return $_GET;', '1004'];
        yield 'dynamic variable' => ['return $$x;', '1004'];
        yield 'array' => ['return [$x];', '1004'];
        yield 'side effect' => ['$x++; return $x;', '1004'];
        yield 'unary bool' => ['return -true;', '2003'];
        yield 'boolean argument' => ['return sqrt(false);', '2003'];
        yield 'integer pow' => ['return pow(2, 3);', '2003'];
        yield 'log base' => ['return log($x, 2);', '1011'];
        yield 'round precision' => ['return round($x, 2);', '1011'];
        yield 'single min' => ['return min($x);', '1011'];
        yield 'pi argument' => ['return pi($x);', '1011'];
        yield 'integer min' => ['return min(1, 2) + $x;', '2003'];
        yield 'mixed max' => ['return max($x, 1);', '2003'];
        yield 'identical int and float' => ['$i = 1; if ($i === $x) { return 1.0; } return $x;', '2003'];
        yield 'not identical int and float' => ['$i = 1; if ($x !== $i) { return 1.0; } return $x;', '2003'];
        yield 'bool and float' => ['$b = true; if ($b < $x) { return 1.0; } return $x;', '2003'];
        yield 'predicate value' => ['return is_nan($x);', '2003'];
        yield 'predicate argument' => ['return sqrt(is_nan($x));', '2003'];
        yield 'float intdiv' => ['return intdiv($x, 2);', '2003'];
        yield 'unlisted math' => ['return intval($x);', '1010'];
        yield 'pow arity' => ['return pow($x);', '1011'];
        yield 'named argument' => ['return sqrt(num: $x);', '1011'];
        yield 'dynamic call' => ['return $x($x);', '1010'];
        yield 'recursive call' => ['return compute($x);', '1012'];
        yield 'shadowed' => ['return sqrt($x);', '2001', 'function SQRT($a) { return $a; }'];
        yield 'aliased user' => ['return sin($x);', '1010', 'use function Other\\sin;'];
        yield 'nullable' => ['return $x;', '2001', '', '(?float $x): float'];
        yield 'union' => ['return $x;', '2001', '', '(float $x): float|int'];
        yield 'variadic' => ['return $x;', '1003', '', '(float ...$x): float'];
        yield 'no params' => ['return 1.0;', '1003', '', '(): float'];
        yield 'while' => ['while (true) {} return $x;', '1004'];
        yield 'dynamic bound' => ['for ($i=0; $i<$x; $i++) {} return $x;', '3001'];
        yield 'wrong direction' => ['for ($i=0; $i<3; $i--) {} return $x;', '3001'];
        yield 'counter write' => ['for ($i=0; $i<3; $i++) {if (true) {$i+=1;}} return $x;', '3003'];
        yield 'zero iterations' => ['for ($i=0; $i<0; $i++) {$v=$x;} return $v;', '2002'];
        yield 'overflow' => ['for ($i=9223372036854775807; $i<=9223372036854775807; $i++) {} return $x;', '3002'];
        yield 'extreme bounds' => ['for ($i=-9223372036854775807; $i<9223372036854775807; ++$i) {} return $x;', '3002'];
        yield 'counter shadows parameter' => ['for ($x=0; $x<2; ++$x) {} return $x;', '2003'];
        yield 'too long' => ['for ($i=0; $i<=10000; $i++) {} return $x;', '3002'];
        yield 'nested counter reuse' => ['for ($i=0; $i<2; $i++) {for ($i=0; $i<2; $i++) {}} return $x;', '3003'];
        yield 'nested counter assignment' => ['for ($i=0; $i<2; $i++) {for ($j=0; $j<2; $j++) { $i = 1; }} return $x;', '3003'];
        yield 'nested iterations' => ['for ($i=0; $i<1000; $i++) {for ($j=0; $j<1000; $j++) {for ($k=0; $k<2; $k++) {}}} return $x;', '3002'];
        yield 'nested bound' => ['for ($i=0; $i<2; $i++) {for ($j=0; $j<$i; $j++) {}} return $x;', '3001'];
        $int = '(int $x): int';
        yield 'helper recursion' => ['return f($x);', '1012', 'function f(int $a): int { return g($a); } function g(int $a): int { return f($a); }', $int];
        yield 'helper attribute' => ['return f($x);', '1012', '#[\\Photon\\Attributes\\ConstantTime] function f(int $a): int { return $a; }', $int];
        yield 'helper parameter attribute' => ['return f($x);', '1012', 'function f(#[\\Photon\\Attributes\\UInt8] int $a): int { return $a; }', $int];
        yield 'helper default' => ['return f($x);', '1012', 'function f(int $a = 1): int { return $a; }', $int];
        yield 'helper by reference' => ['return f($x);', '1012', 'function f(int &$a): int { return $a; }', $int];
        yield 'helper arity' => ['return f($x, 2);', '1011', 'function f(int $a): int { return $a; }', $int];
        yield 'helper named argument' => ['return f(a: $x);', '1011', 'function f(int $a): int { return $a; }', $int];
        yield 'helper argument type' => ['return f(1.5);', '2003', 'function f(int $a): int { return $a; }', $int];
        yield 'helper result type' => ['return f($x);', '2003', 'function f(int $a): float { return 1.0; }', $int];
        yield 'helper missing return' => ['return f($x);', '1004', 'function f(int $a): int { if ($a > 0) { return $a; } }', $int];
        yield 'helper body' => ['return f($x);', '1004', 'function f(int $a): int { while (true) {} return $a; }', $int];
        yield 'helper overflow' => ['return f($x);', '2004', 'function f(int $a): int { return $a * $a; }', $int];
        yield 'helper inner overflow' => ['return f($x & 0xFF);', '2004', 'function f(int $a): int { return g($a) * g($a); } function g(int $a): int { return $a << 40; }', $int];
        yield 'ternary range' => ['return ($x > 5 ? $x : 1) + 1;', '2004', '', $int];
        yield 'guard either side' => ['if ($x > 0 && $x < 9) { return 0; } return $x * 2;', '2004', '', $int];
        yield 'integer sum' => ['return $x + 1;', '2004', '', $int];
        yield 'integer product' => ['$x *= 3; return $x;', '2004', '', $int];
        yield 'integer negation' => ['return -$x;', '2004', '', $int];
        yield 'float range' => ['return $x;', '2001', '', '(#[\\Photon\\Attributes\\UInt8] float $x): float'];
        yield 'word product' => ['return $x * $x;', '2004', '', '(#[\\Photon\\Attributes\\UInt32] int $x): int'];
        yield 'growing loop' => ['for ($i = 0; $i < 9999; ++$i) { $x = $x * 2; } return $x;', '2004', '', '(#[\\Photon\\Attributes\\UInt8] int $x): int'];
        yield 'unmasked chain' => ['$y = $x + $x; return $y + ($y << 31);', '2004', '', '(#[\\Photon\\Attributes\\UInt32] int $x): int'];
        yield 'float bitwise' => ['return $x & 1;', '2003'];
        yield 'string cast' => ['return (string) $x;', '1004', '', $int];
        yield 'array cast' => ['$y = (array) $x; return $x;', '1004', '', $int];
        yield 'cast keeps result type' => ['return (float) $x;', '2003', '', $int];
        yield 'cast range' => ['return (int) ($x * 0.5) + 1;', '2004', '', '(float $x): int'];
        yield 'bool xor' => ['return true ^ $x;', '2003', '', $int];
        yield 'float shift' => ['return $x << 1.0;', '2003', '', $int];
        yield 'integer compound type' => ['$y = 1.0; $y &= $x; return $x;', '2003', '', $int];
        yield 'intrinsic type' => ['return \\Photon\\u32\\add($x, 1.0);', '2003', '', $int];
        yield 'intrinsic bool' => ['return \\Photon\\ct\\select($x, $x, $x);', '2003', '', $int];
        yield 'intrinsic arity' => ['return \\Photon\\u64\\rotl($x);', '1011', '', $int];
        yield 'internal intrinsic' => ['return \\Photon\\mod\\reduce($x, 7);', '1010', '', $int];
        yield 'unknown intrinsic' => ['return \\Photon\\u64\\div($x, 7);', '1010', '', $int];
        yield 'shadowed intrinsic' => ['return add($x, 1);', '2001', 'function add($a, $b) { return 0; }', $int];
    }

    #[DataProvider('errors')]
    public function testDiagnostic(string $body, string $code, string $prefix = '', string $signature = '(float $x): float'): void
    {
        try {
            $this->analyze($body, $prefix, $signature);
            self::fail('Expected rejection');
        } catch (CompilationException $error) {
            self::assertSame('PHT' . $code, $error->id);
            self::assertSame($this->file, $error->sourceFile);
            self::assertGreaterThan(0, $error->sourceLine);
        }
    }

    public function testIntAndFloatCompareAsFloats(): void
    {
        $kernel = $this->analyze('$i = 3; $r = 0.0; if ($i < $x && $x != $i && $i >= 1.5) { $r = 1.0; } return $r;');
        self::assertSame('compute', $kernel->function->name->toString());
    }

    public function testIntegerKernels(): void
    {
        $kernel = $this->analyze(<<<'PHP'
        $y = ($x & 0xFF) | (~$x ^ 3);
        $y <<= 2;
        $y >>= 1;
        $y %= 7;
        $y = intdiv($y, -2);
        $z = u32\rotl($y, 3);
        $less = mul\lt($z, $y);
        for ($i = 0; $i < 4; ++$i) {
            $z = rotr($z ^ $i, $i);
        }
        return \Photon\ct\select($less, $z, -1);
        PHP, "use Photon\\u32;\nuse Photon\\u64 as mul;\nuse function Photon\\u64\\rotr;", '(int $x): int');
        $calls = (new \PhpParser\NodeFinder())->findInstanceOf($kernel->function->stmts, \PhpParser\Node\Expr\FuncCall::class);
        self::assertSame(
            ['intdiv', 'photon\\u32\\rotl', 'photon\\u64\\lt', 'photon\\u64\\rotr', 'photon\\ct\\select'],
            array_map(static fn ($call): mixed => $call->getAttribute('photon.builtin'), $calls),
        );
    }

    /** @return iterable<string, array{string, ?string, 2?: string}> */
    public static function constantTime(): iterable
    {
        yield 'select' => ['return \\Photon\\ct\\select($x === $y, $x, $y);', null];
        yield 'public branch' => ['$r = $x; if ($m > 3) { $r = $y; } return $r;', null];
        yield 'loops' => ['for ($i = 0; $i < 8; ++$i) { $x = \\Photon\\u64\\rotl($x ^ $y, $i); } return $x;', null];
        yield 'secret rotation' => ['return \\Photon\\u64\\rotl($x, $y);', null];
        yield 'public shift' => ['$x <<= 3; return ($x >> $m) ^ \\Photon\\u64\\shr($y, $m);', null];
        yield 'public modulus' => ['return \\Photon\\mod\\pow($x, $y, $m);', null];
        yield 'public division' => ['return intdiv($m, 3) % $m;', null];
        yield 'secret helper branch' => ['return f($x);', '5001', '(int $x, int $y, #[\\Photon\\Attributes\\NotSecret] int $m): int', 'function f(int $a): int { if ($a > 0) { return 1; } return 0; }'];
        yield 'public helper branch' => ['return f($m) ^ $x;', null, '(int $x, int $y, #[\\Photon\\Attributes\\NotSecret] int $m): int', 'function f(int $a): int { if ($a > 0) { return 1; } return 0; }'];
        yield 'secret helper result' => ['if (f($m, $x) > 0) { return 1; } return 0;', '5001', '(int $x, int $y, #[\\Photon\\Attributes\\NotSecret] int $m): int', 'function f(int $a, int $b): int { return $a ^ $b; }'];
        yield 'secret float truncation' => ['return (int) ($a * 2.0);', '5002', '(float $a, float $b): int'];
        yield 'secret int cast' => ['return (int) ($x > 0) ^ (int) $y;', null];
        yield 'secret ternary' => ['return $x === 1 ? $m : 0;', '5001'];
        yield 'public ternary' => ['return $m > 0 ? $x : $y;', null];
        yield 'public early return' => ['if ($m === 0) { return $x; } return $y ^ $x;', null];
        yield 'secret condition' => ['$r = 0; if ($x === 1) { $r = 1; } return $r;', '5001'];
        yield 'secret elseif' => ['$r = 0; if ($m > 0) { $r = 1; } elseif ($y > 0) { $r = 2; } return $r;', '5001'];
        yield 'laundered condition' => ['$c = $x & 1; $d = $c; if ($d === 1) { $m = 2; } return $m;', '5001'];
        yield 'loop carried' => ['$r = 0; for ($i = 0; $i < 2; ++$i) { if ($r === 1) { $m = 1; } $r = $x; } return $m;', '5001'];
        yield 'short circuit' => ['return \\Photon\\ct\\select($m > 0 && $x > 0, 1, 0);', '5001'];
        yield 'secret modulo' => ['return $m % $x;', '5002'];
        yield 'secret compound modulo' => ['$m %= $y; return $m;', '5002'];
        yield 'secret intdiv' => ['return intdiv($x, 3);', '5002'];
        yield 'secret shift' => ['return 1 << $x;', '5003'];
        yield 'secret compound shift' => ['$m >>= $y; return $m;', '5003'];
        yield 'secret logical shift' => ['return \\Photon\\u64\\shr($m, $x);', '5003'];
        yield 'secret modulus' => ['return \\Photon\\mod\\mul($m, $m, $x);', '5003'];
        yield 'float math' => ['return sqrt($a) * $b;', '5002', '(float $a, float $b): float'];
        yield 'float division' => ['return $a / 2.0;', '5002', '(float $a, float $b): float'];
    }

    #[DataProvider('constantTime')]
    public function testConstantTime(string $body, ?string $code, string $signature = '(int $x, int $y, #[\Photon\Attributes\NotSecret] int $m): int', string $functions = ''): void
    {
        try {
            $this->analyze($body, $functions . "\n#[\\Photon\\Attributes\\ConstantTime]", $signature);
            self::assertNull($code);
        } catch (CompilationException $error) {
            self::assertSame('PHT' . $code, $error->id, $error->getMessage());
        }
    }

    /** @return iterable<string, array{string, string}> */
    public static function parameterAttributes(): iterable
    {
        $a = '\\Photon\\Attributes\\';
        yield 'constant-time arguments' => ["#[{$a}ConstantTime(['x'])]", '(int $x): int'];
        yield 'twice' => ["#[{$a}ConstantTime, {$a}ConstantTime]", '(int $x): int'];
        yield 'second kernel' => ["#[{$a}ConstantTime, GPU]", '(int $x): int'];
        yield 'public without secrets' => ['', "(#[{$a}NotSecret] int \$x): int"];
        yield 'secret and public' => ['', "(#[{$a}Secret, {$a}NotSecret] int \$x): int"];
        yield 'secret argument' => ['', "(#[{$a}Secret(1)] int \$x): int"];
        yield 'unknown' => ['', "(#[\\Other] int \$x): int"];
        yield 'two ranges' => ['', "(#[{$a}UInt8, {$a}UInt32] int \$x): int"];
        yield 'range order' => ['', "(#[{$a}Range(5, 1)] int \$x): int"];
        yield 'range expression' => ['', "(#[{$a}Range(0, 1 << 8)] int \$x): int"];
        yield 'range arity' => ['', "(#[{$a}Range(0)] int \$x): int"];
        yield 'alias argument' => ['', "(#[{$a}UInt8(0, 3)] int \$x): int"];
        yield 'index argument' => ['', "(#[{$a}Row(1)] int \$r, float \$x): int"];
        yield 'row and column' => ['', "(#[{$a}Row, {$a}Column] int \$r, float \$x): int"];
        yield 'index range' => ['', "(#[{$a}Column, {$a}Range(0, 3)] int \$c, float \$x): int"];
        yield 'secret index' => ['', "(#[{$a}Column, {$a}Secret] int \$c, float \$x): int"];
        yield 'only indexes' => ['', "(#[{$a}Row] int \$r, #[{$a}Column] int \$x): int"];
    }

    public function testIndexParametersRequireInts(): void
    {
        try {
            $this->analyze('return $x;', '', '(#[\\Photon\\Attributes\\Row] float $r, float $x): float');
            self::fail('Expected rejection');
        } catch (CompilationException $error) {
            self::assertSame('PHT2001', $error->id);
            self::assertStringEndsWith('#[Row] and #[Column] require an int parameter', $error->getMessage());
        }
    }

    #[DataProvider('parameterAttributes')]
    public function testParameterAttributeErrors(string $prefix, string $signature): void
    {
        try {
            $this->analyze('return $x;', $prefix, $signature);
            self::fail('Expected rejection');
        } catch (CompilationException $error) {
            self::assertContains($error->id, ['PHT1002', 'PHT1003']);
        }
    }

    /** @return iterable<string, array{string, string, string}> */
    public static function outputAttributes(): iterable
    {
        $o = '\\Photon\\Attributes\\Output';
        yield 'int result as float' => ["#[$o(\\Photon\\Memory\\FloatType::Float32)]", '(int $x): int', 'PHT2001'];
        yield 'float result as int' => ["#[$o(\\Photon\\Memory\\IntegerType::UInt8)]", '(float $x): float', 'PHT2001'];
        yield 'not a type' => ["#[$o(8)]", '(int $x): int', 'PHT1002'];
        yield 'unknown case' => ["#[$o(\\Photon\\Memory\\IntegerType::UInt7)]", '(int $x): int', 'PHT1002'];
        yield 'other enum' => ["#[$o(\\Photon\\Attributes\\UInt8::UInt8)]", '(int $x): int', 'PHT1002'];
        yield 'twice' => ["#[$o(\\Photon\\Memory\\IntegerType::UInt8), $o(\\Photon\\Memory\\IntegerType::UInt8)]", '(int $x): int', 'PHT1002'];
        yield 'two arguments' => ["#[$o(\\Photon\\Memory\\IntegerType::UInt8, 1)]", '(int $x): int', 'PHT1002'];
    }

    #[DataProvider('outputAttributes')]
    public function testOutputAttributeErrors(string $prefix, string $signature, string $code): void
    {
        $this->expectExceptionMessage($code);
        $this->analyze('return $x;', $prefix, $signature);
    }

    public function testOutputAttribute(): void
    {
        $kernel = $this->analyze('return $x > 0.5;', '#[\Photon\Attributes\Output(type: \Photon\Memory\IntegerType::UInt8)]', '(float $x): bool');
        self::assertSame(IntegerType::UInt8, $kernel->function->getAttribute('photon.output'));
        $kernel = $this->analyze('return $x;', "use Photon\\Memory\\FloatType as F;\n#[\\Photon\\Attributes\\Output(F::Float32)]", '(float $x): float');
        self::assertSame(FloatType::Float32, $kernel->function->getAttribute('photon.output'));
        self::assertNull($this->analyze('return $x;')->function->getAttribute('photon.output'));
    }

    /** @return iterable<string, array{string, string, string, string}> */
    public static function tableErrors(): iterable
    {
        $t = '#[\\Photon\\Attributes\\Table(\\Photon\\Memory\\IntegerType::UInt8)]';
        yield 'not an array' => ['return $t;', '', "(int \$k, $t int \$t): int", 'PHT2001'];
        yield 'array without table' => ['return $k;', '', '(int $k, array $t): int', 'PHT2001'];
        yield 'no element type' => ['return $k;', '', '(int $k, #[\\Photon\\Attributes\\Table] array $t): int', 'PHT1002'];
        yield 'table with range' => ['return $k;', '', "(int \$k, $t #[\\Photon\\Attributes\\UInt8] array \$t): int", 'PHT1003'];
        yield 'whole table' => ['return $t;', '', "(int \$k, $t array \$t): int", 'PHT1004'];
        yield 'assigned table' => ['$t = 1; return $k;', '', "(int \$k, $t array \$t): int", 'PHT1004'];
        yield 'written element' => ['$t[0] = 1; return $k;', '', "(int \$k, $t array \$t): int", 'PHT1004'];
        yield 'float index' => ['return $t[$x];', '', "(float \$x, $t array \$t): int", 'PHT2003'];
        yield 'missing index' => ['return $t[];', '', "(int \$k, $t array \$t): int", 'PHT1004'];
        yield 'local array' => ['return $k[0];', '', '(int $k): int', 'PHT1004'];
        yield 'int read as float' => ['return $t[$k];', '', "(int \$k, $t array \$t): float", 'PHT2003'];
        yield 'unproven sum' => ['return $k + $t[0];', '', "(int \$k, #[\\Photon\\Attributes\\Table(\\Photon\\Memory\\IntegerType::Int64)] array \$t): int", 'PHT2004'];
        yield 'secret index' => ['return $t[$k];', '#[\\Photon\\Attributes\\ConstantTime]', "(int \$k, $t array \$t): int", 'PHT5004'];
        yield 'secret derived index' => ['$j = $k & 7; return $t[$j];', '', "(#[\\Photon\\Attributes\\Secret] int \$k, $t array \$t): int", 'PHT5004'];
    }

    #[DataProvider('tableErrors')]
    public function testTableErrors(string $body, string $prefix, string $signature, string $code): void
    {
        $this->expectExceptionMessage($code);
        $this->analyze($body, $prefix, $signature);
    }

    public function testTablesReadElementsWithinTheirTypeRange(): void
    {
        $t = '#[\Photon\Attributes\Table(\Photon\Memory\IntegerType::UInt8)]';
        // UInt8 elements sum without overflow, and a public index may read a secret table.
        $kernel = $this->analyze('return $t[$k] + $t[$k + 1] * 256;', '#[\Photon\Attributes\ConstantTime]', "(#[\Photon\Attributes\NotSecret, \Photon\Attributes\UInt8] int \$k, $t array \$t): int");
        self::assertSame(IntegerType::UInt8, $kernel->function->params[1]->getAttribute('photon.table'));
        $kernel = $this->analyze('return $t[$k] * 0.5;', '', '(int $k, #[\Photon\Attributes\Table(\Photon\Memory\FloatType::Float32)] array $t): float');
        self::assertSame(FloatType::Float32, $kernel->function->params[1]->getAttribute('photon.table'));
    }

    public function testSecretParametersMakeAKernelConstantTime(): void
    {
        $kernel = $this->analyze(
            'return $key ^ $nonce;',
            '',
            '(#[\Photon\Attributes\Secret] int $key, #[\Photon\Attributes\Range(-3, 7)] int $nonce): int',
        );
        self::assertSame(['nonce'], $kernel->function->getAttribute('photon.public'));
        self::assertSame([-3, 7], $kernel->function->params[1]->getAttribute('photon.range'));
        $kernel = $this->analyze('return $x ^ $y;', '#[\Photon\Attributes\ConstantTime]', '(int $x, #[\Photon\Attributes\NotSecret] int $y): int');
        self::assertSame(['y'], $kernel->function->getAttribute('photon.public'));
        self::assertNull($this->analyze('return $x;')->function->getAttribute('photon.public'));
        $this->expectExceptionMessage('PHT5001');
        $this->analyze('$r = 0; if ($key > 0) { $r = 1; } return $r;', '', '(#[\Photon\Attributes\Secret] int $key): int');
    }

    /** @return iterable<string, array{string, string}> */
    public static function provenRanges(): iterable
    {
        $u32 = '(#[\Photon\Attributes\UInt32] int $x, #[\Photon\Attributes\UInt32] int $y): int';
        yield 'word sum' => ['return ($x + $y) & 0xFFFFFFFF;', $u32];
        yield 'word difference' => ['return ($x - $y) & 0xFFFFFFFF;', $u32];
        yield 'rotation' => ['return (($x << 7) | ($x >> 25)) & 0xFFFFFFFF;', $u32];
        yield 'masked product' => ['return ($x & 0xFFFF) * ($y & 0xFFFF) + $x;', $u32];
        yield 'loop carried mask' => ['for ($i = 0; $i < 20; ++$i) { $x = ($x + $y + $i) & 0xFFFFFFFF; } return $x;', $u32];
        yield 'loop local' => ['for ($i = 0; $i < 3; ++$i) { $t = $x >> 1; } return $t + $t;', $u32];
        yield 'bytes' => ['return $x * $y * 255 + -$x;', '(#[\Photon\Attributes\UInt8] int $x, #[\Photon\Attributes\UInt8] int $y): int'];
        yield 'signed words' => ['return $x * $y - $x;', '(#[\Photon\Attributes\Int32] int $x, #[\Photon\Attributes\Int32] int $y): int'];
        yield 'remainder' => ['return ($x % 1000) * ($x % 1000) + intdiv($x, 1 << 40) * 7;', '(int $x): int'];
        yield 'halved quotient' => ['return -intdiv($x, 2);', '(int $x): int'];
        yield 'intrinsics' => ['return \Photon\u32\mul($x, $x) * \Photon\u8\add($x, 1) + \Photon\u64\shr($x, 40);', '(int $x): int'];
        yield 'counter' => ['$s = 0; for ($i = 0; $i < 100; ++$i) { $s = $i * $i + 5; } return $s * 2;', '(int $x): int'];
        yield 'branches' => ['if ($x > 0) { $t = $x & 3; } else { $t = 7; } return $t * 100;', '(int $x): int'];
        yield 'ternary' => ['$t = $x > 0 ? $x & 3 : 7; return $t * 100;', '(int $x): int'];
        yield 'cast bool' => ['return (int) ($x > 0) * 1000 + (int) (bool) $x;', '(int $x): int'];
        yield 'nested ranges' => ['$s = 0; for ($i = 0; $i < 100; ++$i) { for ($j = 0; $j < 100; ++$j) { $s = $i * $j + $s % 7; } } return $s * 2;', '(int $x): int'];
        yield 'guard' => ['if ($x < 0 || $x > 1000) { return 0; } return $x * $x;', '(int $x): int'];
        yield 'guarded branches' => ['if ($x >= 1 << 31) { return -1; } elseif ($x > -10) { return $x * $x; } else { return 0; }', '(int $x): int'];
        yield 'narrowed ternary' => ['return $x >= 0 && $x <= 0xFFFF ? $x * $x : 0;', '(int $x): int'];
        yield 'negated guard' => ['if (!($x >= 0 && 1000 >= $x)) { return 0; } return $x * $x;', '(int $x): int'];
    }

    public function testCallChainsAnalyzeEachCallOnce(): void
    {
        // Each function calls the next twice: 2^24 inlined walks without memoisation.
        $functions = 'function f24(int $a): int { return $a & 0xFF; }';
        for ($k = 23; $k >= 0; --$k) {
            $next = $k + 1;
            $functions .= sprintf(' function f%d(int $a): int { if ($a > 0) { return f%2$d($a) + f%2$d($a ^ 1); } return f%2$d($a); }', $k, $next);
        }
        $start = hrtime(true);
        $kernel = $this->analyze('return f0($x);', $functions . "\n#[\\Photon\\Attributes\\ConstantTime]", '(#[\Photon\Attributes\NotSecret] int $x): int');
        self::assertSame('compute', $kernel->function->name->toString());
        self::assertLessThan(5.0, (hrtime(true) - $start) / 1e9);
    }

    #[DataProvider('provenRanges')]
    public function testRangesProveIntegerArithmetic(string $body, string $signature): void
    {
        self::assertSame('compute', $this->analyze($body, '', $signature)->function->name->toString());
    }

    /** @return iterable<string, array{string}> */
    public static function unprovenQuotients(): iterable
    {
        // intdiv(PHP_INT_MIN, 1) is PHP_INT_MIN, whose negation is a float.
        yield 'negated quotient by one' => ['return -intdiv($x, 1);'];
        yield 'negated quotient by any int' => ['return -intdiv($x, $y);'];
        yield 'shifted quotient' => ['return (intdiv($x, 1) >> 1) + (1 << 62) + 1;'];
    }

    #[DataProvider('unprovenQuotients')]
    public function testQuotientRangesIncludeTheSmallestInt(string $body): void
    {
        $this->expectExceptionMessage('PHT2004');
        $this->analyze($body, '', '(int $x, int $y): int');
    }

    public function testDiagnosticPointsToFailingExpression(): void
    {
        try {
            $this->analyze(<<<'PHP'
            $a = $x + 1;
            if ($a >= 0.0) {
                $a += $missing;
            }
            return $a;
            PHP);
            self::fail('Expected an undefined variable diagnostic');
        } catch (CompilationException $error) {
            self::assertSame(10, $error->sourceLine);
            self::assertStringContainsString('$missing', $error->getMessage());
        }
    }

    public function testParserErrors(): void
    {
        $this->expectException(SourceResolutionException::class);
        $this->analyze('return +;');
    }

    public function testAmbiguousDeclaration(): void
    {
        $this->expectException(SourceResolutionException::class);
        $this->analyze('return $x;', 'function compute() {}');
    }

    public function testMissingFile(): void
    {
        $this->expectException(SourceResolutionException::class);
        (new Frontend())->analyzeFile($this->file . '.missing', 'foo');
    }
}
