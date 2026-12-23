<?php

declare(strict_types=1);

use Photon\Codegen\Cuda\Generator;
use Photon\Codegen\Cuda\Symbols;
use Photon\Codegen\Cuda\ReductionGenerator;
use Photon\Runtime\Reduction;
use Photon\Memory\FloatType;
use Photon\Memory\IntegerType;
use Photon\Compiler\IR;
use Photon\Compiler\Lowering\Compiler;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\CompilationException;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';
require_once __DIR__ . '/../Fixtures/integers.php';
require_once __DIR__ . '/../Fixtures/mixed.php';
require_once __DIR__ . '/../Fixtures/tables.php';
require_once __DIR__ . '/../Fixtures/returns.php';
require_once __DIR__ . '/../Fixtures/indexes.php';
require_once __DIR__ . '/../Fixtures/geometry.php';
require_once __DIR__ . '/../Fixtures/calls.php';
require_once __DIR__ . '/../Fixtures/casts.php';

final class CudaGeneratorTest extends TestCase
{
    /** @return iterable<string, array{string, string, string}> */
    public static function snapshots(): iterable
    {
        yield 'norm' => ['norm', '../../examples/norm.php', 'calculate'];
        yield 'control' => ['series', '../Fixtures/control.php', 'Analysis\series'];
        yield 'short circuit' => ['guarded', '../Fixtures/functions.php', 'Second\guarded'];
    }

    #[DataProvider('snapshots')]
    public function testGeneratedSource(string $snapshot, string $file, string $name): void
    {
        $compiler = new Compiler();
        $generator = new Generator();
        $kernel = $compiler->compileFile(__DIR__ . '/' . $file, $name);
        $source = $generator->generate($kernel);
        self::assertStringEqualsFile(__DIR__ . "/../Fixtures/$snapshot.cu", $source);
        $generator->generate($compiler->compile('First\add'));
        self::assertSame($source, $generator->generate($kernel));
    }

    public function testIntegerKernelsUseTheElementType(): void
    {
        $compiler = new Compiler();
        $generator = new Generator();
        $mix = $compiler->compile('Bits\mix');
        $bytes = $generator->generate($mix, IntegerType::UInt8);
        self::assertStringContainsString('photon_map_u8(', $bytes);
        self::assertStringContainsString('const unsigned char* input0', $bytes);
        self::assertStringContainsString('unsigned char* out', $bytes);
        self::assertStringContainsString('long long v0 = (long long)input0[i];', $bytes);
        self::assertStringContainsString('photon_shl(', $bytes);
        self::assertStringContainsString('photon_mod(', $bytes);
        self::assertStringNotContainsString('photon_u64_add', $bytes);
        $words = $generator->generate($compiler->compile('Bits\words'), IntegerType::UInt32, 'bs');
        self::assertStringContainsString('photon_map_f32_bs(', $words);
        self::assertStringContainsString('const unsigned int* input0', $words);
        self::assertStringContainsString('long long v1 = (long long)input1;', $words);
        self::assertStringContainsString('__funnelshift_l', $words);
        $signed = $generator->generate($compiler->compile('Bits\power'), IntegerType::Int32);
        self::assertStringContainsString('const int* input0', $signed);
        // Dependencies precede the helpers that call them.
        self::assertLessThan(strpos($signed, 'photon_mod_pow('), (int) strpos($signed, 'photon_mod_times('));
        self::assertStringContainsString('photon_map(', $generator->generate($mix, IntegerType::UInt64));
        self::assertSame(
            $generator->generate($mix, IntegerType::Int64),
            $generator->generate($mix, IntegerType::UInt64),
        );
        // Int parameters default to Int64 buffers on float backends.
        self::assertSame($generator->generate($mix, IntegerType::Int64), $generator->generate($mix));
        try {
            $generator->generate($mix, FloatType::Float64, '', [FloatType::Float64, IntegerType::Int64]);
            self::fail('A float buffer reached an int parameter');
        } catch (CompilationException $error) {
            self::assertStringContainsString('Int parameter $a requires integer buffers', $error->getMessage());
        }
        $this->expectExceptionMessage('Float parameter $a requires floating-point buffers');
        $generator->generate($compiler->compile('Bits\float'), IntegerType::Int64, '', [IntegerType::Int64]);
    }

    public function testParametersAndOutputsHaveTheirOwnElementTypes(): void
    {
        $generator = new Generator();
        $scale = (new Compiler())->compile('Mixed\\scale');
        $source = $generator->generate($scale, FloatType::Float64, '', [IntegerType::UInt8, FloatType::Float32]);
        self::assertStringContainsString('const unsigned char* input0', $source);
        self::assertStringContainsString('double v1 = (double)input1[i];', $source);
        self::assertStringContainsString('double* out,', $source);
        $single = $generator->generate($scale, FloatType::Float32, 'bs', [IntegerType::Int32, null]);
        self::assertStringContainsString('photon_map_f32_bs(', $single);
        self::assertStringContainsString('const int* input0', $single);
        self::assertStringContainsString('float v1 = __uint_as_float(', $single);
        // Int results on a float backend default to Int64; an explicit output may narrow them.
        $bucket = (new Compiler())->compile('Mixed\\bucket');
        self::assertStringContainsString('long long* out,', $generator->generate($bucket));
        $narrow = $generator->generate($bucket, FloatType::Float64, '', [], IntegerType::UInt8);
        self::assertStringContainsString('photon_map_u8(', $narrow);
        self::assertStringContainsString('unsigned char* out,', $narrow);
        $this->expectExceptionMessage('Int results require an integer output');
        $generator->generate($bucket, FloatType::Float64, '', [], FloatType::Float64);
    }

    public function testEarlyReturnsLeaveTheThreadAndTernariesStayLazy(): void
    {
        $map = (new Generator())->generate((new Compiler())->compile('Returns\\clamp01'));
        self::assertStringContainsString("out[i] = __longlong_as_double(0x0000000000000000ULL); return;\n    }", $map);
        // The final return needs no exit.
        self::assertStringEndsWith("    out[i] = v0;\n}\n", $map);
        $ratio = (new Generator())->generate((new Compiler())->compile('Returns\\safeRatio'));
        self::assertStringContainsString('out[i] = ((v1 == __longlong_as_double(0x0000000000000000ULL)) ? __longlong_as_double(0x0000000000000000ULL) : photon_div(v0, v1, status));', $ratio);
        // A device function whose final if returns on every branch ends unreachable.
        $sign = (new Generator())->mapReduce((new Compiler())->compile('Returns\\sign'), Reduction::Sum);
        self::assertMatchesRegularExpression('/return __longlong_as_double\(0x0000000000000000ULL\);\n        }\n    }\n    __builtin_unreachable\(\);\n}/', $sign);
        $filter = (new Generator())->filter((new Compiler())->compile('Returns\\inBand'));
        self::assertStringContainsString('return false;', $filter);
        self::assertStringNotContainsString('out[i]', $filter);
        $printed = (new \Photon\Compiler\IR\Printer())->print((new Compiler())->compile('Returns\\safeRatio'));
        self::assertStringContainsString('return select(==(%b:Float64, 0:Float64):Boolean, 0:Float64, /(%a:Float64, %b:Float64):Float64):Float64', $printed);
    }

    public function testCalledFunctionsBecomeInlineDeviceFunctions(): void
    {
        $kernel = (new Compiler())->compile('Calls\\fade');
        self::assertSame(['Geometry\\lerp', 'Geometry\\clamp', 'Calls\\smoothstep'], array_keys($kernel->helpers));
        $source = (new Generator())->generate($kernel, FloatType::Float32);
        $clamp = Symbols::function('Geometry\\clamp');
        $smooth = Symbols::function('Calls\\smoothstep');
        self::assertMatchesRegularExpression('/^photon_fn_Geometry_clamp_[0-9a-f]{8}$/', $clamp);
        self::assertStringContainsString("static __device__ __forceinline__ float $clamp(float v0, float v1, float v2, int* status)", $source);
        // Callees come first, and min and max are emitted once.
        self::assertLessThan(strpos($source, "float $smooth("), strpos($source, "float $clamp("));
        self::assertSame(1, preg_match_all('/float photon_max2?\(/', $source));
        self::assertStringContainsString('out[i] = ' . Symbols::function('Geometry\\lerp') . "(v1, v2, $smooth(0.0f, 1.0f, v0, status), status);", str_replace(['__uint_as_float(0x00000000U)', '__uint_as_float(0x3f800000U)'], ['0.0f', '1.0f'], $source));
        $printed = (new \Photon\Compiler\IR\Printer())->print((new Compiler())->compile('Calls\\halfOf'));
        self::assertStringContainsString('function Geometry\\lerp(%a:Float64, %b:Float64, %t:Float64) -> Float64 {', $printed);
        self::assertStringContainsString('return call Geometry\\lerp(convert(0:Int64):Float64, convert(%n:Int64):Float64, 0.5:Float64):Float64', $printed);
        $collatz = (new Generator())->generate((new Compiler())->compile('Calls\\collatz'), IntegerType::Int64);
        // The kernel and a called function share the shift helpers.
        self::assertSame(1, substr_count($collatz, 'long long photon_shl('));
        self::assertStringContainsString('static __device__ __forceinline__ long long ' . Symbols::function('Calls\\step') . '(long long v0, int* status)', $collatz);
    }

    public function testCastsAndNestedLoops(): void
    {
        $truncate = (new Generator())->generate((new Compiler())->compile('Casts\\truncate'), FloatType::Float32);
        self::assertStringContainsString('static __device__ __forceinline__ long long photon_truncate(double x)', $truncate);
        self::assertStringContainsString('out[i] = photon_truncate(v0);', $truncate);
        $truthy = (new Generator())->generate((new Compiler())->compile('Casts\\truthy'));
        self::assertStringContainsString('((v0 != __longlong_as_double(0x0000000000000000ULL)) ? __longlong_as_double(0x3ff0000000000000ULL) : __longlong_as_double(0x0000000000000000ULL))', $truthy);
        $pairs = (new Generator())->generate((new Compiler())->compile('Casts\\pairs'), IntegerType::Int64);
        self::assertSame(2, substr_count($pairs, 'for (int k = 0; k < 40; ++k, '));
    }

    public function testTablesTakeAnAddressAndALengthSlot(): void
    {
        $kernel = (new Compiler())->compile('Tables\\chain');
        self::assertSame('btsts', Generator::layout($kernel));
        $source = (new Generator())->generate($kernel);
        self::assertStringContainsString('void photon_map_btsts(', $source);
        self::assertStringContainsString('const unsigned char* input1,', $source);
        self::assertStringContainsString('unsigned long long input2,', $source);
        self::assertStringContainsString('const int* input3,', $source);
        self::assertStringContainsString('photon_table_int32(input3, input4, (photon_table_uint8(input1, input2, (v0 & 255LL), status) + 1LL), status)', $source);
        self::assertStringContainsString('if (k < 0 || (unsigned long long)k >= length) {', $source);
        self::assertStringContainsString('atomicExch(status, 6);', $source);
        $float = (new Generator())->generate((new Compiler())->compile('Tables\\curve'), FloatType::Float32, 'bsts', [IntegerType::UInt8, null, FloatType::Float64]);
        self::assertStringContainsString('void photon_map_f32_bsts(', $float);
        self::assertStringContainsString('static __device__ __forceinline__ float photon_table_float64(const double* table', $float);
        self::assertSame('', Generator::layout((new Compiler())->compile('Second\\add')));
        try {
            (new Generator())->generate($kernel, layout: 'bsbsb');
            self::fail('Expected a layout error');
        } catch (\InvalidArgumentException $error) {
            self::assertSame('Invalid CUDA argument layout', $error->getMessage());
        }
        $this->expectExceptionMessage('Table $first requires a UInt8 buffer');
        (new Generator())->generate($kernel, types: [IntegerType::Int64, IntegerType::UInt32, IntegerType::Int32]);
    }

    public function testMultiwordKernels(): void
    {
        $generator = new \Photon\Codegen\Cuda\MultiwordGenerator();
        $add = $generator->generate('add', 4, '');
        self::assertStringContainsString('#define L 4', $add);
        self::assertStringContainsString('void photon_map(', $add);
        self::assertStringContainsString('const u64* p1 = (const u64*)input1 + i * L;', $add);
        $power = $generator->generate('modpow', 32, 'btsts');
        self::assertStringContainsString('void photon_map_btsts(', $power);
        self::assertStringContainsString('const u64* p1 = (const u64*)input1;', $power);
        self::assertStringContainsString('const u64* p2 = (const u64*)input3;', $power);
        self::assertStringContainsString('photon_swap(x0, x1, swap);', $power);
        foreach ([['modmul', 4, 'bbb'], ['add', 4, 'bbts'], ['div', 4, ''], ['add', 65, '']] as [$operation, $limbs, $layout]) {
            try {
                $generator->generate($operation, $limbs, $layout);
                self::fail("Expected an error for $operation $limbs $layout");
            } catch (\InvalidArgumentException) {
            }
        }
    }

    public function testIndexParametersDeriveFromTheRowLength(): void
    {
        $kernel = (new Compiler())->compile('Indexes\\lower');
        self::assertSame('bss', Generator::layout($kernel));
        $source = (new Generator())->generate($kernel);
        self::assertStringContainsString('photon_map_bss(', $source);
        self::assertStringContainsString('long long v1 = (long long)(i / input1);', $source);
        self::assertStringContainsString('long long v2 = (long long)(i % input2);', $source);
        self::assertStringContainsString('%row:Int64 row, %column:Int64 column', (new \Photon\Compiler\IR\Printer())->print($kernel));
    }

    public function testMatrixKernels(): void
    {
        $generator = new \Photon\Codegen\Cuda\MatrixGenerator();
        $product = $generator->matmul(FloatType::Float32);
        foreach (['photon_matmul(', '__shared__ float as[16][65];', 'acc[i][j] = acc[i][j] + x[i] * y[j];'] as $needle) {
            self::assertStringContainsString($needle, $product);
        }
        self::assertStringContainsString('const unsigned char* a', $generator->transpose(IntegerType::UInt8));
        self::assertStringContainsString('__shared__ double tile[32][33];', $generator->transpose(FloatType::Float64));
    }

    public function testBlockAlgorithms(): void
    {
        $generator = new \Photon\Codegen\Cuda\BlockGenerator();
        $scan = $generator->scan(Reduction::Sum, FloatType::Float32);
        foreach (['photon_scan_f32(', 'photon_scan_f32_acc(', 'photon_scan_f32_add(', '__shared__ float values[256];'] as $needle) {
            self::assertStringContainsString($needle, $scan);
        }
        self::assertStringContainsString('(unsigned long long)(long long)(input[k])', $generator->scan(Reduction::Max, IntegerType::Int32));
        $sort = $generator->sort(FloatType::Float64);
        foreach (['photon_sort(', 'photon_sort_scatter(', 'photon_sort_counts_acc(', 'photon_sort_counts_add(', '__ballot_sync'] as $needle) {
            self::assertStringContainsString($needle, $sort);
        }
        self::assertStringContainsString('^ 0x80000000u', $generator->sort(IntegerType::Int32));
        self::assertStringNotContainsString('from', $sort);
        $argsort = $generator->sort(IntegerType::UInt8, true);
        foreach (['photon_argsort_uint8(', 'photon_argsort_uint8_scatter(', 'photon_argsort_uint8_counts_add(', 'to[at] = from ? from[i] : (unsigned int)i;'] as $needle) {
            self::assertStringContainsString($needle, $argsort);
        }
        $gather = $generator->gather(FloatType::Float32, IntegerType::Int32);
        foreach (['void photon_map_f32_bts(', 'const unsigned int* input1', '(unsigned long long)(long long)(input0[i])', 'atomicExch(status, 9);'] as $needle) {
            self::assertStringContainsString($needle, $gather);
        }
        self::assertStringContainsString('atomicExch(status, 7);', $generator->histogram(IntegerType::UInt8));
        $this->expectException(\InvalidArgumentException::class);
        $generator->scan(Reduction::BitAnd, FloatType::Float64);
    }

    public function testIntegerReductionsAndCompaction(): void
    {
        $generator = new ReductionGenerator();
        $sum = $generator->integer(Reduction::Sum, IntegerType::Int32);
        self::assertStringContainsString('void photon_reduce_int32(', $sum);
        self::assertStringContainsString('void photon_reduce_int32_fold(', $sum);
        self::assertStringContainsString('(unsigned long long)(long long)(input0[i])', $sum);
        self::assertStringContainsString('(long long)b < (long long)a ? b : a', $generator->integer(Reduction::Min, IntegerType::UInt8));
        self::assertStringContainsString('values[lane] = b < a ? b : a;', $generator->integer(Reduction::Min, IntegerType::UInt64));
        self::assertStringContainsString('a = a ^ b;', $generator->integer(Reduction::BitXor, IntegerType::UInt32));
        $compact = (new \Photon\Codegen\Cuda\CompactionGenerator())->generate(IntegerType::UInt8, FloatType::Float32);
        self::assertStringContainsString('photon_compact_uint8_scatter(', $compact);
        self::assertStringContainsString('unsigned char* out,', $compact);
        self::assertStringContainsString('photon_keep(float x)', $compact);
        $fused = (new Generator())->mapReduce((new Compiler())->compile('Mixed\\lowBits'), Reduction::Max, FloatType::Float64, '', [IntegerType::UInt8, null]);
        self::assertStringContainsString('void photon_map_reduce_int64(', $fused);
        self::assertStringContainsString('(long long)photon_value(', $fused);
        $this->expectException(\InvalidArgumentException::class);
        $generator->generate(Reduction::BitAnd, FloatType::Float64);
    }

    public function testDeclaredRangesAreCheckedUnlessTheElementTypeImpliesThem(): void
    {
        $compiler = new Compiler();
        $generator = new Generator();
        $checks = static fn (string $source): int => substr_count($source, 'atomicExch(status, 5)');
        $affine = $compiler->compile('Bits\\affine');
        self::assertSame([0, 255], $affine->parameters[0]->range);
        self::assertSame(2, $checks($generator->generate($affine, IntegerType::Int64)));
        // UInt8 elements satisfy both declared ranges; a broadcast scalar is not stored as UInt8.
        self::assertSame(0, $checks($generator->generate($affine, IntegerType::UInt8)));
        self::assertSame(1, $checks($generator->generate($affine, IntegerType::UInt8, 'bs')));
        self::assertStringContainsString('if (v1 < -1000LL || v1 > 1000LL)', $generator->generate($affine, IntegerType::UInt8, 'bs'));
        $quarter = $compiler->compile('Bits\\quarter');
        self::assertSame(0, $checks($generator->generate($quarter, IntegerType::UInt32)));
        self::assertSame(4, $checks($generator->generate($quarter, IntegerType::Int32)));
        // Proven integer arithmetic compiles to plain 64-bit operators.
        self::assertStringContainsString('((v0 + v1) & 4294967295LL)', $generator->generate($quarter, IntegerType::UInt32));
    }

    public function testFilterFusesThePredicateIntoCompaction(): void
    {
        $compiler = new Compiler();
        $generator = new Generator();
        $source = $generator->filter($compiler->compile('Predicate\\inside'), layout: 'bss');
        self::assertStringContainsString('static __device__ __forceinline__ bool photon_predicate(', $source);
        self::assertStringContainsString('return v3;', $source);
        self::assertStringContainsString('extern "C" __global__ void photon_filter_bss(', $source);
        self::assertStringContainsString('void photon_filter_bss_scan(', $source);
        self::assertStringContainsString('void photon_filter_bss_scatter(', $source);
        self::assertStringContainsString('photon_predicate(input0, input1, input2, i, status)', $source);
        self::assertStringNotContainsString('out[i] =', $source);
        $single = $generator->filter($compiler->compile('Predicate\\above'), FloatType::Float32);
        self::assertStringContainsString('void photon_filter_f32(', $single);
        self::assertStringContainsString('const float* input0', $single);
    }

    public function testMapReduceEmbedsTheKernel(): void
    {
        $compiler = new Compiler();
        $generator = new Generator();
        $source = $generator->mapReduce($compiler->compile('Second\\divide'), Reduction::Max, layout: 'bs');
        self::assertStringContainsString('static __device__ __forceinline__ double photon_value(', $source);
        self::assertStringContainsString('return photon_div(v0, v1, status);', $source);
        self::assertStringContainsString("void photon_map_reduce_bs(\n    const double* input0, unsigned long long input1, double* output, unsigned long long n, int* status)", $source);
        self::assertStringContainsString('a = photon_value(input0, input1, i, status);', $source);
        self::assertStringContainsString('double b = photon_value(input0, input1, j, status);', $source);
        self::assertStringContainsString("void photon_map_reduce_bs_fold(\n    const double* input, double* output, unsigned long long n)", $source);
        self::assertStringContainsString('fmax(a, b)', $source);
        self::assertStringNotContainsString('out[i] =', $source);
        $single = $generator->mapReduce($compiler->compile('Predicate\\above'), Reduction::Sum, FloatType::Float32);
        self::assertStringContainsString('static __device__ __forceinline__ float photon_value(', $single);
        self::assertStringContainsString('return (v0 > v1);', $single);
        self::assertStringContainsString('void photon_map_reduce_f32(', $single);
        self::assertStringContainsString('void photon_map_reduce_f32_fold(', $single);
        // The fold pass is the plain reduction under another entry name.
        $plain = (new ReductionGenerator())->generate(Reduction::Sum, FloatType::Float32);
        $kernel = substr($plain, (int) strpos($plain, 'extern "C"'));
        self::assertStringContainsString(str_replace('photon_reduce_f32(', 'photon_map_reduce_f32_fold(', $kernel), $single);
    }

    public function testFilterRejectsFloatKernelsAndScalarValues(): void
    {
        $compiler = new Compiler();
        $generator = new Generator();
        try {
            $generator->filter($compiler->compile('First\\add'));
            self::fail('Float kernels must not filter');
        } catch (CompilationException $error) {
            self::assertStringContainsString('returns bool', $error->getMessage());
        }
        $this->expectException(\InvalidArgumentException::class);
        $generator->filter($compiler->compile('Predicate\\above'), layout: 'sb');
    }

    /** @return iterable<array{string, string}> */
    public static function expressions(): iterable
    {
        yield ['First\duplicate', 'out[i] = (v0 + v0);'];
        yield ['First\subtract', 'out[i] = (v0 - v1);'];
        yield ['First\single', 'out[i] = (v0 + v0);'];
        yield ['Second\math', 'fabs(v0)'];
        yield ['Second\math', 'pow(v0, static_cast<double>(2LL))'];
        yield ['Second\iterate', 'out[i] = (v3 + (v2 * static_cast<double>(v4)));'];
        yield ['Second\divide', 'out[i] = photon_div(v0, v1, status);'];
        yield ['Second\inverse', 'out[i] = (((asin(v0) + acos(v0)) + atan(v0)) + atan2(v0, v1));'];
        yield ['Second\hyperbolic', 'acosh((fabs(v0) + __longlong_as_double(0x3ff0000000000000ULL)))'];
        yield ['Second\exponents', 'out[i] = (expm1(v0) + log1p(v0));'];
        yield ['Second\nearest', 'out[i] = round(v0);'];
        yield ['Second\remainder', 'out[i] = fmod(v0, v1);'];
        yield ['Second\ratio', 'out[i] = (v0 / v1);'];
        yield ['Second\length', 'out[i] = hypot(v0, v1);'];
        yield ['Second\angles', '(v0 / __longlong_as_double(0x4066800000000000ULL)) * __longlong_as_double(0x400921fb54442d18ULL)'];
        yield ['Second\smallest', 'out[i] = photon_min(photon_min(v0, v1), v2);'];
        yield ['Second\integers', 'fmod(static_cast<double>(7LL), static_cast<double>(4LL))'];
        yield ['Predicate\special', 'out[i] = (isnan(v0) || isinf(v0));'];
        yield ['Predicate\finite', 'out[i] = isfinite(v0);'];
    }

    #[DataProvider('expressions')]
    public function testExpressions(string $name, string $expected): void
    {
        $cuda = (new Generator())->generate((new Compiler())->compile($name));
        self::assertStringContainsString($expected, $cuda);
    }

    public function testSinglePrecisionMath(): void
    {
        $generator = new Generator();
        $compiler = new Compiler();
        $inverse = $generator->generate($compiler->compile('Second\inverse'), FloatType::Float32);
        self::assertStringContainsString('(((asinf(v0) + acosf(v0)) + atanf(v0)) + atan2f(v0, v1))', $inverse);
        $largest = (new Generator(false))->generate($compiler->compile('Second\largest'), FloatType::Float32);
        self::assertStringContainsString('float photon_max(float a, float b)', $largest);
        $special = $generator->generate($compiler->compile('Predicate\special'), FloatType::Float32);
        self::assertStringContainsString('(isnan(v0) || isinf(v0))', $special);
    }

    public function testMinMaxFollowThePairSemantics(): void
    {
        $compiler = new Compiler();
        $regular = (new Generator(false))->generate($compiler->compile('Second\smallest'));
        self::assertStringContainsString('return b < a ? b : a;', $regular);
        self::assertStringContainsString('out[i] = photon_max(v0, v1);', (new Generator(false))->generate($compiler->compile('Second\largest')));
        self::assertSame(1, substr_count($regular, 'photon_min(double a'));
        $frameless = (new Generator(true))->generate($compiler->compile('Second\largest'));
        self::assertStringContainsString("photon_max2(double a, double b)\n{\n    return a >= b ? a : b;", $frameless);
        self::assertStringContainsString('out[i] = photon_max2(v0, v1);', $frameless);
        self::assertStringNotContainsString('photon_min', $frameless);
        // PHP compiles only two-argument calls to frameless functions.
        $variadic = (new Generator(true))->generate($compiler->compile('Second\smallest'));
        self::assertStringContainsString('out[i] = photon_min(photon_min(v0, v1), v2);', $variadic);
        self::assertStringNotContainsString('photon_min2', $variadic);
        $filter = (new Generator(true))->filter($compiler->compile('Predicate\above'));
        self::assertStringNotContainsString('photon_max', $filter);
    }

    public function testZeroIterationsPreserveCounter(): void
    {
        $kernel = (new Compiler())->compileFile(__DIR__ . '/../Fixtures/control.php', 'Analysis\zero');
        $cuda = (new Generator())->generate($kernel);
        self::assertStringContainsString("v1 = 5LL;\n    for (int k = 0; k < 0; ++k, ++v1)", $cuda);
        self::assertStringContainsString('out[i] = (v0 + static_cast<double>(v1));', $cuda);
    }

    public function testRejectsUntrustedCallNamesEvenInHandBuiltIr(): void
    {
        $pos = new IR\Position('fixture.php', 2);
        $kernel = new IR\KernelFunction(
            $pos,
            'unsafe',
            [new IR\Parameter($pos, 'x', ScalarType::Float64)],
            ScalarType::Float64,
            [new IR\ReturnStatement($pos, new IR\FunctionCall($pos, 'sqrt(0); injected', []))],
        );
        $this->expectException(CompilationException::class);
        $this->expectExceptionMessage('PHT4001');
        (new Generator())->generate($kernel);
    }

    public function testLaunchParameterLimit(): void
    {
        $pos = new IR\Position('fixture.php', 1);
        $parameters = [];
        for ($i = 0; $i < 510; ++$i) {
            $parameters[] = new IR\Parameter($pos, 'x' . $i, ScalarType::Float64);
        }
        $kernel = new IR\KernelFunction(
            $pos,
            'large',
            $parameters,
            ScalarType::Float64,
            [new IR\ReturnStatement($pos, new IR\Constant($pos, 1.0))],
        );
        $this->expectException(CompilationException::class);
        $this->expectExceptionMessage('PHT4002');
        (new Generator())->generate($kernel);
    }
}
