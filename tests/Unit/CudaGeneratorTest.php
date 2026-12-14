<?php

declare(strict_types=1);

use Photon\Codegen\Cuda\Generator;
use Photon\Compiler\IR;
use Photon\Compiler\Lowering\Compiler;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\CompilationException;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';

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
    }

    #[DataProvider('expressions')]
    public function testExpressions(string $name, string $expected): void
    {
        $cuda = (new Generator())->generate((new Compiler())->compile($name));
        self::assertStringContainsString($expected, $cuda);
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
