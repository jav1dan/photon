<?php

declare(strict_types=1);

use Photon\Codegen\Cuda\Generator;
use Photon\Compiler\Frontend;
use Photon\Compiler\Lowering\Compiler;
use Photon\Exception\CompilationException;
use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';

final class CompilerTest extends TestCase
{
    public function testResolvesNamespaceAndPreservesOperandOrder(): void
    {
        $compiler = new Compiler();
        $generator = new Generator();
        $sum = $compiler->compile('First\add');
        self::assertSame('First\add', $sum->name);
        self::assertSame(12, $sum->body[0]->position->line);
        $source = $generator->generate($sum);
        self::assertSame($source, $generator->generate($compiler->compile('First\ADD')));
        self::assertStringContainsString('if (i >= n) return;', $source);
        self::assertStringContainsString('out[i] = (v0 + v1);', $source);
        self::assertStringNotContainsString('class', $source);
        self::assertStringContainsString('(v1 + v0)', $generator->generate($compiler->compile('Second\add')));
    }

    /** @return iterable<string, array{string, string}> */
    public static function invalid(): iterable
    {
        yield "attribute" => ["Second\\badAttribute", "1002"];
        foreach (['plain' => '1002', 'wrong' => '2001', 'extra' => '1004', 'reference' => '1003'] as $name => $code) {
            yield $name => ['First\\' . $name, $code];
        }
    }

    #[DataProvider('invalid')]
    public function testRejectsUnsupportedCode(string $name, string $code): void
    {
        $this->expectException(CompilationException::class);
        $this->expectExceptionMessageMatches("~PHT$code .*functions.php:[1-9]~");
        (new Generator())->generate((new Compiler())->compile($name));
    }

    public function testFrontendProducesCompilableNorm(): void
    {
        $frontend = new Frontend();
        $source = $frontend->analyze('Second\norm');
        self::assertSame('Second\norm', (string) $source->function->namespacedName);

        $cuda = (new Generator())->generate((new Compiler($frontend))->compile('Second\norm'));
        self::assertStringContainsString('out[i] = sqrt(((v0 * v0) + (v1 * v1)));', $cuda);
    }

    public function testMissingSource(): void
    {
        $this->expectException(CompilationException::class);
        (new Compiler())->compile('First\missing');
    }
}
