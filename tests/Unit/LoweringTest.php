<?php

declare(strict_types=1);

use Photon\Codegen\Cuda\Generator;
use Photon\Compiler\IR;
use Photon\Compiler\Lowering\Compiler;
use Photon\Compiler\TypeSystem\ScalarType;
use Photon\Exception\CompilationException;
use PHPUnit\Framework\TestCase;

require_once __DIR__ . '/../Fixtures/functions.php';

final class LoweringTest extends TestCase
{
    private const FILE = __DIR__ . '/../Fixtures/control.php';

    public function testLoadedAndFileCompilationAgree(): void
    {
        $compiler = new Compiler();
        $file = realpath(__DIR__ . '/../Fixtures/functions.php');
        self::assertNotFalse($file);
        $kernel = $compiler->compile('Second\norm');
        self::assertEquals($kernel, $compiler->compileFile($file, 'second\NORM'));
        self::assertSame(['x', 'y'], array_column($kernel->parameters, 'name'));
        self::assertSame(ScalarType::Float64, $kernel->returnType);
        $return = $kernel->body[0];
        self::assertInstanceOf(IR\ReturnStatement::class, $return);
        self::assertInstanceOf(IR\FunctionCall::class, $return->value);
        self::assertSame('sqrt', $return->value->name);
        $sum = $return->value->arguments[0];
        self::assertInstanceOf(IR\BinaryOperation::class, $sum);
        self::assertSame(IR\Arithmetic::Add, $sum->operator);
        self::assertInstanceOf(IR\BinaryOperation::class, $sum->left);
        self::assertSame(IR\Arithmetic::Multiply, $sum->left->operator);
    }

    public function testExplicitConversionsAndLoopCounter(): void
    {
        $kernel = (new Compiler())->compileFile(self::FILE, 'Analysis\series');
        $loop = $kernel->body[4];
        self::assertInstanceOf(IR\ForLoop::class, $loop);
        self::assertSame([2, -1, 4], [$loop->first, $loop->step, $loop->iterations]);
        self::assertSame(ScalarType::Int64, $loop->counter->type);
        $assignment = $loop->body[0];
        self::assertInstanceOf(IR\Assignment::class, $assignment);
        self::assertSame(self::FILE, $assignment->position->file);
        $lines = file($assignment->position->file);
        self::assertNotFalse($lines);
        self::assertSame('$value += sin($z * $i);', trim($lines[$assignment->position->line - 1]));
        $update = $assignment->value;
        self::assertInstanceOf(IR\BinaryOperation::class, $update);
        self::assertSame(IR\Arithmetic::Add, $update->operator);
        self::assertEquals($assignment->target, $update->left);
        self::assertInstanceOf(IR\FunctionCall::class, $update->right);
        $product = $update->right->arguments[0];
        self::assertInstanceOf(IR\BinaryOperation::class, $product);
        self::assertInstanceOf(IR\TypeConversion::class, $product->right);
        self::assertSame(ScalarType::Float64, $product->right->type);
        self::assertSame(ScalarType::Int64, $product->right->operand->type);
    }

    public function testLogicalOperandsRemainInSourceOrder(): void
    {
        $kernel = (new Compiler())->compileFile(self::FILE, 'Analysis\series');
        $assignment = $kernel->body[1];
        self::assertInstanceOf(IR\Assignment::class, $assignment);
        $and = $assignment->value;
        self::assertInstanceOf(IR\LogicalOperation::class, $and);
        self::assertSame(IR\Logic::AndAlso, $and->operator);
        self::assertInstanceOf(IR\Comparison::class, $and->left);
        self::assertSame(IR\Relation::NotIdentical, $and->left->operator);
        self::assertInstanceOf(IR\UnaryOperation::class, $and->right);
        self::assertSame(IR\Unary::Not, $and->right->operator);
        self::assertSame(ScalarType::Boolean, $assignment->target->type);
    }

    public function testZeroTripLoopRetainsInitialization(): void
    {
        $kernel = (new Compiler())->compileFile(self::FILE, 'Analysis\zero');
        $loop = $kernel->body[0];
        self::assertInstanceOf(IR\ForLoop::class, $loop);
        self::assertSame([5, 1, 0], [$loop->first, $loop->step, $loop->iterations]);
        self::assertCount(1, $loop->body);
        self::assertStringContainsString('convert(%i:Int64):Float64', (new IR\Printer())->print($kernel));
    }

    public function testDeterministicText(): void
    {
        $compiler = new Compiler();
        $printer = new IR\Printer();
        $text = $printer->print($compiler->compileFile(self::FILE, 'Analysis\series'));
        self::assertStringEqualsFile(__DIR__ . '/../Fixtures/series.ir', $text);
        self::assertSame($text, $printer->print($compiler->compileFile(self::FILE, 'Analysis\series')));
    }

    public function testBackendPreservesUpdatesBeforeReturn(): void
    {
        $kernel = (new Compiler())->compileFile(self::FILE, 'Analysis\updated');
        self::assertCount(2, $kernel->body);
        $cuda = (new Generator())->generate($kernel);
        self::assertStringContainsString('v0 = (v0 + __longlong_as_double(0x3fe0000000000000ULL));', $cuda);
        self::assertStringContainsString('out[i] = (v0 + v1);', $cuda);
    }

    public function testPredicatesReturnBool(): void
    {
        $compiler = new Compiler();
        $kernel = $compiler->compile('Predicate\above');
        self::assertSame(ScalarType::Boolean, $kernel->returnType);
        self::assertSame(ScalarType::Float64, $compiler->compile('First\add')->returnType);
        self::assertStringContainsString('out[i] = (v0 > v1);', (new Generator())->generate($kernel));
    }

    public function testPredicateMustReturnBoolExpression(): void
    {
        $this->expectException(CompilationException::class);
        $this->expectExceptionMessage('PHT2003');
        (new Compiler())->compile('Predicate\mismatch');
    }

    public function testIntegerReturnTypeIsRejected(): void
    {
        $this->expectException(CompilationException::class);
        $this->expectExceptionMessage('Expected a float or bool return type for these parameters');
        (new Compiler())->compile('Predicate\integer');
    }

    public function testInvalidSourceCannotBypassAnalysis(): void
    {
        $this->expectException(CompilationException::class);
        $this->expectExceptionMessage('PHT2001');
        (new Compiler())->compileFile(__DIR__ . '/../Fixtures/functions.php', 'First\wrong');
    }
}
