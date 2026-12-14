<?php

declare(strict_types=1);

use Photon\Codegen\Cuda\ConstantTimePtx;
use PHPUnit\Framework\TestCase;

final class ConstantTimePtxTest extends TestCase
{
    private const PROLOGUE = <<<'PTX'
    .visible .entry photon_map(
        .param .u64 photon_map_param_0,
        .param .u64 photon_map_param_1,
        .param .u64 photon_map_param_2,
        .param .u64 photon_map_param_3,
        .param .u64 photon_map_param_4
    )
    {
        .reg .pred %p<4>;
        ld.param.u64 %rd1, [photon_map_param_0];
        ld.param.u64 %rd2, [photon_map_param_1];
        ld.param.u64 %rd3, [photon_map_param_2];
        mov.u32 %r1, %tid.x;
        mul.wide.u32 %rd4, %r1, 8;
        setp.ge.u64 %p1, %rd4, 1024; // bounds check on the index
        @%p1 bra $L__BB0_9;
        cvta.to.global.u64 %rd5, %rd1;
        add.s64 %rd6, %rd5, %rd4;
        ld.global.u64 %rd7, [%rd6];
        cvta.to.global.u64 %rd8, %rd2;
        add.s64 %rd9, %rd8, %rd4;
        ld.global.u64 %rd10, [%rd9];
        cvta.to.global.u64 %rd11, %rd3;
        add.s64 %rd12, %rd11, %rd4;

    PTX;

    /**
     * @param list<bool> $secret
     * @return list<string>
     */
    private static function check(string $body, array $secret = [true, false], string $layout = ''): array
    {
        return ConstantTimePtx::violations(self::PROLOGUE . $body . "\n\$L__BB0_9:\n    ret;\n}\n", $secret, $layout);
    }

    /**
     * @param list<string> $violations
     * @return list<string>
     */
    private static function branches(array $violations): array
    {
        return array_values(array_filter($violations, static fn (string $v): bool => str_contains($v, 'branch')));
    }

    public function testStraightLineCodeOnSecretsPasses(): void
    {
        self::assertSame([], self::check(<<<'PTX'
            xor.b64 %rd13, %rd7, %rd10;
            setp.eq.s64 %p2, %rd13, 0;
            selp.b64 %rd14, %rd7, %rd10, %p2;
            @%p2 mov.u64 %rd14, 0;
            st.global.u64 [%rd12], %rd14;
        PTX));
    }

    public function testPublicBranchesPass(): void
    {
        self::assertSame([], self::check(<<<'PTX'
            setp.eq.s64 %p2, %rd10, 0;
            @%p2 bra $L__BB0_9;
            st.global.u64 [%rd12], %rd7;
        PTX));
    }

    public function testSecretBranchIsReported(): void
    {
        $violations = self::check(<<<'PTX'
            and.b64 %rd13, %rd7, 1;
            mov.u64 %rd15, %rd13;
            setp.eq.s64 %p2, %rd15, 0;
            @!%p2 bra $L__BB0_9;
            st.global.u64 [%rd12], %rd7;
        PTX);
        self::assertCount(1, $violations);
        self::assertMatchesRegularExpression('/^line 28: branch on a secret predicate: bra/', $violations[0]);
    }

    public function testTaintFlowsBackwardThroughLoops(): void
    {
        // %rd20 becomes secret only in a later instruction of the loop body.
        $violations = self::check(<<<'PTX'
            mov.u64 %rd20, 0;
        $L__BB0_3:
            setp.eq.s64 %p3, %rd20, 5;
            @%p3 bra $L__BB0_9;
            add.s64 %rd20, %rd20, %rd7;
            bra.uni $L__BB0_3;
        PTX);
        self::assertCount(1, $violations);
        self::assertStringContainsString('branch on a secret predicate', $violations[0]);
    }

    public function testSecretAddressesAndDivisionAreReported(): void
    {
        $violations = self::check(<<<'PTX'
            and.b64 %rd13, %rd7, 7;
            add.s64 %rd14, %rd8, %rd13;
            ld.global.u64 %rd15, [%rd14];
            st.global.u64 [%rd14], %rd10;
            rem.s64 %rd16, %rd10, %rd7;
            div.u64 %rd17, %rd10, 3;
            setp.eq.s64 %p2, %rd7, 0;
            @%p2 st.global.u64 [%rd12], %rd10;
        PTX);
        self::assertSame(
            ['memory access at a secret address', 'memory access at a secret address',
                'division of secret operands', 'memory access under a secret predicate'],
            array_map(static fn (string $v): string => explode(': ', $v)[1], $violations),
        );
    }

    public function testBroadcastScalarsCarryTheirOwnSecrecy(): void
    {
        $body = <<<'PTX'
            setp.eq.s64 %p2, %rd2, 0;
            @%p2 bra $L__BB0_9;
        PTX;
        // Input 1 is a broadcast scalar: its parameter holds the value itself.
        self::assertSame([], self::branches(self::check($body, [false, false], 'bs')));
        self::assertCount(1, self::branches(self::check($body, [false, true], 'bs')));
        // As a buffer, input 1's parameter holds a public address.
        self::assertSame([], self::check($body, [false, true]));
    }
}
