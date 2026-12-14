<?php

declare(strict_types=1);

use Photon\CLI\Application;
use Photon\Exception\PhotonException;
use PHPUnit\Framework\TestCase;

final class ApplicationTest extends TestCase
{
    public function testInspectionDoesNotExecuteTopLevelThrow(): void
    {
        $app = new Application();
        self::assertStringContainsString('doctor', $app->run([]));
        foreach (['--ast' => 'Stmt_Function', '--ir' => 'Float64', '--cuda' => 'photon_map'] as $flag => $needle) {
            $output = $app->run(['inspect', __DIR__ . '/../Fixtures/control.php', 'Analysis\series', $flag]);
            self::assertStringContainsString($needle, $output);
        }
    }

    public function testRejectsUnexpectedArguments(): void
    {
        foreach ([['cache:clear', 'x'], ['inspect', 'x', 'y'], ['compile', 'x', 'y', '--arch=bad']] as $args) {
            try {
                (new Application())->run($args);
                self::fail('Expected usage error');
            } catch (PhotonException $error) {
                self::assertStringContainsString('photon compile', $error->getMessage());
            }
        }
    }
}
