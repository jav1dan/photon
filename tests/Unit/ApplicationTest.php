<?php

declare(strict_types=1);

use Photon\Backend\Cuda\NativeBridge;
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
        foreach ([['cache:clear', 'x'], ['inspect', 'x', 'y'], ['compile', 'x', 'y', '--arch=bad'], ['build', 'x'], ['build', '--cuda='], ['build', '--cuda=a', '--cuda=b']] as $args) {
            try {
                (new Application())->run($args);
                self::fail('Expected usage error');
            } catch (PhotonException $error) {
                self::assertStringContainsString('photon compile', $error->getMessage());
            }
        }
    }

    public function testBuildRunsCmake(): void
    {
        $dir = sys_get_temp_dir() . '/photon ' . bin2hex(random_bytes(10));
        mkdir($dir);
        $path = getenv('PATH');
        $library = getenv('PHOTON_LIBRARY');
        // Logs its arguments and creates the library in the build step.
        file_put_contents("$dir/cmake", <<<'SH'
            #!/bin/sh
            here=${0%/*}
            for argument; do echo "$argument" >> "$here/log"; done
            [ ! -e "$here/fail" ] || exit "$(cat "$here/fail")"
            [ "$1" != --build ] || : > "$2/libphoton.so"
            SH);
        chmod("$dir/cmake", 0700);
        try {
            putenv("PATH=$dir:$path");
            putenv('PHOTON_LIBRARY');
            $arguments = ['build', "--directory=$dir", '--cuda=/opt/some cuda'];
            self::assertSame(
                "Built $dir/libphoton.so\nSet PHOTON_LIBRARY=$dir/libphoton.so to use it",
                (new Application())->run($arguments),
            );
            $log = file("$dir/log", FILE_IGNORE_NEW_LINES);
            self::assertIsArray($log);
            self::assertSame(['-S', dirname(__DIR__, 2) . '/native', '-B', $dir], array_slice($log, 0, 4));
            self::assertContains('-DCUDAToolkit_ROOT=/opt/some cuda', $log);
            self::assertSame(['--build', $dir, '--target', 'photon', '--parallel', '4'], array_slice($log, -6));

            putenv("PHOTON_LIBRARY=$dir/libphoton.so");
            self::assertSame("Built $dir/libphoton.so", (new Application())->run($arguments));

            file_put_contents("$dir/fail", '3');
            self::assertBuildFails('cmake failed with exit code 3', $arguments);
            // Some PHP builds report a missing command as exit code 127.
            file_put_contents("$dir/fail", '127');
            self::assertBuildFails('install CMake', $arguments);
            putenv("PATH=$dir/missing");
            self::assertBuildFails('install CMake', $arguments);
            putenv('PHOTON_LIBRARY=libphoton.so');
            self::assertBuildFails('PHOTON_LIBRARY must be an absolute path', $arguments);
        } finally {
            putenv("PATH=$path");
            putenv($library === false ? 'PHOTON_LIBRARY' : "PHOTON_LIBRARY=$library");
            foreach (['cmake', 'log', 'fail', 'libphoton.so'] as $file) {
                if (is_file("$dir/$file")) {
                    unlink("$dir/$file");
                }
            }
            rmdir($dir);
        }
    }

    public function testLibraryPath(): void
    {
        $old = getenv('PHOTON_LIBRARY');
        try {
            putenv('PHOTON_LIBRARY');
            self::assertSame(dirname(__DIR__, 2) . '/build/libphoton.so', NativeBridge::library());
            putenv('PHOTON_LIBRARY=/opt/photon/libphoton.so');
            self::assertSame('/opt/photon/libphoton.so', NativeBridge::library());
        } finally {
            putenv($old === false ? 'PHOTON_LIBRARY' : "PHOTON_LIBRARY=$old");
        }
    }

    /** @param list<string> $arguments */
    private static function assertBuildFails(string $message, array $arguments): void
    {
        try {
            (new Application())->run($arguments);
        } catch (PhotonException $error) {
            self::assertStringContainsString($message, $error->getMessage());
            return;
        }
        self::fail("Expected: $message");
    }
}
