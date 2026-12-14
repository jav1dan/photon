<?php

declare(strict_types=1);

use Photon\CLI\Application;
use PHPUnit\Framework\TestCase;

final class CompileTest extends TestCase
{
    public function testOfflineNvrtcAndPersistentCache(): void
    {
        $old = getenv('PHOTON_CACHE_DIR');
        $dir = sys_get_temp_dir() . '/photon-' . bin2hex(random_bytes(10));
        putenv("PHOTON_CACHE_DIR=$dir");
        $app = new Application();
        try {
            $file = __DIR__ . '/../Fixtures/control.php';
            $target = '--arch=compute_86';
            $summary = $app->run(['compile', $file, 'Analysis\series', $target]);
            self::assertStringContainsString('compute_86', $summary);
            $files = glob("$dir/*.json");
            self::assertIsArray($files);
            self::assertCount(1, $files);
            $inode = fileinode($files[0]);
            $ptx = $app->run(['inspect', $file, 'Analysis\series', '--ptx', $target]);
            self::assertStringContainsString('.target sm_86', $ptx);
            self::assertStringContainsString('.entry photon_map(', $ptx);
            clearstatcache();
            self::assertSame($inode, fileinode($files[0]));
            self::assertSame('Removed 1 cached programs', $app->run(['cache:clear']));
        } finally {
            putenv($old === false ? 'PHOTON_CACHE_DIR' : "PHOTON_CACHE_DIR=$old");
            if (is_dir($dir)) {
                foreach (new DirectoryIterator($dir) as $entry) {
                    if (!$entry->isDot()) {
                        unlink($entry->getPathname());
                    }
                }
                rmdir($dir);
            }
        }
    }
}
