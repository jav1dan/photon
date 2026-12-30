<?php

declare(strict_types=1);

namespace Photon\CLI;

use Photon\Backend\Cuda\NativeBridge;
use Photon\Exception\PhotonException;

/** Builds libphoton.so from the package sources with CMake. */
final class Builder
{
    /**
     * CMake writes its progress to the standard streams. A directory that
     * already holds a build keeps its other settings.
     *
     * @param list<string> $args
     */
    public function build(array $args): string
    {
        $options = [];
        foreach ($args as $argument) {
            if (!preg_match('/^--(cuda|directory)=(.+)$/Ds', $argument, $match) || isset($options[$match[1]])) {
                throw new PhotonException(Application::USAGE);
            }
            $options[$match[1]] = $match[2];
        }
        $root = dirname(__DIR__, 2);
        $directory = self::absolute($options['directory'] ?? "$root/build");
        $configure = ['cmake', '-S', "$root/native", '-B', $directory, '-DCMAKE_BUILD_TYPE=Release', '-DPHP_EXECUTABLE=' . PHP_BINARY];
        if (isset($options['cuda'])) {
            $configure[] = '-DCUDAToolkit_ROOT=' . self::absolute($options['cuda']);
        }
        // Reject an invalid PHOTON_LIBRARY before the build.
        $loaded = NativeBridge::library();
        self::execute($configure);
        self::execute(['cmake', '--build', $directory, '--target', 'photon', '--parallel', '4']);

        $library = "$directory/libphoton.so";
        if (!is_file($library)) {
            throw new PhotonException("The build did not create $library");
        }
        $report = "Built $library";
        // The bridge would load another file than the one just built.
        return realpath($library) === realpath($loaded)
            ? $report
            : "$report\nSet PHOTON_LIBRARY=$library to use it";
    }

    private static function absolute(string $path): string
    {
        return str_starts_with($path, '/') ? $path : getcwd() . "/$path";
    }

    /** @param non-empty-list<string> $command */
    private static function execute(array $command): void
    {
        // A list runs without a shell, and the process inherits the streams.
        $process = @proc_open($command, [], $pipes);
        // Depending on how PHP starts processes, a missing command fails here
        // or exits with 127, as in a shell.
        $status = $process === false ? 127 : proc_close($process);
        if ($status === 127) {
            throw new PhotonException('Cannot run cmake: install CMake 3.19 or later');
        }
        if ($status !== 0) {
            throw new PhotonException("cmake failed with exit code $status");
        }
    }
}
