<?php

declare(strict_types=1);

namespace Photon\Cache;

use Photon\Exception\CacheException;

final class KernelCache
{
    /** @var array<string, Program> */
    private array $memory = [];

    public function __construct(private readonly ?string $directory = null)
    {
    }

    /** @param \Closure(): Program $compile */
    public function remember(KernelKey $key, \Closure $compile): Program
    {
        if (isset($this->memory[$key->hash])) {
            return $this->memory[$key->hash];
        }
        $dir = $this->trustedDirectory();
        $base = "$dir/photon-$key->hash";
        $guard = $this->lock("$dir/.photon.lock", LOCK_SH);
        try {
            $lock = $this->lock("$base.lock", LOCK_EX);
            try {
                $file = "$base.json";
                $program = $this->read($key, $file);
                if ($program === null) {
                    $program = $compile();
                    if ($program->key->hash !== $key->hash) {
                        throw new CacheException('Mismatched compilation key');
                    }
                    $this->publish($file, $program->encode());
                }
                return $this->memory[$key->hash] = $program;
            } finally {
                fclose($lock);
            }
        } finally {
            fclose($guard);
        }
    }

    public function clear(): int
    {
        $dir = $this->trustedDirectory();
        $guard = $this->lock("$dir/.photon.lock", LOCK_EX);
        try {
            $this->memory = [];
            $removed = 0;
            foreach (new \DirectoryIterator($dir) as $entry) {
                if (!preg_match('/^photon-[0-9a-f]{64}\.(json|lock)$/D', $entry->getFilename(), $match)
                    || $entry->isLink() || !$entry->isFile()) {
                    continue;
                }
                if (!@unlink($entry->getPathname())) {
                    throw new CacheException('Cannot remove cache file');
                }
                $removed += (int) ($match[1] === 'json');
            }
            return $removed;
        } finally {
            fclose($guard);
        }
    }

    private function trustedDirectory(): string
    {
        $path = $this->directory ?? (getenv('PHOTON_CACHE_DIR') ?: null);
        if ($path === null) {
            $home = getenv('HOME');
            if (!$home) {
                throw new CacheException('Set PHOTON_CACHE_DIR to a private directory');
            }
            $path = "$home/.cache/photon";
        }
        $path = rtrim($path, '/');
        if (!str_starts_with($path, '/') || !function_exists('posix_geteuid')) {
            throw new CacheException('A private absolute cache path and ext-posix are required');
        }
        clearstatcache(true);
        $current = '';
        foreach (explode('/', substr($path, 1)) as $part) {
            if ($part === '' || $part === '.' || $part === '..') {
                throw new CacheException("Noncanonical cache path $path");
            }
            $current .= '/' . $part;
            if (!is_dir($current) && !@mkdir($current, 0700) && !is_dir($current)) {
                throw new CacheException("Cannot create $current, check PHOTON_CACHE_DIR");
            }
            $stat = @lstat($current);
            if (!$stat || is_link($current)) {
                throw new CacheException("Untrusted cache path $current");
            }
            if ($current === $path) {
                if (!$this->trusted($current)) {
                    throw new CacheException("Untrusted cache directory $path");
                }
                continue;
            }
            // A sticky system temp directory protects user-owned children.
            if ($current === '/tmp' && ($stat['mode'] & 01000)) {
                continue;
            }
            if (!in_array($stat['uid'], [0, posix_geteuid()], true) || ($stat['mode'] & 0022)) {
                throw new CacheException("Untrusted cache ancestor $current");
            }
        }
        return $path;
    }

    private function trusted(string $path): bool
    {
        $stat = @lstat($path);
        return $stat !== false && $stat['uid'] === posix_geteuid() && ($stat['mode'] & 0022) === 0
            && !is_link($path);
    }

    /**
     * @param LOCK_SH|LOCK_EX $mode
     * @return resource
     */
    private function lock(string $path, int $mode)
    {
        if (is_link($path) || (file_exists($path) && (!is_file($path) || !$this->trusted($path)))) {
            throw new CacheException('Untrusted cache lock');
        }
        $mask = umask(0077);
        try {
            $lock = @fopen($path, 'c');
        } finally {
            umask($mask);
        }
        if ($lock === false || !flock($lock, $mode)) {
            throw new CacheException("Cannot lock $path");
        }
        return $lock;
    }

    private function read(KernelKey $key, string $file): ?Program
    {
        clearstatcache(true, $file);
        if (is_link($file) || (file_exists($file) && (!is_file($file) || !$this->trusted($file)))) {
            throw new CacheException('Untrusted cache entry');
        }
        if (!is_file($file)) {
            return null;
        }
        $bytes = @file_get_contents($file);
        if ($bytes === false) {
            throw new CacheException("Cannot read $file");
        }
        return Program::decode($key, $bytes);
    }

    private function publish(string $file, string $data): void
    {
        $temp = $file . '.' . bin2hex(random_bytes(12)) . '.tmp';
        try {
            if (@file_put_contents($temp, $data) !== strlen($data)
                || !@chmod($temp, 0600) || !@rename($temp, $file)) {
                throw new CacheException("Cannot publish $file");
            }
        } finally {
            if (is_file($temp)) {
                @unlink($temp);
            }
        }
    }
}
