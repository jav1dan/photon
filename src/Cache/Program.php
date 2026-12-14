<?php

declare(strict_types=1);

namespace Photon\Cache;

final readonly class Program
{
    public function __construct(
        public KernelKey $key,
        public string $cuda,
        public string $ptx,
    ) {
    }

    public function encode(): string
    {
        return json_encode([
            'metadata' => $this->key->metadata,
            'cuda' => $this->cuda,
            'ptx' => $this->ptx,
            'checksum' => $this->checksum(),
        ], JSON_THROW_ON_ERROR);
    }

    public static function decode(KernelKey $key, string $bytes): ?self
    {
        $data = json_decode($bytes, true);
        if (!is_array($data) || ($data['metadata'] ?? null) !== $key->metadata
            || !is_string($data['cuda'] ?? null) || !is_string($data['ptx'] ?? null)
            || !is_string($data['checksum'] ?? null)) {
            return null;
        }
        $program = new self($key, $data['cuda'], $data['ptx']);
        return hash_equals($program->checksum(), $data['checksum']) ? $program : null;
    }

    private function checksum(): string
    {
        return hash('sha256', $this->key->hash . "\0" . $this->cuda . "\0" . $this->ptx);
    }
}
