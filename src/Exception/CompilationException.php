<?php

declare(strict_types=1);

namespace Photon\Exception;

class CompilationException extends PhotonException
{
    public function __construct(
        public readonly string $id,
        public readonly string $sourceFile,
        public readonly int $sourceLine,
        string $reason,
    ) {
        parent::__construct("$id $sourceFile:$sourceLine $reason");
    }
}
