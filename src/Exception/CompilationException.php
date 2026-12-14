<?php

declare(strict_types=1);

namespace Photon\Exception;

final class CompilationException extends PhotonException
{
    public function __construct(string $id, string $file, int $line, string $reason)
    {
        parent::__construct("$id $file:$line $reason");
    }
}
