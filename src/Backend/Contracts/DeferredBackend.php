<?php

declare(strict_types=1);

namespace Photon\Backend\Contracts;

/**
 * A backend that can queue work without waiting for each operation, as
 * Runtime::batch() asks. Operations keep their order. Kernel failures
 * surface at the next download, synchronize() or defer(false).
 */
interface DeferredBackend
{
    /**
     * Start or end deferred mode and return whether it was on. Ending it
     * waits for the queue and reports a failure.
     */
    public function defer(bool $enabled): bool;
}
