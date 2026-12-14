<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use FFI\CData;

/** @internal Static signatures of the dynamic FFI binding in native/include/photon.h. */
interface NativeApi
{
    public function new(string $type): CData;
    public function photon_abi_version(): int;
    public function photon_last_error(): string;
    public function photon_context_create(CData $out): int;
    public function photon_context_destroy(CData $context): int;
    public function photon_upload(CData $context, string $bytes, int $length, CData $out): int;
    public function photon_download(CData $context, int $id, CData $out, int $length): int;
    public function photon_release(CData $context, int $id): int;
    public function photon_map(CData $context, string $source, CData $inputs, int $arity, CData $out): int;
}
