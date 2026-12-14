<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use FFI\CData;

/**
 * @internal Static signatures of the FFI binding in native/include/photon.h.
 */
interface NativeApi
{
    public int $PHOTON_INVALID_ARGUMENT { get; }
    public int $PHOTON_INVALID_HANDLE { get; }
    public int $PHOTON_DRIVER_ERROR { get; }
    public int $PHOTON_DRIVER_UNAVAILABLE { get; }
    public int $PHOTON_COMPILATION_ERROR { get; }
    public int $PHOTON_OUT_OF_MEMORY { get; }
    public int $PHOTON_EXECUTION_ERROR { get; }

    public function new(string $type): CData;
    public function photon_abi_version(): int;
    public function photon_last_error(): string;
    public function photon_device_info(int $ordinal, CData $out): int;
    public function photon_context_create_on(int $ordinal, CData $out): int;
    public function photon_context_destroy(CData $context): int;
    public function photon_synchronize(CData $context): int;
    public function photon_compile(CData $context, string $source, CData $out): int;
    public function photon_compiled_code_free(CData $context, int $code): int;
    public function photon_module_load(CData $context, int $code, CData $out): int;
    public function photon_module_unload(CData $context, int $module): int;
    public function photon_upload(CData $context, string $bytes, int $length, CData $out): int;
    public function photon_buffer_zeros(CData $context, int $length, CData $out): int;
    public function photon_buffer_download(CData $context, int $id, CData $out, int $length): int;
    public function photon_buffer_free(CData $context, int $id): int;
    public function photon_kernel_launch(CData $context, int $module, CData $inputs, int $arity, CData $out): int;
}
