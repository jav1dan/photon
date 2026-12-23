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
    public function photon_context_create_typed(int $ordinal, int $width, CData $out): int;
    public function photon_context_create_on(int $ordinal, CData $out): int;
    public function photon_context_destroy(CData $context): int;
    public function photon_free_memory(CData $context, CData $bytes): int;
    public function photon_trim(CData $context): int;
    public function photon_synchronize(CData $context): int;
    public function photon_defer(CData $context, int $enabled): int;
    public function photon_matmul(CData $context, int $module, int $a, int $b, int $m, int $n, int $k, CData $out): int;
    public function photon_transpose(CData $context, int $module, int $input, int $rows, int $columns, CData $out): int;
    public function photon_device_count(CData $out): int;
    public function photon_nvrtc_version(CData $major, CData $minor): int;
    public function photon_compile_target(string $source, int $major, int $minor): ?string;
    public function photon_reduction_load(CData $ctx, string $ptx, CData $out): int;
    public function photon_reduce(CData $ctx, int $module, int $input, CData $out): int;

    public function photon_scan(CData $ctx, int $module, int $input, CData $out): int;

    public function photon_histogram(CData $ctx, int $module, int $input, int $bins, CData $out): int;

    public function photon_sort(CData $ctx, int $module, int $input, CData $out): int;
    public function photon_argsort(CData $ctx, int $module, int $input, CData $out): int;
    public function photon_compaction_load(CData $ctx, string $ptx, CData $out): int;
    public function photon_compact(CData $ctx, int $module, int $values, int $mask, CData $out, CData $count): int;
    public function photon_filter_load(CData $ctx, string $ptx, string $layout, CData $out): int;
    public function photon_filter(CData $ctx, int $module, CData $inputs, int $arity, CData $out, CData $count): int;
    public function photon_map_reduce_load(CData $ctx, string $ptx, string $layout, CData $module): int;
    public function photon_map_reduce(CData $ctx, int $module, CData $inputs, int $arity, CData $out): int;
    public function photon_module_load_layout(CData $ctx, string $ptx, string $layout, CData $out): int;
    public function photon_module_load_ptx(CData $context, string $ptx, CData $out): int;
    public function photon_upload_typed(CData $context, string $bytes, int $length, int $width, CData $out): int;
    public function photon_buffer_zeros_typed(CData $context, int $length, int $width, CData $out): int;
    public function photon_module_load_entry(CData $ctx, string $ptx, string $entry, string $layout, int $kind, int $width, CData $out): int;
    public function photon_map_load(CData $ctx, string $ptx, string $layout, int $width, CData $out): int;
    public function photon_buffer_download(CData $context, int $id, CData|string $out, int $length): int;
    public function photon_buffer_free(CData $context, int $id): int;
    public function photon_kernel_profile(CData $context, int $module, CData $inputs, int $arity, CData $out, CData $milliseconds): int;
    public function photon_kernel_launch(CData $context, int $module, CData $inputs, int $arity, CData $out): int;
}
