<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use FFI;
use FFI\CData;
use Photon\Codegen\Cuda\Generator;
use Photon\Exception\BackendUnavailableException;
use Photon\Exception\BufferException;
use Photon\Exception\CompilationException;
use Photon\Exception\DeviceException;
use Photon\Exception\KernelExecutionException;
use Photon\Exception\MemoryException;
use Photon\Exception\PhotonException;
use Photon\Memory\Float64;
use Photon\Runtime\DeviceInfo;
use Photon\Runtime\KernelDefinition;

/** @internal One CUDA context. All native pointers stay inside this binding. */
final class NativeBridge
{
    /** @var NativeApi */
    private readonly object $api;
    private readonly CData $context;
    private bool $closed = false;

    public function __construct(private readonly int $device, private readonly Generator $generator)
    {
        if ($device < 0 || $device > 2147483647) {
            throw new BackendUnavailableException('Invalid CUDA device ordinal');
        }
        if (!extension_loaded('ffi')) {
            throw new BackendUnavailableException('Enable PHP FFI for CUDA');
        }
        $root = dirname(__DIR__, 3);
        $header = @file_get_contents("$root/native/include/photon.h");
        if ($header === false) {
            throw new BackendUnavailableException('Missing native header');
        }
        try {
            /** @var NativeApi $api */
            $api = FFI::cdef($header, "$root/build/libphoton.so"); // @phpstan-ignore varTag.nativeType (dynamic FFI declarations)
        } catch (FFI\Exception $error) {
            throw new BackendUnavailableException('Cannot load libphoton.so: ' . $error->getMessage(), 0, $error);
        }
        if ($api->photon_abi_version() !== 2) {
            throw new BackendUnavailableException('Incompatible PHoton ABI, rebuild libphoton.so');
        }
        $this->api = $api;
        $this->context = $api->new('photon_context *');
        if ($api->photon_context_create_on($device, FFI::addr($this->context)) !== 0) {
            throw new BackendUnavailableException($api->photon_last_error());
        }
    }

    private function __clone()
    {
    }

    public function __destruct()
    {
        if (!$this->closed) {
            $this->closed = true;
            if ($this->api->photon_context_destroy($this->context) !== 0) {
                error_log($this->api->photon_last_error());
            }
        }
    }

    public function info(): DeviceInfo
    {
        $info = $this->api->new('photon_device');
        $this->check($this->api->photon_device_info($this->device, FFI::addr($info)));
        /** @var object{name: CData, memory_bytes: int, major: int, minor: int, driver_version: int} $fields */
        $fields = $info;
        return new DeviceInfo(
            'cuda',
            FFI::string($fields->name),
            $this->device,
            $fields->memory_bytes,
            "$fields->major.$fields->minor",
            $fields->driver_version,
        );
    }

    public function load(KernelDefinition $kernel): int
    {
        $source = $this->generator->generate($kernel->ir);
        $code = $this->api->new('photon_id[1]');
        $module = $this->api->new('photon_id[1]');
        $status = $this->api->photon_compile($this->context, $source, $code);
        if ($status === $this->api->PHOTON_COMPILATION_ERROR) {
            $at = $kernel->ir->position;
            throw new CompilationException('PHT4003', $at->file, $at->line, $this->api->photon_last_error());
        }
        $this->check($status);
        $id = $this->id($code);
        try {
            $this->check($this->api->photon_module_load($this->context, $id, $module));
        } finally {
            $this->check($this->api->photon_compiled_code_free($this->context, $id));
        }
        return $this->id($module);
    }

    public function unload(int $module): void
    {
        if (!$this->closed) {
            $this->check($this->api->photon_module_unload($this->context, $module));
        }
    }

    /** @param list<int> $handles */
    public function launch(int $module, array $handles): int
    {
        $arity = count($handles);
        $ids = $this->api->new("photon_id[$arity]");
        FFI::memcpy($ids, pack('Q*', ...$handles), FFI::sizeof($ids));
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_kernel_launch($this->context, $module, $ids, $arity, $out));
        return $this->id($out);
    }

    public function allocate(int $length): int
    {
        Float64::bytes($length);
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_buffer_zeros($this->context, $length, $out));
        return $this->id($out);
    }

    public function upload(string $bytes): int
    {
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_upload($this->context, $bytes, Float64::length($bytes), $out));
        return $this->id($out);
    }

    public function download(int $id, int $length): string
    {
        if ($length === 0) {
            return '';
        }
        $size = Float64::bytes($length);
        $bytes = $this->api->new("char[$size]");
        $this->check($this->api->photon_buffer_download($this->context, $id, $bytes, $length));
        return FFI::string($bytes, $size);
    }

    public function free(int $id): void
    {
        if (!$this->closed) {
            $this->check($this->api->photon_buffer_free($this->context, $id));
        }
    }

    public function synchronize(): void
    {
        $this->check($this->api->photon_synchronize($this->context));
    }

    private function id(CData $out): int
    {
        /** @var int $id */
        $id = $out[0];
        return $id;
    }

    private function check(int $status): void
    {
        if ($status === 0) {
            return;
        }
        $message = $this->api->photon_last_error();
        throw match ($status) {
            $this->api->PHOTON_INVALID_ARGUMENT, $this->api->PHOTON_INVALID_HANDLE => new BufferException($message),
            $this->api->PHOTON_OUT_OF_MEMORY => new MemoryException($message),
            $this->api->PHOTON_EXECUTION_ERROR => new KernelExecutionException($message),
            $this->api->PHOTON_DRIVER_ERROR => new DeviceException($message),
            $this->api->PHOTON_DRIVER_UNAVAILABLE => new BackendUnavailableException($message),
            default => new PhotonException($message, $status),
        };
    }
}
