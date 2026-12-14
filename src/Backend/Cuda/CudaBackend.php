<?php

declare(strict_types=1);

namespace Photon\Backend\Cuda;

use FFI;
use FFI\CData;
use Photon\Backend\Contracts\Backend;
use Photon\Codegen\Cuda\Generator;
use Photon\Compiler\IR\KernelFunction;
use Photon\Exception\BackendUnavailableException;
use Photon\Exception\PhotonException;
use Photon\Memory\Buffer;
use Photon\Memory\Float64;

final class CudaBackend implements Backend
{
    /** @var \WeakMap<Buffer, int> */
    private readonly \WeakMap $handles;
    private bool $closed = false;
    private readonly CData $context;
    /** @var NativeApi */
    private readonly object $api;

    public function __construct(private readonly Generator $generator = new Generator())
    {
        if (!extension_loaded('ffi')) {
            throw new BackendUnavailableException('Enable PHP FFI for CUDA');
        }
        $root = dirname(__DIR__, 3);
        $header = file_get_contents("$root/native/include/photon.h");
        if ($header === false) {
            throw new BackendUnavailableException('Missing native header');
        }
        try {
            /** @var NativeApi $api */
            $api = FFI::cdef($header, "$root/build/libphoton.so"); // @phpstan-ignore varTag.nativeType (FFI binds header methods dynamically)
        } catch (FFI\Exception $error) {
            throw new BackendUnavailableException($error->getMessage(), 0, $error);
        }
        if ($api->photon_abi_version() !== 2) {
            throw new BackendUnavailableException('Incompatible PHoton ABI, rebuild libphoton.so');
        }
        $this->api = $api;
        $this->handles = new \WeakMap();
        $this->context = $api->new('photon_context *');
        if ($api->photon_context_create(FFI::addr($this->context)) !== 0) {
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
            $this->api->photon_context_destroy($this->context);
        }
    }

    private function context(): CData
    {
        if ($this->closed) {
            throw new PhotonException('CUDA context already destroyed');
        }
        return $this->context;
    }

    /** @param array<array-key, mixed> $values */
    public function upload(array $values): Buffer
    {
        $bytes = Float64::encode($values);
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_upload($this->context(), $bytes, count($values), $out));
        return $this->buffer($out, count($values));
    }

    public function execute(KernelFunction $kernel, Buffer ...$inputs): Buffer
    {
        $inputs = array_values($inputs);
        $arity = count($inputs);
        if ($arity === 0 || $arity !== count($kernel->parameters)) {
            throw new PhotonException('Invalid CUDA input count');
        }
        $source = $this->generator->generate($kernel);
        $length = $inputs[0]->count();
        $handles = [];
        foreach ($inputs as $input) {
            if ($input->count() !== $length || !isset($this->handles[$input])) {
                throw new PhotonException('Incompatible input buffers');
            }
            $handles[] = $this->handles[$input];
        }
        $ids = $this->api->new("photon_id[$arity]");
        FFI::memcpy($ids, pack('Q*', ...$handles), FFI::sizeof($ids));
        $out = $this->api->new('photon_id[1]');
        $this->check($this->api->photon_map($this->context(), $source, $ids, $arity, $out));
        return $this->buffer($out, $length);
    }

    private function buffer(CData $out, int $length): Buffer
    {
        /** @var int $id */
        $id = $out[0];
        $buffer = new Buffer(
            $length,
            fn () => $this->download($id, $length),
            function () use ($id): void {
                if (!$this->closed) {
                    $this->check($this->api->photon_release($this->context(), $id));
                }
            },
        );
        $this->handles[$buffer] = $id;
        return $buffer;
    }

    /** @return list<float> */
    private function download(int $id, int $length): array
    {
        if ($length <= 0) {
            return [];
        }
        $size = Float64::bytes($length);
        $bytes = $this->api->new("char[$size]");
        $this->check($this->api->photon_download($this->context(), $id, $bytes, $length));
        return Float64::decode(FFI::string($bytes, $size));
    }

    private function check(int $status): void
    {
        if ($status !== 0) {
            throw new PhotonException($this->api->photon_last_error());
        }
    }
}
