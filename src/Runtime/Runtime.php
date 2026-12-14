<?php

declare(strict_types=1);

namespace Photon\Runtime;

use Photon\Backend\Contracts\Backend;
use Photon\Compiler\Lowering\Compiler;
use Photon\Exception\PhotonException;
use Photon\Memory\Buffer;

final readonly class Runtime
{
    public function __construct(private Backend $backend, private Compiler $compiler = new Compiler())
    {
    }

    /** @param list<float> $values */
    public function upload(array $values): Buffer
    {
        return $this->backend->upload($values);
    }

    public function map(string $function, Buffer ...$inputs): Buffer
    {
        $kernel = $this->compiler->compile($function);
        $arity = count($kernel->parameters);
        if (count($inputs) !== $arity) {
            throw new PhotonException("Expected $arity input buffers");
        }
        $inputs = array_values($inputs);
        foreach ($inputs as $input) {
            if ($input->count() !== $inputs[0]->count()) {
                throw new PhotonException('Input lengths differ');
            }
        }
        return $this->backend->execute($kernel, ...$inputs);
    }
}
