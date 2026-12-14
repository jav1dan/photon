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
        if (count($inputs) !== 2) {
            throw new PhotonException('Expected two input buffers');
        }
        [$a, $b] = array_values($inputs);
        if ($a->count() !== $b->count()) {
            throw new PhotonException('Input lengths differ');
        }
        return $this->backend->execute($this->compiler->compile($function), $a, $b);
    }
}
