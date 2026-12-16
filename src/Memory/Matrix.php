<?php

declare(strict_types=1);

namespace Photon\Memory;

use Photon\Exception\BufferException;

/**
 * A dense row-major matrix: element (r, c) lives at r * columns + c of its
 * buffer. The matrix shares the buffer: releasing either releases both.
 */
final readonly class Matrix
{
    public function __construct(public Buffer $buffer, public int $rows, public int $columns)
    {
        if ($rows < 0 || $columns < 0) {
            throw new BufferException('Matrix dimensions must not be negative');
        }
        if ($columns !== 0 && intdiv($buffer->count(), $columns) !== $rows || $buffer->count() !== $rows * $columns) {
            throw new BufferException("Expected {$rows} x {$columns} elements, got {$buffer->count()}");
        }
    }

    public function type(): FloatType|IntegerType
    {
        return $this->buffer->type;
    }

    /** @return list<list<float|int>> One list per row. */
    public function toArray(): array
    {
        $values = $this->buffer->toArray();
        if ($this->columns < 1) {
            return array_fill(0, $this->rows, []);
        }
        return array_chunk($values, $this->columns);
    }

    public function release(): void
    {
        $this->buffer->release();
    }
}
