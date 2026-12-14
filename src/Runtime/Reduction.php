<?php

declare(strict_types=1);

namespace Photon\Runtime;

enum Reduction
{
    case Sum;
    case Min;
    case Max;
}
