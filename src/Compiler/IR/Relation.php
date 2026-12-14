<?php

declare(strict_types=1);

namespace Photon\Compiler\IR;

enum Relation: string
{
    case Equal = '==';
    case NotEqual = '!=';
    case Identical = '===';
    case NotIdentical = '!==';
    case Less = '<';
    case Greater = '>';
    case LessOrEqual = '<=';
    case GreaterOrEqual = '>=';
}
