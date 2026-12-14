#!/usr/bin/env bash
# Exercise the distribution as a dependency, without a nested vendor tree.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
trap 'echo "Installation test failed at line $LINENO" >&2' ERR
# Mirror only the distribution files, independent of an existing development install.
mkdir "$work/source"
tar -C "$root" -cf - composer.json composer.lock bin src benchmarks examples native LICENSE | tar -C "$work/source" -xf -
root="$work/source"
cd "$work"
php -r '
    $lock = json_decode(file_get_contents($argv[1]."/composer.lock"), true, flags: JSON_THROW_ON_ERROR);
    $repositories = [["type"=>"path", "url"=>$argv[1], "options"=>[
        "symlink"=>false, "versions"=>["jav1dan/photon"=>"0.1.0"]
    ]]];
    foreach ($lock["packages"] as $package) {
        $repositories[] = ["type"=>"package", "package"=>$package];
    }
    $repositories[] = ["packagist.org"=>false];
    echo json_encode(["repositories"=>$repositories, "require"=>["jav1dan/photon"=>"0.1.0"]], JSON_THROW_ON_ERROR);
' "$root" > composer.json
composer install --no-dev --no-plugins --no-scripts --no-interaction --no-progress
package=vendor/jav1dan/photon
test ! -e "$package/vendor"
vendor/bin/photon inspect "$package/examples/norm.php" calculate --cuda | grep -q photon_map
php -n "$package/benchmarks/php.php" php norm 1000 3 > samples || { cat samples >&2; exit 1; }
test "$(wc -l < samples)" -eq 3
php -r '
require "vendor/autoload.php";
require "vendor/jav1dan/photon/benchmarks/kernels.php";
$runtime = new Photon\Runtime\Runtime(new Photon\Backend\Cpu\CpuBackend());
$out = $runtime->map("Photon\\Benchmarks\\norm", $runtime->upload([3.0]), $runtime->upload([4.0]));
exit($out->toArray() === [5.0] ? 0 : 1);
'
