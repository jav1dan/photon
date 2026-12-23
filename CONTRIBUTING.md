# Contributing to PHoton

Start with the [architecture](docs/architecture.md) and [local setup](docs/installation.md).
Use strict types, PSR-12 and small commits. Include a regression test for a bug
and an architecture decision record under docs for changes to public contracts.

```sh
composer validate --strict
composer test
composer analyse -- --memory-limit=512M
composer style
tests/install.sh
```

The installation test creates a temporary Composer consumer, mirrors this
checkout and uses the locked production dependencies. Run it from a trusted
checkout. The copy must work without its own vendor directory.

For compiler changes add positive and negative frontend tests, inspect the
typed IR and update generated fixtures only after reviewing the CUDA diff.
For runtime changes run the [native and GPU checks](docs/native-runtime.md).
Report the PHP and CUDA versions, device, command and any skipped suites.
Keep untrusted pull requests off the self-hosted GPU runner.

For release candidates, repeat installation from an empty checkout on Linux
and run `tests/release.sh` on the candidate commit. It rebuilds the native
library and runs the CPU, native, GPU and sanitizer checks, with and without
Xdebug, and a short benchmark. CI covers only the checks without a GPU.
Confirm the Composer vendor and package name before tagging. Create the
annotated release tag, such as v0.2.0, only on the verified commit and use the changelog entry
as the GitHub release notes. Submit the repository to Packagist and verify
the published version in a separate application.
