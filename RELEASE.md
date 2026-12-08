# Release: synth-containers

Release this package from the root of this standalone repository. It is
versioned and published independently of other Synth packages. Tested pairing:
`synth-optimizers==0.2.22` pins `synth-containers==0.4.3`.

## Staging the Glyph dependency

The 0.5.0 candidate accepts `synth-glyph>=0.0.1,<0.1`. For locked development and
qualification before the public Glyph release, copy the three platform wheels
and sdist from the reviewed Glyph `28c5d5bec83bd0502e613bc468bb370b293405c5` release
directory into `.local/glyph-wheelhouse/` in the Containers checkout. The
platform wheel names and SHA-256 values are pinned in `uv.lock`. Run
`uv lock --check` and `uv sync --locked --no-build --no-install-project` from that checkout. A
standalone wheel install can use `--find-links` pointing at the same staged
release directory. The wheel declares an ordinary version requirement.

## Build

Run from the repository root:

```bash
uv run --group dev pytest tests
uv run --group dev ruff check src
python3 scripts/check-type-debt.py
uv build
uv run --group dev twine check dist/*
```

The eight historical metadata/reward failures have been reconciled with the
current contracts. Missing rewards are still asserted before completion;
terminal and recovered catalogs now test both scored and omitted rewards.
The release gate runs the entire suite without deselections. Full-suite
verification remains mandatory, including timing-sensitive annotation tests.
The type-debt gate retains an explicit 173-diagnostic historical baseline;
the integrated candidate currently reports 172 diagnostics,
mostly `invalid-argument-type` and `unresolved-attribute`; annotating that
surface is separate work. Neither is a licence to add more.

For downstream integration releases, compile any touched task-container
entrypoints from their own checkout before publishing.

Internal developer-machine registration of a local build is optional and not
part of the release flow; see `docs/internal/local-dev-build.md`.

## Changelog

- Update `changelog.log` in the same change that updates package version or release docs.
- Organize entries by day: `## YYYY-MM-DD`.
- Keep the file terse: about 20 total lines for the current daily-dev window.
- Use bullets only; no paragraphs, migration snippets, or install code blocks.
- Prefer shipped user-facing changes over implementation narration.
- Link merged PRs where available, for example `[PR #2](https://github.com/synth-laboratories/containers/pull/2)`.
- Include the PyPI version in one bullet when a package was published.
- Keep unreleased or blocked work explicit and short.

## Publish qualified release bytes

The public distribution is `synth-containers`. Use the frozen wheel and sdist
from the release coordinator. The checked manifest (`docs/release/v<version>-publish.json`)
pins the source Git commit and tree, both distribution digests and the required upstream
artifacts. Stage only those two distribution files in a fresh directory. Run from a full
checkout that contains the release source:

```sh
python3 scripts/verify_pypi_release.py "$release_assets" --manifest "docs/release/v${version}-publish.json" --version "$version"
shasum -a 256 "docs/release/v${version}-publish.json"
python3 scripts/verify_pypi_release.py "$release_assets" --manifest "docs/release/v${version}-publish.json" --version "$version" --registry before
```

The offline check validates the local bytes. The registry check also requires
the qualified Glyph and Hillclimb distributions on PyPI and checks any existing
Containers files for an identical digest. The release coordinator records the
independent review before tagging. The GitHub organization administrator must
enable Actions for PyPI publication in `synth-laboratories/containers`.
Carry the manual-only workflow file to the default branch (`main`) for dispatch
discovery (do **not** merge `dev` into `main` due to curated branch exclusions)
and to the approved publishing ref (`dev`) with the reviewed manifest and verifier.
The `pypi-release` environment permits `dev` and requires review by `JoshuaPurtell`.

After those gates, tag the exact source commit from the manifest `v<version>` and
attach the two verified original distributions to the matching GitHub release.
Dispatch `publish-pypi.yml` on `dev` with `version` and `manifest_sha256`.
The job checks the release tag, artifacts and registry before upload, publishes
with OIDC attestations, and compares both registry digests after upload (retrying
Fastly CDN 404/5xx/partial listings while failing immediately on any digest mismatch).
Rerunning the same selection supports a partial upload.

PyPI provenance for 0.4.3 records GitHub owner `synth-laboratories`,
repository `containers`, workflow `publish-pypi.yml` and environment
`pypi-release`. If that historical trust entry was removed, the PyPI project
owner must restore those coordinates in the existing project's Publishing
settings. [Manage trusted publishers](https://pypi.org/manage/project/synth-containers/settings/publishing/).

## Earlier releases

A project-scoped upload token was used for local publication of earlier versions.
The original credential location is the ignored `.env.pypi` in the release checkout
(mode `0600`, variable `UV_PUBLISH_TOKEN`). The 0.5.0 workflow uses GitHub OIDC.
The published 0.4.4 wheel had SHA-256
`fb226fa105f057078217d9058bdee622ee08e6792c199c9cba47364d7742c909`.
The `0.4.6` candidate adds typed eval trace views and static export inventories.
The `v0.4.5` tag was created before complete qualification; that version remains
unpublished and is superseded without moving the tag. The optional external
evals catalog integration requires `SYNTH_EVALS_IMAGE_CATALOG`; unit
catalog fixtures always run.

Published versions are immutable. Check the registry for the current version.
