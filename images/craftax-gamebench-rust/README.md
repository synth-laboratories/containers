# Craftax GameBench rust HTTP task

Rust GameBench gold + the synth-containers façade. Catalog id:
`craftax-gamebench-rust`. `synth-containers` does not name Craftax; this
directory is the particular container.

Do not use `nonsensitive/craftax_go_explore` (JAX). Do not serve a fixture world.

## Up

Direct module startup requires an explicitly qualified executable for that
runtime in `SYNTH_CRAFTAX_GOLD_BIN`. It never builds a crate on startup. The
Docker image supplies its qualified executable for its declared Linux platform.

Prefer the module so Ctrl+C stops **both** rust and the façade. Catalog `up`
runs the same command as a subprocess; a wrapper SIGTERM can leave rust
listening.

```bash
export SYNTH_CONTAINER_IMAGE_CATALOG=/path/to/containers/images/craftax-gamebench-rust
export SYNTH_CRAFTAX_GOLD_BIN=/path/to/qualified/host-native/craftax_gold

cd containers/images/craftax-gamebench-rust
PYTHONPATH=. python -m craftax_gold --port 8080
```

Same stack through the catalog:

```bash
synth-containers up craftax-gamebench-rust \
  --catalog /path/to/containers/images/craftax-gamebench-rust \
  --port 8080
```

`/health` is 200 only when rust gold is up (`gold_ok: true`). Otherwise 503.
Do not set `SYNTH_CRAFTAX_URL` unless you are attaching to gold you already
started.

Other players, same gold: `--goex` (true checkpoints), `--code-policy`
(`PUT /policy`; `engine_generation` stays 1), or `--target craftax_nanohorizon`
(PUT `policy.py` **and** bind a sampler config; contest speedrun). Default up
stays `craftax_react`.

`synth-containers serve --target craftax_react` is the wrong path (public
`TARGETS` has no Craftax).

The runtime image consumes two explicit frozen contexts: `CRAFTAX_ENGINE_ARTIFACTS`
and `CONTAINERS_WHEEL_CONTEXT`. It never compiles Rust during image assembly or
startup. Prepare the engine from a clean, pinned `craftax-runtime` checkout:

```bash
python scripts/prepare_craftax_runtime.py \
  --source-root /path/to/clean/craftax-runtime \
  --output-root "$PWD/.local/craftax-runtime-builds" \
  --launcher /path/to/synth-dev/local_dev/scripts/core_dev_build.py \
  --storage-guard /path/to/synth-dev/local_dev/scripts/storage_target_guard.py \
  --mbx-linux-dir /path/to/qualified/linux-amd64-mbx \
  --platform linux/amd64
```

The command reports its frozen runtime directory and retains source/compiler
hashes, test/build logs and cleanup state. The compiler has a bounded lifetime,
two CPUs, 8 GiB memory, the normal shared admission lane and an 8 GiB owned target
guard. Source is read-only at the same path used by runtime data lookup. Existing
shared mbx caches retain their 80 GiB policy. A retained uncertain operation is
reconciled before replacement; no raw Cargo fallback is available.

Set `CRAFTAX_ENGINE_ARTIFACTS` to that qualified runtime directory and
`CONTAINERS_WHEEL_CONTEXT` to a directory containing exactly one qualified
`synth-containers` wheel. The image verifies binary/data closure and compiler
identity, installs dependencies from the hash-locked requirements, then installs
that wheel without resolving another SDK version. Select `linux/arm64` or
`linux/amd64` explicitly and provide the matching qualified mbx binary. Compiler
package caches are separated by platform. Local compiler qualification does not
establish hosted placement qualification.

Through the maintained host build launcher, assemble the same selected platform:
`synth-containers build craftax-gamebench-rust --catalog images/craftax-gamebench-rust --platform linux/amd64`.
The catalog builder verifies the resulting image architecture. Runtime assembly
also verifies the engine ELF and manifest against that architecture, refusing a
mismatched engine rather than relabeling it.

Use this directory's dedicated `catalog.toml` for NanoHorizon and live evals.
The parent `containers/images/catalog.toml` is a development inventory and may
name unrelated images that are not present in a clean Craftax checkout.

NanoHorizon public GEPA (`craftax_nanohorizon`): `GET /program` and
`POST /rollout` overlay `system_prompt`. Contest eval still PUTs `policy.py`
and uses `POST /rollouts`. Rebuild this image after pulling those routes.
Do not point GEPA at cookbook JAX Crafter.

## ReAct Luna low rollout

Paid planner reads `OPENROUTER_API_KEY` at request time (evals `.env` is fine).
Default episode pin is 120 env steps; cap it unless you want a long Luna run.

```bash
export OPENROUTER_API_KEY  # already in the server env if you sourced .env before up
export SYNTH_CRAFTAX_MAX_STEPS=12   # set on the server process before up

curl -sS http://127.0.0.1:8080/health

curl -sS -X POST http://127.0.0.1:8080/policy-configs \
  -H 'Content-Type: application/json' \
  -d '{
    "config_id": "luna_low",
    "harness": "react",
    "config": {
      "provider": "openrouter",
      "model": "openai/gpt-5.6-luna",
      "effort": "low",
      "api_key_env": "OPENROUTER_API_KEY",
      "max_tokens": 2048,
      "parse_retries": 2
    }
  }'

curl -sS -X POST http://127.0.0.1:8080/rollouts \
  -H 'Content-Type: application/json' \
  -d '{
    "telemetry": {"enabled": true, "transport": "sse"},
    "task_instance_id": "seed:0",
    "policy_ref": {"harness": "react", "config": "luna_low"}
  }'

# use rollout_id from the start response
curl -sS -X POST http://127.0.0.1:8080/reward \
  -H 'Content-Type: application/json' \
  -d '{"rollout_id":"<id>","mode":"terminal"}'
```

Env-sum is `eval:craftax.env_sum`. Stream: `GET /rollouts/<id>/events?after=0`.
Policy session should show `model: openai/gpt-5.6-luna`, `reasoning_effort: low`.

## Who attaches this URL

Evals workshop cases, Desktop Inventory, SFT/GELO recipes, and `gate --craftax-url` all talk to **this** façade (`:8080`), not rust gold `:8098` and not `run_service.py`. Harbor GameBench DEO stays on Harbor.

## AMD64 preparation

The preparation command accepts `--platform linux/amd64` with the qualified
Linux AMD64 mbx directory. Its default remains `linux/arm64`. Both the requested
Docker compiler platform and output ELF architecture must match that selection;
the preparation and runtime verifier share the same pinned compiler identities.
A mismatched compiler is refused before creating build output. Package placement
still requires the sealed execution requirements, inspected artifact and matching
qualified offer; platform selection alone is not hosted execution qualification.

The AMD64 compiler run and Modal CPU execution must be qualified separately.
These source changes do not supply an AMD64 artifact or imply a completed build.

### Explicit staged preparation

After the two bounded SYN-5642 attempts timed out, an opt-in source path separates
prerequisite installation from compiler work. `scripts/prepare_craftax_staged.py`
does not change the original preparer's default behavior. It freezes the exact
18 cached AMD64 `.deb` packages in `scripts/craftax_toolseed_packages.json`, the
Rust base image, qualified mbx bytes, clean source inputs and maintained guard
scripts. Planning performs no Docker/compiler/provider operation.

```sh
python scripts/prepare_craftax_staged.py plan \
  --source-root "$CRAFTAX_SOURCE" --output-root "$OWNED_STAGED_OUTPUTS" \
  --mbx-linux-dir "$QUALIFIED_AMD64_MBX" --deb-root "$RETAINED_AMD64_APT_ARCHIVES" \
  --launcher "$MAINTAINED_BUILD_LAUNCHER" --storage-guard "$MAINTAINED_TARGET_GUARD" \
  --operation-id "$NEW_OPERATION_UUID_HEX"
```

Review the resulting plan and its code/package/source hashes before dispatch.
Run each stage separately in its owner-approved build window, with no other
build in this task's lane. Each dispatch rechecks the owner50GiB floor and uses
maintained admission plus the8GiB target guard.

```sh
python scripts/prepare_craftax_staged.py run --plan "$PLAN" --stage seed
python scripts/prepare_craftax_staged.py run --plan "$PLAN" --stage test
python scripts/prepare_craftax_staged.py run --plan "$PLAN" --stage binary
```

These are **three stages, not a25-minute aggregate run**. Each container has the
unchanged1500-second execution bound; each outer guarded call has an1800-second
queue/start/exit bound. Seed sealing has a separate120-second guarded commit
bound. Total configured guarded waiting/execution maximum is5520seconds before
bounded cleanup/readback and local hash/copy work. There is no automatic retry,
failed-stage overwrite or timeout extension. A stage directory retained after
interruption requires explicit reconciliation, not another `run` invocation.

The seed installs only frozen packages with network disabled and is committed
only after a successful stopped-container readback. Test and binary containers
use its exact image ID, the same owned target path, offline locked mbx and fixed
CPU/memory limits. A passed, independently-cleaned test receipt seals all target
bytes; binary preparation refuses changes or a pre-existing `craftax_gold`.
Only a fresh AMD64 ELF plus independently confirmed cleanup produces the
runtime context and final compiler-artifact receipt. Failed/unknown cleanup
never authorizes a later stage. Retain the complete plan/three-receipt chain.

Source tests qualify custody and command generation only. They do not prove the
seed can install, that compilation fits its bounds, or that a runtime/provider
works. Those remain the explicit gated qualification; no prepared runtime or
package may be accepted from this path before it passes.

The staged seed inspects the pinned parent index with explicit `--platform linux/amd64`
and requires descriptor digest `sha256:39f68a3e8e3ff425f8945ffa91128e60ff930d53e17fbb5214e95824bdd46f1b`.
It runs that parent reference with `--platform linux/amd64 --pull never`; the local
engine resolves this child through the parent although direct child aliases are
unavailable. Retained index bytes in `scripts/craftax_rust_pinned_manifest.json`
hash to the legacy index digest and prove the child's platform lineage. Every
stage checks the observed platform before admission. Seed receipts bind the
observed input image ID and descriptor. The stopped seed must match that exact
image ID and ownership label before commit; a runtime descriptor, when exposed,
must also match. Missing runtime descriptor proof is explicitly `unavailable`.
Existing exact-image cleanup guards are unchanged. Final manifests retain
`rust_image` and add `rust_image_child` and `rust_index_manifest_sha256`.
An unresolved parent, missing descriptor or wrong platform fails before admission.
No pull or fallback to a host-selected alias is permitted.
