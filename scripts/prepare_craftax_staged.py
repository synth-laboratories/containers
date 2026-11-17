#!/usr/bin/env python3
"""Explicit tool-seed, library-test and binary stages; the original preparer is unchanged.

Each invocation runs one stage through maintained admission/storage guards. No
stage resumes a failed operation, accepts a stale binary, or extends its timeout.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
from enum import StrEnum
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict

HERE = Path(__file__).resolve().parent
LEGACY = runpy.run_path(str(HERE / "prepare_craftax_runtime.py"))
BOUNDARY = LEGACY["BOUNDARY"]
BASE_IMAGE = LEGACY["RUST_IMAGE"]
BASE_CHILD = "rust@sha256:39f68a3e8e3ff425f8945ffa91128e60ff930d53e17fbb5214e95824bdd46f1b"
BASE_MANIFEST = HERE / "craftax_rust_pinned_manifest.json"
BASE_MANIFEST_SHA256 = "2775a09d208ff0d7c1f50490c45b62db929e87ba1dcbc3f2132ac71a704bcdd3"
PLATFORM = "linux/amd64"
PACKAGES = HERE / "craftax_toolseed_packages.json"
STAGE_SECONDS = 1500
COMMIT_SECONDS = 120
HOST_FLOOR = 50 * 1024**3
TARGET_LIMIT = LEGACY["TARGET_LIMIT"]
LIBRARY_TEST_COUNT = 12


class Stage(StrEnum):
    SEED = "seed"
    TEST = "test"
    BINARY = "binary"


class State(StrEnum):
    INTENT = "intent"
    PASSED = "passed"
    FAILED = "failed"
    CLEANUP_PENDING = "cleanup_pending"


class ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Plan(ClosedModel):
    schema_version: str = "synth.craftax.staged-plan.v1"
    operation_id: str
    root: Path
    source: Path
    source_revision: str
    source_inputs: dict[str, str]
    compiler: Path
    compiler_sha256: str
    launcher: Path
    storage_guard: Path
    code_inputs: dict[str, str]
    packages: dict[str, str]
    base_image: str = BASE_IMAGE
    base_child: str = BASE_CHILD
    base_manifest_sha256: str = BASE_MANIFEST_SHA256
    platform: str = PLATFORM
    stage_seconds: int = STAGE_SECONDS


class Receipt(ClosedModel):
    schema_version: str = "synth.craftax.stage-receipt.v1"
    operation_id: str
    stage: Stage
    state: State
    plan_sha256: str
    previous_sha256: Optional[str] = None
    exit_code: Optional[int] = None
    cleanup: Optional[str] = None
    instance_id: Optional[str] = None
    image_id: Optional[str] = None
    input_image_id: Optional[str] = None
    input_descriptor_digest: Optional[str] = None
    runtime_descriptor_digest: Optional[str] = None
    runtime_descriptor_proof: str = "unavailable"
    target_sha256: Optional[str] = None
    library_tests_passed: Optional[int] = None
    binary_sha256: Optional[str] = None
    runtime_directory: Optional[str] = None
    error: Optional[str] = None


def digest(path: Path) -> str:
    return LEGACY["digest"](path)


def save(path: Path, value: ClosedModel) -> None:
    temporary = path.with_suffix(".pending")
    with temporary.open("w") as stream:
        stream.write(value.model_dump_json(indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def operation_id(value: str) -> str:
    if UUID(value).hex != value:
        raise ValueError("canonical operation UUID hex required")
    return value


def closed_files(root: Path) -> str:
    """Bind owned compiler target content, including Cargo fingerprints."""
    content = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("compiler target symlink refused")
        if path.is_file():
            content[str(path.relative_to(root))] = digest(path)
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def validate_base_lineage(plan: Plan) -> None:
    if plan.base_child != BASE_CHILD or plan.base_manifest_sha256 != BASE_MANIFEST_SHA256:
        raise ValueError("pinned AMD64 child contract changed")
    if "sha256:" + plan.base_manifest_sha256 != plan.base_image.split("@", 1)[1]:
        raise ValueError("pinned index digest lineage changed")
    if digest(BASE_MANIFEST) != plan.base_manifest_sha256:
        raise ValueError("retained pinned manifest changed")
    manifest = json.loads(BASE_MANIFEST.read_text())
    matches = [row for row in manifest["manifests"]
               if row["digest"] == plan.base_child.split("@", 1)[1]
               and row.get("platform") == {"architecture": "amd64", "os": "linux"}]
    if len(matches) != 1:
        raise ValueError("pinned AMD64 child lineage missing")


def validate_inputs(plan: Plan) -> None:
    validate_base_lineage(plan)
    if plan.schema_version != "synth.craftax.staged-plan.v1" or plan.base_image != BASE_IMAGE:
        raise ValueError("staged compiler contract mismatch")
    if plan.platform != PLATFORM or plan.stage_seconds != STAGE_SECONDS:
        raise ValueError("staged compiler platform or bound mismatch")
    operation_id(plan.operation_id)
    for path in (plan.root, plan.source, plan.compiler, plan.launcher, plan.storage_guard):
        if not path.is_absolute() or path.resolve() != path or not path.is_relative_to(BOUNDARY):
            raise ValueError("owned absolute compiler paths required")
    if plan.launcher.name != "core_dev_build.py" or plan.storage_guard != plan.launcher.with_name("storage_target_guard.py"):
        raise ValueError("maintained admission/storage pair required")
    expected = LEGACY["PLATFORMS"][PLATFORM]["mbx_sha256"]
    if plan.compiler_sha256 != expected or digest(plan.compiler / "mbx") != expected:
        raise ValueError("qualified AMD64 mbx required")
    code = [Path(__file__), HERE / "prepare_craftax_runtime.py", PACKAGES, BASE_MANIFEST, LEGACY["PLATFORM_POLICY"], plan.launcher, plan.storage_guard, plan.launcher.parent.parent / "host_preflight.py"]
    if set(plan.code_inputs) != {str(path) for path in code}:
        raise ValueError("compiler preparation closure changed")
    package_contract = json.loads(PACKAGES.read_text())
    expected_packages = {p["name"]: p["sha256"] for p in package_contract["packages"]}
    if plan.packages != expected_packages:
        raise ValueError("pinned tool-seed package contract changed")
    for directory in (plan.root / "target", plan.root / "inputs/debs"):
        if directory.is_symlink() or directory.resolve() != directory or not directory.is_dir():
            raise ValueError("owned stage directories required")
    for name, checksum in plan.code_inputs.items():
        if digest(Path(name)) != checksum:
            raise ValueError("compiler preparation input changed")
    if subprocess.check_output(["git", "-C", str(plan.source), "rev-parse", "HEAD"], text=True).strip() != plan.source_revision:
        raise ValueError("source revision changed")
    if subprocess.check_output(["git", "-C", str(plan.source), "status", "--porcelain"], text=True):
        raise ValueError("clean source required")
    if LEGACY["source_inputs"](plan.source) != plan.source_inputs:
        raise ValueError("source bytes changed")
    directory = plan.root / "inputs/debs"
    if {p.name for p in directory.iterdir()} != set(plan.packages):
        raise ValueError("tool-seed package closure changed")
    for name, checksum in plan.packages.items():
        path = directory / name
        if path.is_symlink() or digest(path) != checksum:
            raise ValueError("tool-seed package bytes changed")


def prerequisite(plan: Plan, stage: Stage, plan_hash: str) -> Optional[Receipt]:
    previous = {Stage.TEST: Stage.SEED, Stage.BINARY: Stage.TEST}.get(stage)
    if previous is None:
        return None
    path = plan.root / previous.value / "receipt.json"
    receipt = Receipt.model_validate_json(path.read_text())
    if receipt.operation_id != plan.operation_id or receipt.stage != previous or receipt.plan_sha256 != plan_hash:
        raise ValueError("stage receipt identity mismatch")
    if receipt.state != State.PASSED or receipt.exit_code != 0 or receipt.cleanup != "independently_absent":
        raise ValueError("successful cleaned predecessor required")
    if receipt.image_id is None:
        raise ValueError("qualified seed identity required")
    if stage == Stage.BINARY:
        if receipt.library_tests_passed != LIBRARY_TEST_COUNT:
            raise ValueError("complete library test receipt required")
        seed = prerequisite(plan, Stage.TEST, plan_hash)
        assert seed is not None
        if receipt.previous_sha256 != digest(plan.root / "seed/receipt.json") or receipt.image_id != seed.image_id:
            raise ValueError("qualified seed chain changed")
        if receipt.target_sha256 != closed_files(plan.root / "target"):
            raise ValueError("qualified library target changed")
    return receipt


def library_test_count(log: Path) -> int:
    results = re.findall(r"^test result: ok\. (\d+) passed; 0 failed; 0 ignored;", log.read_text(), flags=re.MULTILINE)
    if results != [str(LIBRARY_TEST_COUNT)]:
        raise ValueError("exact unignored library test result required")
    return LIBRARY_TEST_COUNT


def stage_script(stage: Stage) -> str:
    if stage == Stage.SEED:
        return "set -eu\nexport DEBIAN_FRONTEND=noninteractive\ndpkg -i /seed-debs/*.deb\ndpkg --audit\npython3 --version\npkg-config --version\nrustc --version\n"
    manifest = LEGACY["SOURCE_MOUNT"] + "/gold_rust/Cargo.toml"
    command = "test --lib" if stage == Stage.TEST else "build --bin craftax_gold"
    return f"set -eu\n/mbx/mbx {command} --offline --locked --release --manifest-path {manifest}\n"


def container_command(plan: Plan, stage: Stage, image: str, cidfile: Path) -> list[str]:
    command = ["docker", "run", "--pull", "never", "--platform", PLATFORM, "--network", "none",
        "--name", f"rhodes-craftax-{plan.operation_id}-{stage.value}", "--cidfile", str(cidfile),
        "--label", "synth.rhodes.craftax-compiler=" + plan.operation_id,
        "--memory", "8g", "--cpus", "2"]
    if stage == Stage.SEED:
        command += ["--mount", f"type=bind,src={plan.root / 'inputs/debs'},dst=/seed-debs,readonly"]
    else:
        cache = BOUNDARY / "artifacts/linux-mbx-cache/local-image-linux-amd64"
        for source, target, readonly in [
            (plan.source, LEGACY["SOURCE_MOUNT"], True), (plan.root / "target", "/owned-target", False),
            (plan.compiler, "/mbx", True), (cache / "cargo-home", "/var/cache/cargo", False),
            (cache / "mbx-cache", "/var/cache/mbx", False),
        ]:
            command += ["--mount", f"type=bind,src={source},dst={target}" + (",readonly" if readonly else "")]
        command += ["--workdir", LEGACY["SOURCE_MOUNT"]]
        environment = {"CARGO_TARGET_DIR": "/owned-target", "CARGO_HOME": "/var/cache/cargo",
            "MBX_CACHE_DIR": "/var/cache/mbx", "CARGO_BUILD_JOBS": "2", "MBX_TARGET_VIEWS": "0",
            "RUSTC_WRAPPER": "", "CARGO_BUILD_RUSTC_WRAPPER": "", "CARGO_NET_OFFLINE": "true",
            "MBX_GC_MAX_TOTAL_SIZE": "80GiB", "MBX_GC_MIN_FREE_SIZE": "20GiB", "MBX_GC_INTERVAL": "10m"}
        for key, value in environment.items():
            command += ["--env", key + "=" + value]
    return command + [image, "timeout", "--signal=TERM", "--kill-after=10", str(STAGE_SECONDS), "/bin/sh", "-ec", stage_script(stage)]


def guarded(plan: Plan, command: list[str], log: Path, environment: dict[str, str], *, timeout: int) -> subprocess.CompletedProcess:
    preflight = subprocess.run([sys.executable, str(plan.launcher.parent.parent / "host_preflight.py"), "--json"],
        capture_output=True, text=True, timeout=20)
    log.with_name(log.stem + "-preflight.json").write_text(preflight.stdout)
    if preflight.returncode != 0 or not json.loads(preflight.stdout)["allowed"]:
        raise ValueError("host preflight refused")
    if shutil.disk_usage(BOUNDARY).free < HOST_FLOOR:
        raise ValueError("owner 50 GiB admission floor")
    wrapped = [sys.executable, str(plan.launcher), "--wait-seconds", "60", "--label",
        "craftax-stage-" + plan.operation_id, "--job-class", "qualification", "--", sys.executable,
        str(plan.storage_guard), "--target", str(plan.root / "target"), "--limit-bytes", str(TARGET_LIMIT), "--", *command]
    with log.open("w") as output:
        child = subprocess.Popen(wrapped, stdout=output, stderr=subprocess.STDOUT, env=environment)
        try:
            return subprocess.CompletedProcess(wrapped, child.wait(timeout=timeout))
        except BaseException:
            # SIGTERM lets the maintained launcher run its exact-descendant
            # cleanup before this coordinator reconciles the compiler ID.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
            raise


def image_identity(reference: str, environment: dict[str, str]) -> tuple[str, str, Optional[str]]:
    row = json.loads(subprocess.check_output(["docker", "image", "inspect", "--platform", PLATFORM, reference], env=environment, text=True, timeout=20))[0]
    return row["Id"], row["Os"] + "/" + row["Architecture"], (row.get("Descriptor") or {}).get("digest")


def qualify_binary(plan: Plan, receipt: Receipt) -> Receipt:
    binary = plan.root / "target/release/craftax_gold"
    with binary.open("rb") as stream:
        header = stream.read(20)
    if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != 62 or not os.access(binary, os.X_OK):
        raise ValueError("fresh executable AMD64 ELF required")
    return receipt.model_copy(update={"binary_sha256": digest(binary)})


def assemble_runtime(plan: Plan, receipt: Receipt) -> Receipt:
    if receipt.state != State.PASSED or receipt.cleanup != "independently_absent" or receipt.binary_sha256 is None:
        raise ValueError("clean qualified binary stage required")
    binary = plan.root / "target/release/craftax_gold"
    if digest(binary) != receipt.binary_sha256:
        raise ValueError("qualified binary changed")
    runtime = plan.root / "runtime"
    runtime.mkdir()
    shutil.copy2(binary, runtime / "craftax_gold")
    for name in plan.source_inputs:
        if name.startswith(("defaults/", "shared/assets/craftax/")):
            target = runtime / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(plan.source / name, target)
    checksum = digest(runtime / "craftax_gold")
    manifest = {"schema_version": "synth.craftax.compiler-artifact.v1", "source_revision": plan.source_revision,
        "source_input_sha256": plan.source_inputs, "platform": PLATFORM, "rust_image": BASE_IMAGE, "rust_image_child": plan.base_child,
        "rust_index_manifest_sha256": plan.base_manifest_sha256,
        "mbx_sha256": plan.compiler_sha256, "binary_sha256": checksum,
        "staged_plan_sha256": receipt.plan_sha256, "tool_seed_image_id": receipt.image_id}
    (runtime / "build-inputs.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return receipt.model_copy(update={"binary_sha256": checksum, "runtime_directory": str(runtime)})


def run_stage(path: Path, stage: Stage) -> Receipt:
    plan = Plan.model_validate_json(path.read_text())
    validate_inputs(plan)
    with (plan.root / "stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_hash = digest(path)
        previous = prerequisite(plan, stage, plan_hash)
        directory = plan.root / stage.value
        directory.mkdir()  # Never overwrite a retained/uncertain attempt.
        receipt_path = directory / "receipt.json"
        receipt = Receipt(operation_id=plan.operation_id, stage=stage, state=State.INTENT, plan_sha256=plan_hash,
            previous_sha256=digest(plan.root / previous.stage.value / "receipt.json") if previous else None)
        save(receipt_path, receipt)
        environment = dict(os.environ)
        config = directory / "docker-config"
        config.mkdir(mode=0o700)
        (config / "config.json").write_text('{"auths":{}}\n')
        endpoint = subprocess.check_output(["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True, timeout=20).strip()
        if not endpoint.startswith("unix://"):
            raise ValueError("local Unix Docker endpoint required")
        environment.update(DOCKER_CONFIG=str(config), DOCKER_HOST=endpoint, TMPDIR=str(plan.root / "tmp"))
        base = plan.base_image if previous is None else previous.image_id
        assert base is not None  # Prerequisite validation requires the seed identity.
        image, observed_platform, descriptor = image_identity(base, environment)
        if observed_platform != PLATFORM:
            raise ValueError("qualified seed platform changed")
        if stage == Stage.SEED and descriptor != plan.base_child.split("@", 1)[1]:
            raise ValueError("exact AMD64 child descriptor unavailable or mismatched")
        if stage == Stage.BINARY and (plan.root / "target/release/craftax_gold").exists():
            raise ValueError("stale binary exists before binary stage")
        cidfile = directory / "container-id"
        receipt = receipt.model_copy(update={"image_id": image, "input_image_id": image, "input_descriptor_digest": descriptor})
        save(receipt_path, receipt)
        try:
            result = guarded(plan, container_command(plan, stage, base, cidfile), directory / "stage.log", environment, timeout=1800)
            receipt = receipt.model_copy(update={"exit_code": result.returncode})
            if result.returncode != 0:
                raise RuntimeError("bounded compiler stage failed")
            validate_inputs(plan)
            if stage == Stage.SEED:
                # Commit only a stopped, successfully completed exact owned seed.
                identifier = cidfile.read_text().strip()
                row = json.loads(subprocess.check_output(["docker", "inspect", identifier], env=environment, text=True, timeout=20))[0]
                if row["State"]["Running"] or row["State"]["ExitCode"] != 0 or row["Image"] != image or row["Config"]["Labels"].get("synth.rhodes.craftax-compiler") != plan.operation_id:
                    raise ValueError("seed container custody mismatch")
                runtime_descriptor = (row.get("ImageManifestDescriptor") or {}).get("digest")
                if runtime_descriptor is not None and runtime_descriptor != descriptor:
                    raise ValueError("seed runtime descriptor mismatch")
                receipt = receipt.model_copy(update={"runtime_descriptor_digest": runtime_descriptor,
                    "runtime_descriptor_proof": "matched" if runtime_descriptor is not None else "unavailable"})
                commit = guarded(plan, ["docker", "commit", "--pause=false", identifier], directory / "commit.log", environment, timeout=COMMIT_SECONDS)
                if commit.returncode != 0:
                    raise RuntimeError("tool-seed commit failed")
                lines = (directory / "commit.log").read_text().splitlines()
                identifiers = [line for line in lines if line.startswith("sha256:") and len(line) == 71]
                if len(identifiers) != 1:
                    raise ValueError("exact tool-seed image receipt missing")
                seed, platform, _ = image_identity(identifiers[0], environment)
                if platform != PLATFORM:
                    raise ValueError("tool-seed image platform mismatch")
                receipt = receipt.model_copy(update={"image_id": seed})
            elif stage == Stage.TEST:
                receipt = receipt.model_copy(update={"target_sha256": closed_files(plan.root / "target"),
                    "library_tests_passed": library_test_count(directory / "stage.log")})
            else:
                receipt = qualify_binary(plan, receipt)
            receipt = receipt.model_copy(update={"state": State.PASSED})
        except BaseException as error:
            receipt = receipt.model_copy(update={"state": State.FAILED, "error": type(error).__name__})
            raise
        finally:
            cleanup = LEGACY["cleanup_compiler"](f"rhodes-craftax-{plan.operation_id}-{stage.value}", plan.operation_id, cidfile, environment, image_id=image)
            receipt = receipt.model_copy(update={"cleanup": cleanup["status"], "instance_id": cleanup["instance_id"]})
            if receipt.state == State.PASSED and receipt.cleanup != "independently_absent":
                receipt = receipt.model_copy(update={"state": State.CLEANUP_PENDING})
            save(receipt_path, receipt)
        if receipt.state != State.PASSED:
            raise RuntimeError("stage cleanup requires reconciliation")
        if stage == Stage.BINARY:
            try:
                receipt = assemble_runtime(plan, receipt)
                save(receipt_path, receipt)
                artifact = {"schema_version": "synth.craftax.compiler-artifact.v1", "status": "qualified",
                    "operation_id": plan.operation_id, "source_revision": plan.source_revision,
                    "source_root": str(plan.source), "source_input_sha256": plan.source_inputs,
                    "platform": PLATFORM, "rust_image": BASE_IMAGE, "rust_image_child": plan.base_child,
        "rust_index_manifest_sha256": plan.base_manifest_sha256, "mbx_sha256": plan.compiler_sha256,
                    "compiler_image_id": receipt.image_id, "binary_sha256": receipt.binary_sha256,
                    "runtime_directory": receipt.runtime_directory,
                    "cleanup": {"status": receipt.cleanup, "instance_id": receipt.instance_id},
                    "staged_plan_sha256": plan_hash,
                    "stage_receipts": {value.value: digest(plan.root / value.value / "receipt.json") for value in Stage}}
                (plan.root / "compiler-artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
            except BaseException as error:
                receipt = receipt.model_copy(update={"state": State.FAILED, "error": type(error).__name__})
                save(receipt_path, receipt)
                raise
        return receipt


def create_plan(args) -> Path:
    source, root, compiler, launcher, guard, deb_root = map(LEGACY["owned"],
        (args.source_root, args.output_root / operation_id(args.operation_id), args.mbx_linux_dir,
         args.launcher, args.storage_guard, args.deb_root))
    package_contract = json.loads(PACKAGES.read_text())
    if package_contract["base_image"] != BASE_IMAGE or package_contract["platform"] != PLATFORM:
        raise ValueError("tool-seed package contract mismatch")
    packages = {p["name"]: p["sha256"] for p in package_contract["packages"]}
    for name, checksum in packages.items():
        if Path(name).name != name or (deb_root / name).is_symlink() or digest(deb_root / name) != checksum:
            raise ValueError("pinned prerequisite package missing or changed")
    root.mkdir(parents=True)  # Existing operation cannot be replaced.
    for directory in ("inputs/debs", "target", "tmp"):
        (root / directory).mkdir(parents=True)
    for name in packages:
        shutil.copy2(deb_root / name, root / "inputs/debs" / name)
    code = [Path(__file__), HERE / "prepare_craftax_runtime.py", PACKAGES, BASE_MANIFEST, LEGACY["PLATFORM_POLICY"], launcher, guard, launcher.parent.parent / "host_preflight.py"]
    plan = Plan(operation_id=args.operation_id, root=root, source=source,
        source_revision=subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
        source_inputs=LEGACY["source_inputs"](source), compiler=compiler, compiler_sha256=digest(compiler / "mbx"),
        launcher=launcher, storage_guard=guard, code_inputs={str(p): digest(p) for p in code}, packages=packages)
    validate_inputs(plan)
    path = root / "plan.json"
    save(path, plan)
    return path


def interrupted(signum, frame):
    raise KeyboardInterrupt("owned staged compiler interrupted")


def main():
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="freeze local inputs only; no Docker/compiler execution")
    for name in ("source-root", "output-root", "mbx-linux-dir", "launcher", "storage-guard", "deb-root"):
        plan.add_argument("--" + name, type=Path, required=True)
    plan.add_argument("--operation-id", default=uuid4().hex)
    run = sub.add_parser("run", help="execute exactly one separately admitted bounded stage")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--stage", choices=list(Stage), required=True)
    args = parser.parse_args()
    if args.command == "plan":
        print(create_plan(args))
    else:
        print(run_stage(args.plan, Stage(args.stage)).model_dump_json())


if __name__ == "__main__":
    main()
