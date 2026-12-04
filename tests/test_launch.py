"""Launcher contract: docker-only up/down, run records, sibling reaping."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path

import pytest

from synth_containers.launch import (
    HTTP_TASK,
    PARENT_LABEL,
    ImageSpec,
    LaunchError,
    down_image,
    list_run_records,
    load_catalog,
    read_run_record,
    resolve_local_digest,
    up_image,
)

DIGEST = "sha256:" + ("ab" * 32)


def _write_catalog(
    root: Path,
    *,
    contract: str = HTTP_TASK,
    extra: str = "",
    image_id: str = "banking77",
) -> None:
    image_dir = root / image_id
    image_dir.mkdir(parents=True, exist_ok=True)
    (image_dir / "Dockerfile").write_text("FROM python:3.12-slim\n", encoding="utf-8")
    (image_dir / "image.toml").write_text(
        "\n".join(
            [
                f'contract = "{contract}"',
                'target_id = "banking77_classify"',
                f'image_name = "evals-{image_id}"',
                "port = 8080",
                extra,
            ]
        ),
        encoding="utf-8",
    )
    (root / "catalog.toml").write_text(
        f'[[image]]\nid = "{image_id}"\npath = "{image_id}"\n',
        encoding="utf-8",
    )


class FakeDocker:
    """In-memory daemon: named containers, labels, and image references."""

    def __init__(self, digest: str = DIGEST, *, healthy: bool = True) -> None:
        self.digest = digest
        self.built: list[str] = []
        self.ran: list[tuple[str, tuple[str, ...]]] = []
        self.images: set[str] = {digest, "evals-banking77:local"}
        self.containers: dict[str, tuple[str, ...]] = {}
        self.removed: list[str] = []
        self.healthy = healthy

    def inspect_id(self, reference: str) -> str | None:
        if reference in self.images or reference.endswith(self.digest):
            return self.digest
        return None

    def build(self, spec: ImageSpec, *, tag: str) -> str:
        self.built.append(tag)
        self.images.add(tag)
        self.images.add(spec.pinned_name(self.digest))
        return self.digest

    def pull(self, reference: str) -> str:
        raise LaunchError(f"unexpected_pull:{reference}")

    def run(self, *, reference: str, name: str, args: Sequence[str]) -> str:
        self.ran.append((reference, tuple(args)))
        self.containers[name] = tuple(args)
        return f"cid-{name}"

    def stop(self, name: str) -> None:
        self.containers.pop(name, None)
        self.removed.append(name)

    def logs(self, name: str, *, tail: int = 200) -> str:
        del tail
        return f"logs:{name}"

    def container_ids(self, *, label: str) -> tuple[str, ...]:
        return tuple(name for name, args in self.containers.items() if label in args)

    def remove(self, references: Sequence[str]) -> None:
        for reference in references:
            self.containers.pop(reference, None)
            self.removed.append(reference)

    def exists(self, name: str) -> bool:
        return name in self.containers

    def is_running(self, name: str) -> bool:
        return self.exists(name)

    def spawn_child(self, name: str, parent: str) -> None:
        self.containers[name] = ("--label", f"{PARENT_LABEL}={parent}")


@pytest.fixture(autouse=True)
def _isolated_run_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNTH_CONTAINERS_RUN_ROOT", str(tmp_path / "run"))


@pytest.fixture
def healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "synth_containers.sdk.ContainerHandle.health",
        lambda self, *, timeout_seconds=5.0: {"status": "ok"},
    )


def test_load_catalog_http_task(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    spec = load_catalog(tmp_path)["banking77"]
    assert spec.contract == HTTP_TASK
    assert spec.target_id == "banking77_classify"
    assert spec.image_name == "evals-banking77"
    assert spec.pull is False
    assert spec.nested is None


def test_host_command_is_forbidden(tmp_path: Path) -> None:
    _write_catalog(tmp_path, extra='command = ["python", "-m", "banking77_classify"]')
    with pytest.raises(LaunchError, match="command_forbidden"):
        load_catalog(tmp_path)


def test_latest_tag_is_refused(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    spec = load_catalog(tmp_path)["banking77"]
    with pytest.raises(LaunchError, match="latest_forbidden"):
        resolve_local_digest(spec, image="evals-banking77:latest", build=False, backend=FakeDocker())


def test_a_tagged_image_name_is_refused_at_catalog_load(tmp_path: Path) -> None:
    # `image_name` is a repository; every build site appends its own `:local`.
    # A baked-in tag produced `evals-banking77:local:local`, an invalid
    # reference that made `synth-containers build` unusable for that image.
    _write_catalog(tmp_path)
    image_toml = tmp_path / "banking77" / "image.toml"
    image_toml.write_text(
        image_toml.read_text(encoding="utf-8").replace(
            'image_name = "evals-banking77"', 'image_name = "evals-banking77:local"'
        ),
        encoding="utf-8",
    )
    with pytest.raises(LaunchError, match="container_image_name_tagged"):
        load_catalog(tmp_path)


def test_a_registry_port_is_not_mistaken_for_a_tag(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    image_toml = tmp_path / "banking77" / "image.toml"
    image_toml.write_text(
        image_toml.read_text(encoding="utf-8").replace(
            'image_name = "evals-banking77"', 'image_name = "registry:5000/evals-banking77"'
        ),
        encoding="utf-8",
    )
    assert load_catalog(tmp_path)["banking77"].image_name == "registry:5000/evals-banking77"


def test_resolve_builds_when_missing(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    spec = load_catalog(tmp_path)["banking77"]
    backend = FakeDocker()
    backend.images.clear()
    assert resolve_local_digest(spec, build=True, backend=backend) == DIGEST
    assert backend.built == ["evals-banking77:local"]


def test_source_backed_resolve_rebuilds_even_when_a_stale_tag_exists(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    spec = load_catalog(tmp_path)["banking77"]
    backend = FakeDocker()

    assert resolve_local_digest(spec, build=True, backend=backend) == DIGEST
    assert backend.built == ["evals-banking77:local"]


def test_no_build_resolves_only_the_local_catalog_tag(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    spec = load_catalog(tmp_path)["banking77"]
    backend = FakeDocker()

    assert resolve_local_digest(spec, build=False, backend=backend) == DIGEST


def test_pull_catalog_uses_declared_image_name_not_the_local_build_tag(tmp_path: Path) -> None:
    _write_catalog(tmp_path, extra="pull = true")
    spec = load_catalog(tmp_path)["banking77"]

    class PullDocker(FakeDocker):
        def __init__(self) -> None:
            super().__init__()
            self.images.clear()
            self.pulled: list[str] = []

        def pull(self, reference: str) -> str:
            self.pulled.append(reference)
            return DIGEST

    backend = PullDocker()
    assert resolve_local_digest(spec, backend=backend) == DIGEST
    assert backend.pulled == ["evals-banking77"]


def test_harbor_image_cannot_http_up(tmp_path: Path) -> None:
    _write_catalog(tmp_path, contract="harbor_environment")
    with pytest.raises(LaunchError, match="not_http_task"):
        up_image("banking77", catalog=tmp_path, backend=FakeDocker())


def test_rollout_environment_is_never_upped(tmp_path: Path) -> None:
    _write_catalog(tmp_path, contract="rollout_environment")
    with pytest.raises(LaunchError, match="rollout_not_up"):
        up_image("banking77", catalog=tmp_path, backend=FakeDocker())


def test_up_writes_run_record_and_down_clears_it(tmp_path: Path, healthy: None) -> None:
    _write_catalog(tmp_path)
    backend = FakeDocker()
    spoofed = "sha256:" + ("cd" * 32)
    record = up_image(
        "banking77",
        catalog=tmp_path,
        backend=backend,
        port=8123,
        env={"SYNTH_CONTAINER_IMAGE_DIGEST": spoofed},
    )
    assert record.container_name == "synth-banking77-8123"
    assert record.url == "http://127.0.0.1:8123"
    assert read_run_record("banking77", 8123) is not None
    _, run_args = backend.ran[-1]
    assert f"SYNTH_CONTAINER_IMAGE_DIGEST={DIGEST}" in run_args
    assert f"SYNTH_CONTAINER_IMAGE_DIGEST={spoofed}" not in run_args
    assert backend.ran[-1][0] == DIGEST
    assert down_image("banking77", port=8123, catalog=tmp_path, backend=backend) is True
    assert read_run_record("banking77", 8123) is None
    assert backend.containers == {}


def test_up_refuses_when_selected_reference_does_not_match_resolved_digest(
    tmp_path: Path, healthy: None
) -> None:
    _write_catalog(tmp_path)
    backend = FakeDocker()
    backend.images.clear()

    def build_without_resolvable_reference(spec: ImageSpec, *, tag: str) -> str:
        del spec, tag
        return DIGEST

    def inspect_nothing(reference: str) -> str | None:
        del reference
        return None

    backend.build = build_without_resolvable_reference  # type: ignore[method-assign]
    backend.inspect_id = inspect_nothing  # type: ignore[method-assign]
    with pytest.raises(LaunchError, match="container_image_digest_mismatch"):
        up_image("banking77", catalog=tmp_path, backend=backend, port=8129)
    assert backend.ran == []


def test_second_up_on_same_pair_refuses_without_replace(tmp_path: Path, healthy: None) -> None:
    _write_catalog(tmp_path)
    backend = FakeDocker()
    up_image("banking77", catalog=tmp_path, backend=backend, port=8124)
    with pytest.raises(LaunchError, match="already_up"):
        up_image("banking77", catalog=tmp_path, backend=backend, port=8124)
    replaced = up_image("banking77", catalog=tmp_path, backend=backend, port=8124, replace=True)
    assert replaced.container_name == "synth-banking77-8124"
    assert len(list_run_records("banking77")) == 1


def test_up_recovers_a_stopped_record_without_replace(tmp_path: Path, healthy: None) -> None:
    _write_catalog(tmp_path)

    class StoppedDocker(FakeDocker):
        stopped_name: str | None = None

        def is_running(self, name: str) -> bool:
            return self.exists(name) and name != self.stopped_name

    backend = StoppedDocker()
    first = up_image("banking77", catalog=tmp_path, backend=backend, port=8127)
    backend.stopped_name = first.container_name

    restarted = up_image("banking77", catalog=tmp_path, backend=backend, port=8127)

    assert restarted.container_name == first.container_name
    assert first.container_name in backend.removed


def test_down_reaps_labelled_siblings_first(tmp_path: Path, healthy: None) -> None:
    _write_catalog(tmp_path)
    backend = FakeDocker()
    up_image("banking77", catalog=tmp_path, backend=backend, port=8125)
    backend.spawn_child("trial-agent", "banking77")
    backend.spawn_child("trial-verifier", "banking77")
    down_image("banking77", port=8125, catalog=tmp_path, backend=backend)
    assert "trial-agent" in backend.removed
    assert "trial-verifier" in backend.removed
    assert backend.containers == {}


def test_down_with_no_record_is_a_noop_success(tmp_path: Path) -> None:
    _write_catalog(tmp_path)
    assert down_image("banking77", port=8126, catalog=tmp_path, backend=FakeDocker()) is False


def test_unhealthy_up_leaves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_catalog(tmp_path)
    backend = FakeDocker()

    def _fail(self, *, timeout_seconds: float = 5.0) -> dict[str, str]:
        raise RuntimeError("nope")

    monkeypatch.setattr("synth_containers.sdk.ContainerHandle.health", _fail)
    with pytest.raises(LaunchError, match="unhealthy"):
        up_image(
            "banking77",
            catalog=tmp_path,
            backend=backend,
            port=8127,
            startup_timeout_seconds=0.5,
        )
    assert backend.containers == {}
    assert read_run_record("banking77", 8127) is None


def test_nested_platform_mounts_socket_and_host_workspace(
    tmp_path: Path, healthy: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNTH_CONTAINERS_WORKSPACE_ROOT", str(tmp_path / "work"))
    _write_catalog(tmp_path, extra='nested = "host_docker"')
    backend = FakeDocker()
    record = up_image("banking77", catalog=tmp_path, backend=backend, port=8128)
    args = backend.ran[-1][1]
    assert any(arg.endswith("docker.sock") for arg in args)
    assert record.workspace_host_root == str(tmp_path / "work" / "banking77-8128")
    assert f"SYNTH_WORKSPACE_HOST_ROOT={tmp_path / 'work' / 'banking77-8128'}" in args
    assert "SYNTH_WORKSPACE_ROOT=/work" in args


def test_socket_mount_without_nested_is_refused(tmp_path: Path) -> None:
    _write_catalog(tmp_path, extra="mount_docker_socket = true")
    with pytest.raises(LaunchError, match="nested_required"):
        load_catalog(tmp_path)


def test_evals_images_catalog_loads() -> None:
    # An optional sibling source tree is not part of a clean Containers install.
    # Explicit enrollment keeps the interop check strict without accidentally
    # selecting another session's incomplete/dirty checkout on the owner's host.
    catalog = os.environ.get("SYNTH_EVALS_IMAGE_CATALOG") or os.environ.get(
        "SYNTH_EVALS_IMAGES_DIR"
    )
    if not catalog:
        pytest.skip(
            "Evals source integration requires SYNTH_EVALS_IMAGE_CATALOG "
            "(or SYNTH_EVALS_IMAGES_DIR)"
        )
    root = Path(catalog)
    specs = load_catalog(root)
    assert set(specs) >= {
        "banking77",
        "healthbench2",
        "craftax-gamebench-rust",
        "rogue-gold",
        "alfworld",
        "harvey-lab",
    }
    assert all(spec.pull is False for spec in specs.values())
    for spec in specs.values():
        assert spec.dockerfile.name != "http_task.Dockerfile" or spec.contract != HTTP_TASK, (
            f"{spec.id} still uses the generic serve stub"
        )


def test_named_build_contexts_use_explicit_catalog_inputs(tmp_path: Path) -> None:
    _write_catalog(tmp_path, extra='[build_contexts]\nengine = "../engine"')
    (tmp_path / "engine").mkdir()
    specs = load_catalog(tmp_path)
    assert specs["banking77"].build_contexts == {"engine": tmp_path / "engine"}


def test_declared_volume_is_mounted_read_only(tmp_path: Path, healthy: None) -> None:
    secrets = tmp_path / "codex-home"
    secrets.mkdir()
    _write_catalog(
        tmp_path,
        extra=f'[[volumes]]\nsource = "{secrets}"\ntarget = "/root/.codex"\nread_only = true',
    )
    backend = FakeDocker()
    up_image("banking77", catalog=tmp_path, backend=backend, port=8129)
    args = backend.ran[-1][1]
    assert f"{secrets}:/root/.codex:ro" in args


def test_missing_volume_source_is_refused(tmp_path: Path) -> None:
    absent = tmp_path / "never-created"
    _write_catalog(
        tmp_path, extra=f'[[volumes]]\nsource = "{absent}"\ntarget = "/root/.codex"'
    )
    # Docker would create the source as an empty directory and the image would
    # come up silently unauthenticated. Refuse instead. The catalog itself still
    # loads: reading it must not depend on the reader's filesystem, only `up`
    # has to be fail-closed.
    load_catalog(tmp_path)
    with pytest.raises(LaunchError, match="volume_source_missing"):
        up_image("banking77", catalog=tmp_path, backend=FakeDocker(), port=8130)


def test_unset_volume_variable_is_refused(tmp_path: Path, monkeypatch) -> None:
    _write_catalog(
        tmp_path,
        extra='[[volumes]]\nsource = "$SYNTH_TEST_CORPUS"\ntarget = "/corpus"',
    )
    monkeypatch.delenv("SYNTH_TEST_CORPUS", raising=False)
    # Unexpanded, `$SYNTH_TEST_CORPUS` is a relative path the daemon would
    # happily create as an empty directory. Name the variable instead.
    with pytest.raises(LaunchError, match="volume_source_unset"):
        up_image("banking77", catalog=tmp_path, backend=FakeDocker(), port=8131)


def test_volume_variable_expands(tmp_path: Path, monkeypatch, healthy: None) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_catalog(
        tmp_path,
        extra='[[volumes]]\nsource = "$SYNTH_TEST_CORPUS"\ntarget = "/corpus"\nread_only = true',
    )
    monkeypatch.setenv("SYNTH_TEST_CORPUS", str(corpus))
    backend = FakeDocker()
    up_image("banking77", catalog=tmp_path, backend=backend, port=8132)
    assert f"{corpus}:/corpus:ro" in backend.ran[-1][1]


def test_annotation_storage_volume_is_created(tmp_path: Path, monkeypatch, healthy: None) -> None:
    monkeypatch.delenv("HARBOR_DEEPSWE_STORAGE", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    _write_catalog(
        tmp_path,
        extra=(
            '[[volumes]]\n'
            'source = "$HARBOR_DEEPSWE_STORAGE"\n'
            'target = "/var/lib/synth/storage"\n'
            "read_only = false"
        ),
    )
    backend = FakeDocker()
    up_image("banking77", catalog=tmp_path, backend=backend, port=8133)
    storage = home / ".synth-containers" / "storage" / "harbor-deepswe"
    assert storage.is_dir()
    assert f"{storage}:/var/lib/synth/storage" in backend.ran[-1][1]


def test_annotation_storage_volume_uses_env(tmp_path: Path, monkeypatch, healthy: None) -> None:
    storage = tmp_path / "ann-store"
    monkeypatch.setenv("HARBOR_DEEPSWE_STORAGE", str(storage))
    _write_catalog(
        tmp_path,
        extra=(
            '[[volumes]]\n'
            'source = "$HARBOR_DEEPSWE_STORAGE"\n'
            'target = "/var/lib/synth/storage"\n'
            "read_only = false"
        ),
    )
    backend = FakeDocker()
    up_image("banking77", catalog=tmp_path, backend=backend, port=8134)
    assert storage.is_dir()
    assert f"{storage}:/var/lib/synth/storage" in backend.ran[-1][1]


@pytest.mark.parametrize("platform", ["linux/amd64", "linux/arm64"])
def test_catalog_build_forwards_explicit_platform_to_daemon(tmp_path, platform):
    from subprocess import CompletedProcess
    from synth_containers.launch import SubprocessDocker, build_image

    class RecordingDocker(SubprocessDocker):
        def _run(self, args, **kwargs):
            if args[0] == "build":
                assert args[args.index("--platform") + 1] == platform
                assert "--build-context" in args
                return CompletedProcess(args, 0, "", "")
            assert args[:2] == ["image", "inspect"]
            value = platform if "{{.Os}}/{{.Architecture}}" in args else DIGEST
            return CompletedProcess(args, 0, value, "")

    _write_catalog(tmp_path, extra='[build_contexts]\nengine = "."')
    assert build_image("banking77", catalog=tmp_path, platform=platform, backend=RecordingDocker()) == DIGEST


def test_catalog_build_refuses_unknown_platform_before_catalog_access(tmp_path):
    from synth_containers.launch import build_image
    with pytest.raises(LaunchError, match="container_image_platform_unsupported"):
        build_image("missing", catalog=tmp_path, platform="windows/amd64")


def test_catalog_build_refuses_wrong_result_platform(tmp_path):
    from subprocess import CompletedProcess
    from synth_containers.launch import SubprocessDocker, build_image

    class WrongPlatformDocker(SubprocessDocker):
        def _run(self, args, **kwargs):
            value = "linux/arm64" if "{{.Os}}/{{.Architecture}}" in args else DIGEST
            return CompletedProcess(args, 0, value, "")

    _write_catalog(tmp_path)
    with pytest.raises(LaunchError, match="container_image_platform_mismatch"):
        build_image("banking77", catalog=tmp_path, platform="linux/amd64", backend=WrongPlatformDocker())
