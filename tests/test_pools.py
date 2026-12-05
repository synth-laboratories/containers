"""Regression tests for the public container-pool client."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any, Mapping

import httpx
import pytest

from synth_containers.adapters import harbor_descriptor
from synth_containers.compat.harbor import harbor_capability_surface
from synth_containers.http_client import HTTPContainerClient
from synth_containers.ontology import ContainerHarnessSubtype
from synth_containers.pools import (
    HARBOR_CONTAINER_SUBTYPE,
    HarborPoolSupportError,
    HarborTaskBundle,
    PoolClient,
    PoolClientError,
    PoolState,
    PoolStateError,
    RolloutOutcome,
    pack_build_context,
    pool_state_admits_rollouts,
    pool_state_is_provisioning,
    pool_state_is_terminal,
    validate_pool_transition,
)


def _write_harbor_task(root: Path, *, environment: str = "") -> None:
    (root / "environment").mkdir(parents=True)
    (root / "environment" / "Dockerfile").write_text("FROM scratch\n")
    (root / "task.toml").write_text(
        """schema_version = "1.1"

[task]
name = "example/harbor-task"

[agent]
timeout_sec = 1800.0

[verifier]
timeout_sec = 900.0

[environment]
build_timeout_sec = 600.0
cpus = 2
memory_mb = 4096
"""
        + environment
    )


def test_harbor_is_a_container_subtype_not_a_runtime() -> None:
    descriptor = harbor_descriptor()
    assert descriptor.runtime_kind is None
    assert descriptor.container_subtype == HARBOR_CONTAINER_SUBTYPE
    capabilities = harbor_capability_surface(
        compute_provider="daytona", container_harness_subtype="opencode"
    )
    payload = capabilities.to_dict()
    assert "runtime_kind" not in payload
    assert payload["container_compute_provider"] == "daytona"
    assert payload["container_subtype"] == "harbor"
    assert payload["container_harness_subtype"] == "opencode"


def test_harbor_task_bundle_preserves_phase_and_resource_semantics(tmp_path: Path) -> None:
    _write_harbor_task(tmp_path, environment="allow_internet = true\n")

    bundle = HarborTaskBundle.from_directory(tmp_path)

    assert bundle.task_name == "example/harbor-task"
    assert bundle.pool_limits() == {"cpu_cores": 2.0, "memory_mb": 4096}
    assert bundle.unsupported_requirements() == ()
    assert bundle.release_metadata()["container_subtype"] == "harbor"
    assert bundle.release_metadata()["harbor_phase_timeouts_seconds"] == {
        "build": 600.0,
        "agent": 1800.0,
        "verifier": 900.0,
    }


def test_harbor_task_bundle_refuses_requirements_pools_cannot_honor(tmp_path: Path) -> None:
    _write_harbor_task(
        tmp_path,
        environment="storage_mb = 8192\nallow_internet = false\n",
    )
    bundle = HarborTaskBundle.from_directory(tmp_path)

    with pytest.raises(HarborPoolSupportError) as exc_info:
        bundle.require_supported()

    message = str(exc_info.value)
    assert "allow_internet=false" in message
    assert "storage_mb" in message


def test_create_harbor_task_release_uses_container_subtype_metadata(tmp_path: Path) -> None:
    _write_harbor_task(tmp_path, environment="allow_internet = true\n")
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        captured.update(payload)
        archive = base64.b64decode(payload["archive_base64"])
        return httpx.Response(
            200,
            json={
                "id": "release-1",
                "source_kind": payload["source_kind"],
                "source_content_hash": hashlib.sha256(archive).hexdigest(),
            },
            request=request,
        )

    async def exercise() -> dict[str, Any]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            return await client.create_harbor_task_release(
                "pool-1",
                task_directory=tmp_path,
                compute_provider="daytona",
                container_harness_subtype=ContainerHarnessSubtype.CLAUDE_CODE,
            )

    release = asyncio.run(exercise())
    assert release["source_kind"] == "docker_context"
    assert captured["source_kind"] == "docker_context"
    assert "runtime_kind" not in captured
    assert "provider" not in captured
    assert "interface_mode" not in captured
    assert captured["metadata"]["container_subtype"] == "harbor"
    assert captured["metadata"]["container_compute_provider"] == "daytona"
    assert captured["metadata"]["container_harness_subtype"] == "claude_code"
    assert "release_metadata" not in captured


def test_harbor_task_release_packs_the_declared_build_context(tmp_path: Path) -> None:
    task_directory = tmp_path / "tasks" / "example"
    task_directory.mkdir(parents=True)
    _write_harbor_task(task_directory, environment="allow_internet = true\n")
    shared_source = tmp_path / "shared" / "dependency.txt"
    shared_source.parent.mkdir()
    shared_source.write_text("required by Dockerfile", encoding="utf-8")

    bundle = HarborTaskBundle.from_directory(task_directory, build_context_root=tmp_path)

    assert bundle.task_config_path == "tasks/example/task.toml"
    assert bundle.dockerfile_path == "tasks/example/environment/Dockerfile"
    assert bundle.build_context_root == tmp_path.resolve()


def test_harbor_task_directory_must_be_inside_build_context(tmp_path: Path) -> None:
    task_directory = tmp_path / "task"
    task_directory.mkdir()
    _write_harbor_task(task_directory, environment="allow_internet = true\n")
    unrelated_context = tmp_path / "elsewhere"
    unrelated_context.mkdir()

    with pytest.raises(HarborPoolSupportError, match="outside build context"):
        HarborTaskBundle.from_directory(task_directory, build_context_root=unrelated_context)


def test_pool_state_contract() -> None:
    assert pool_state_is_provisioning(PoolState.BUILDING)
    assert pool_state_admits_rollouts(PoolState.ACTIVE)
    assert not pool_state_admits_rollouts(PoolState.PAUSED)
    assert pool_state_is_terminal(PoolState.ARCHIVED)

    validate_pool_transition(PoolState.CREATED, PoolState.BUILDING)
    validate_pool_transition(PoolState.FAILED, PoolState.BUILDING)
    validate_pool_transition(PoolState.ACTIVE, PoolState.ARCHIVED)

    with pytest.raises(PoolStateError, match="active -> building"):
        validate_pool_transition(PoolState.ACTIVE, PoolState.BUILDING)
    with pytest.raises(PoolStateError, match="unknown pool state"):
        validate_pool_transition("invented", PoolState.ACTIVE)


def test_pack_build_context_is_deterministic_and_preserves_executable_bit(
    tmp_path: Path,
) -> None:
    script = tmp_path / "entrypoint.sh"
    script.write_text("#!/bin/sh\nexec true\n")
    script.chmod(0o755)
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    excluded = tmp_path / "target"
    excluded.mkdir()
    (excluded / "large.bin").write_bytes(b"ignored")

    first = pack_build_context(tmp_path)
    script.touch()
    second = pack_build_context(tmp_path)

    assert first == second
    assert first[4:8] == b"\x00\x00\x00\x00"
    with tarfile.open(fileobj=io.BytesIO(first), mode="r:gz") as archive:
        names = archive.getnames()
        assert names == sorted(names)
        assert "target" not in names
        assert "target/large.bin" not in names
        assert archive.getmember("entrypoint.sh").mode == 0o755


class _BoundedClient(PoolClient):
    def __init__(self) -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(500, request=request))
        super().__init__(
            api_key="test",
            client=httpx.AsyncClient(base_url="https://example.test", transport=transport),
        )
        self.active = 0
        self.peak = 0
        self.payloads: dict[str, Mapping[str, Any]] = {}

    async def submit(self, pool_id: str, payload: Mapping[str, Any]) -> str:
        del pool_id
        self.active += 1
        self.peak = max(self.peak, self.active)
        rollout_id = f"rollout-{payload['seed']}"
        self.payloads[rollout_id] = payload
        if payload["seed"] == 2:
            self.active -= 1
            raise PoolClientError("seed refused")
        return rollout_id

    async def wait_for(
        self,
        rollout_id: str,
        *,
        timeout_seconds: float,
        poll_interval_seconds: float,
    ) -> RolloutOutcome:
        del timeout_seconds, poll_interval_seconds
        await asyncio.sleep(0.01)
        self.active -= 1
        return RolloutOutcome(
            rollout_id=rollout_id,
            status="completed",
            payload={"result": {"seed": self.payloads[rollout_id]["seed"]}},
        )


def test_run_many_bounds_concurrency_and_keeps_failures_in_order() -> None:
    async def exercise() -> tuple[_BoundedClient, list[RolloutOutcome | PoolClientError]]:
        client = _BoundedClient()
        outcomes = await client.run_many(
            "pool-1",
            ({"seed": seed} for seed in range(5)),
            max_in_flight=2,
        )
        await client._client.aclose()
        return client, outcomes

    client, outcomes = asyncio.run(exercise())

    assert client.peak == 2
    assert [outcome.rollout_id for outcome in outcomes if isinstance(outcome, RolloutOutcome)] == [
        "rollout-0",
        "rollout-1",
        "rollout-3",
        "rollout-4",
    ]
    assert isinstance(outcomes[2], PoolClientError)


def test_preflight_reports_optional_missing_probes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"}, request=request)
        if request.url.path.endswith("/info"):
            return httpx.Response(200, json={"runtime": "craftax"}, request=request)
        return httpx.Response(404, json={"detail": "missing"}, request=request)

    async def exercise() -> dict[str, Any]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            return await client.preflight("pool-1")

    result = asyncio.run(exercise())
    assert result["health"] == {"status": "ok"}
    assert result["info"] == {"runtime": "craftax"}
    assert result["missing"] == ["metadata", "task_info"]


def test_pause_names_a_pre_lifecycle_backend() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "not found"}, request=request)

    async def exercise() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            await client.pause_pool("pool-1")

    with pytest.raises(PoolStateError, match="lifecycle route"):
        asyncio.run(exercise())


def test_pause_uses_the_public_lifecycle_route() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/pools/pool-1/pause"
        return httpx.Response(
            200,
            json={"id": "pool-1", "status": PoolState.PAUSED},
            request=request,
        )

    async def exercise() -> dict[str, Any]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            return await client.pause_pool("pool-1")

    assert asyncio.run(exercise())["status"] == PoolState.PAUSED


def test_resume_uses_the_public_lifecycle_route() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/pools/pool-1/resume"
        return httpx.Response(
            200,
            json={"id": "pool-1", "status": PoolState.ACTIVE},
            request=request,
        )

    async def exercise() -> dict[str, Any]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            return await client.resume_pool("pool-1")

    assert asyncio.run(exercise())["status"] == PoolState.ACTIVE


def test_pause_surfaces_hosted_origin_refusal_as_pool_state_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            json={
                "error": {
                    "code": "rhodes_customer_route_refused",
                    "service": "rhodes",
                    "stage": "public_origin_guard",
                    "status": 403,
                    "cause": "route_not_served_on_hosted_origin",
                }
            },
            request=request,
        )

    async def exercise() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            await client.pause_pool("pool-1")

    with pytest.raises(PoolStateError, match="rhodes_customer_route_refused"):
        asyncio.run(exercise())


def test_resume_surfaces_state_conflict_as_pool_state_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={"detail": "Pool 'pool-1' is 'archived', expected 'paused'."},
            request=request,
        )

    async def exercise() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            await client.resume_pool("pool-1")

    with pytest.raises(PoolStateError, match="expected 'paused'"):
        asyncio.run(exercise())


def test_archive_and_delete_pool_use_post_archive_route() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"pool_id": "pool-1", "status": "archived", "archive": {"state": "archived"}},
                request=request,
            )
        state = "already_archived" if len(seen) > 1 else "archived"
        return httpx.Response(200, json={"pool_id": "pool-1", "status": state}, request=request)

    async def exercise() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            first = await client.archive_pool("pool-1")
            second = await client.delete_pool("pool-1")
            status = await client.get_pool_archive("pool-1")
            return first, second, status

    first, second, status = asyncio.run(exercise())
    assert seen == [
        ("POST", "/v1/pools/pool-1/archive"),
        ("POST", "/v1/pools/pool-1/archive"),
        ("GET", "/v1/pools/pool-1/archive"),
    ]
    assert first["status"] == "archived"
    assert second["status"] == "already_archived"
    assert status["archive"]["state"] == "archived"


def test_set_pool_concurrency_validates_and_uses_put_route() -> None:
    seen: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"pool_id": "pool-1", "concurrency": 4}, request=request)

    async def exercise() -> dict[str, Any]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            for bad in (0, -2, True, "4"):
                with pytest.raises(PoolClientError, match="concurrency must be an integer >= 1"):
                    await client.set_pool_concurrency("pool-1", bad)  # type: ignore[arg-type]
            return await client.set_pool_concurrency("pool-1", 4)

    result = asyncio.run(exercise())
    assert result["concurrency"] == 4
    assert seen == [("PUT", "/v1/pools/pool-1/concurrency", {"concurrency": 4})]


def test_create_image_release_refuses_backend_hash_mismatch() -> None:
    archive = b"deterministic-build-context"
    unexpected = hashlib.sha256(b"different").hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"id": "release-1", "source_content_hash": unexpected},
            request=request,
        )

    async def exercise() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=transport
        ) as transport_client:
            client = PoolClient(api_key="test", client=transport_client)
            await client.create_image_release("pool-1", archive=archive)

    with pytest.raises(PoolClientError, match="hash mismatch"):
        asyncio.run(exercise())

def test_list_methods_read_the_backend_items_envelope() -> None:
    """GET /pools, /pools/{id}/tasks and /pools/{id}/rollouts answer {"items": [...]}.

    Live F14 (2026-09-12): submitted rollouts existed but list_rollouts read
    body["rollouts"] and returned [] before and after four submissions.
    """
    bodies = {
        "/pools": {"items": [{"id": "pool-1"}], "cursor": None, "limit": 100},
        "/pools/pool-1/tasks": {"items": [{"task_id": "echo"}]},
        "/pools/pool-1/rollouts": {
            "items": [{"rollout_id": "smoke"}, {"rollout_id": "r1"}, "not-a-row"],
            "cursor": None,
            "limit": 100,
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        suffix = next(path for path in bodies if request.url.path.endswith(path))
        return httpx.Response(200, json=bodies[suffix], request=request)

    async def run() -> tuple[list, list, list]:
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=httpx.MockTransport(handler)
        ) as http:
            client = PoolClient(api_key="test", client=http)
            return (
                await client.list_rollouts("pool-1"),
                await client.list_tasks("pool-1"),
                await client.list_pools(),
            )

    rollouts, tasks, pools = asyncio.run(run())
    assert [item["rollout_id"] for item in rollouts] == ["smoke", "r1"]
    assert tasks == [{"task_id": "echo"}]
    assert pools == [{"id": "pool-1"}]


def test_list_methods_still_accept_legacy_resource_keys() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"rollouts": [{"rollout_id": "legacy"}]}, request=request)

    async def run() -> list:
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=httpx.MockTransport(handler)
        ) as http:
            return await PoolClient(api_key="test", client=http).list_rollouts("pool-1")

    assert asyncio.run(run()) == [{"rollout_id": "legacy"}]

def test_pool_sdk_configuration_uses_backend_wire_fields_for_all_writes():
    seen = []

    def handler(request):
        seen.append((request.method, json.loads(request.content)))
        return httpx.Response(200, json={"id": "pool", **seen[-1][1]})

    async def exercise():
        async with httpx.AsyncClient(
            base_url="https://example.test", transport=httpx.MockTransport(handler)
        ) as http:
            client = PoolClient(api_key="test", client=http)
            created = await client.create_pool(
                name="craftax",
                backend="arbitrary",
                pool_config={"provider": "docker", "execution_mode": "queued"},
                pool_metadata={"experiment": "cohort"},
            )
            assert created["provider"] == "docker" and created["metadata"] == {
                "experiment": "cohort"
            }
            await client.update_pool(
                "pool", pool_config={"execution_mode": "queued"}, pool_metadata={}
            )
            await client.replace_pool(
                "pool",
                {
                    "name": "replacement",
                    "backend": "arbitrary",
                    "pool_config": {"provider": "docker"},
                    "pool_metadata": {"experiment": "replacement"},
                },
            )

    asyncio.run(exercise())
    assert [method for method, _ in seen] == ["POST", "PATCH", "PUT"]
    assert all("pool_config" not in body and "pool_metadata" not in body for _, body in seen)
    assert seen[1][1] == {"execution_mode": "queued", "metadata": {}}


@pytest.mark.parametrize(
    "config", [{"backend": "harbor"}, {"capacity": 0}, {"metadata": {}}, {"pool_config": {}}, []]
)
def test_pool_config_refuses_conflicting_or_invalid_settings_before_http(config):
    async def exercise():
        def handler(request):
            pytest.fail("invalid configuration reached HTTP")

        async with httpx.AsyncClient(
            base_url="https://example.test", transport=httpx.MockTransport(handler)
        ) as http:
            with pytest.raises(PoolClientError):
                await PoolClient(api_key="test", client=http).create_pool(
                    name="pool", backend="arbitrary", pool_config=config
                )

    asyncio.run(exercise())


@pytest.mark.asyncio
@pytest.mark.parametrize("pooled", [False, True])
async def test_event_clients_forward_page_and_preserve_missing_stream(pooled: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert dict(request.url.params) == {"after": "17", "limit": "3"}
        if request.url.path.endswith("/rollouts/missing/events"):
            return httpx.Response(404)
        assert request.url.path.endswith("/rollouts/active/events")
        return httpx.Response(200, json={"next_sequence": 20})

    async with httpx.AsyncClient(
        base_url="https://example.test", transport=httpx.MockTransport(handler)
    ) as http:
        client = (
            PoolClient(api_key="test", client=http) if pooled else HTTPContainerClient(client=http)
        )
        assert await client.events("active", after=17, limit=3) == {"next_sequence": 20}
        assert await client.events("missing", after=17, limit=3) == {}
