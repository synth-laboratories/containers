"""HTTP façade for the containers-compat platform."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
import os
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect

from ..nested import NestedError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ..event_log import SSE_HEADERS, RolloutEventLog, iter_sse
from ..metadata import runtime_provenance_from_environment
from ..stream_cursor import StreamCursorError
from .journal_pages import sse_resume_position
from ..live_annotation.api import mount_live_annotation
from .http_requests import (
    RequestParseError,
    parse_combine_reward,
    parse_create_rollout,
    parse_policy_config,
    parse_prepare_rollout,
    parse_put_policy,
    parse_reward_post,
    require_json_object,
    to_policy_config_dict,
    to_put_policy_dict,
)
from .state import CompatPlatform
from .reward import REWARD_STREAM_KINDS, reward_api_catalog
from .reward_nodes import product_combiner
from .targets import TARGETS, TargetSpec, advertised_reward_authority, advertised_reward_calculator


def _raise_platform(result: dict[str, Any]) -> dict[str, Any]:
    if "error" in result:
        status = int(result["status_code"]) if "status_code" in result else 400
        raise HTTPException(status_code=status, detail=result)
    return result


def _platform_response(result: dict[str, Any], *, default_status: int = 400) -> Any:
    if "error" in result:
        status = int(result["status_code"]) if "status_code" in result else default_status
        return JSONResponse(status_code=status, content=result)
    return result


def _http_from_parse(exc: BaseException) -> HTTPException:
    status = exc.status_code if isinstance(exc, RequestParseError) else 422
    return HTTPException(status_code=status, detail=str(exc))


def create_compat_app(
    target: str | TargetSpec = "openenv_echo",
    *,
    storage_root: str | Path | None = None,
    runtime_config: dict[str, Any] | None = None,
    enable_policy_revision: bool = False,
) -> FastAPI:
    """Build the FastAPI compat facade for ``target``.

    ``enable_policy_revision`` defaults to ``False`` (fail-closed) so targets are
    not falsely advertised as honoring ``synth.policy-revision.v1``
    (``next_rollout_update.v1``). Enable it only when the backing runtime reads
    the immutable ``PolicyConfig`` / ``PolicyRevision`` bound for each rollout
    (built-in runtimes do not uniformly consume ``components.prompt_fields`` or
    arbitrary ``components.config`` keys).
    """
    spec = TARGETS[target] if isinstance(target, str) else target
    platform = CompatPlatform(
        spec,
        storage_root=storage_root,
        runtime_config=runtime_config,
        enable_policy_revision=enable_policy_revision,
    )
    app = FastAPI(title=f"synth-containers-compat:{spec.target_id}")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )
    app.state.platform = platform
    app.state.spec = spec
    mount_live_annotation(app, platform.live_annotation, platform=platform)

    def _runtime_identity() -> dict[str, Any]:
        """Safe, non-secret identity used by orchestrators for adoption receipts."""
        instance_id = (os.environ.get("SYNTH_CONTAINER_INSTANCE_ID") or os.environ.get("HOSTNAME") or "").strip()
        provenance = runtime_provenance_from_environment()
        return {
            "schema_version": "synth.container-runtime-identity.v1",
            "instance_id": instance_id or None,
            "image_digest": provenance.image_digest,
            "producer_source_revision": provenance.producer_source_revision,
            "environment_version": spec.environment_version,
        }

    def _sse_event(rollout_id: str, envelope: Any) -> dict[str, Any]:
        row = envelope.to_dict()
        row["rollout_id"] = rollout_id
        return row

    def _annotation_surface() -> dict[str, Any] | None:
        mounted = getattr(app.state, "annotation", None)
        if mounted is None:
            return None
        return {
            "schema": "synth.container.annotation-api.v1",
            "mounted": True,
            "catalog": "/annotation/catalog",
            "status": "/annotation/status",
            "rewrites_reward_signal": False,
            "hidden_cot": False,
        }

    @app.get("/health", response_model=dict[str, Any])
    async def health() -> dict[str, Any] | JSONResponse:
        payload = {
            "status": "ok",
            "target": spec.target_id,
            "runtime_family": spec.runtime_family.value,
            "environment_ref": spec.environment_ref,
            "runtime_identity": _runtime_identity(),
        }
        if spec.health_probe is not None:
            extra = spec.health_probe()
            if isinstance(extra, dict):
                payload.update(extra)
            if str(payload.get("status") or "ok") != "ok":
                return JSONResponse(status_code=503, content=payload)
        surface = _annotation_surface()
        if surface is not None:
            payload["annotation"] = "mounted"
            payload["annotation_api"] = surface
        return payload

    @app.get("/metadata")
    @app.get("/info")
    async def metadata() -> dict[str, Any]:
        payload = platform.metadata_payload()
        if spec.metadata_extra is not None:
            extra = spec.metadata_extra(payload)
            if isinstance(extra, dict):
                payload = extra
        payload["runtime_identity"] = _runtime_identity()
        surface = _annotation_surface()
        if surface is not None:
            payload["annotation_api"] = surface
        return payload

    @app.get("/task_catalog")
    async def task_catalog() -> dict[str, Any]:
        return platform.task_catalog_payload()

    @app.get("/task_info")
    async def task_info() -> dict[str, Any]:
        return platform.task_info_payload()

    @app.post("/task_instances/materialize")
    async def materialize_task_instances(request: Request) -> dict[str, Any]:
        body = await request.json()
        task_id = body.get("task_id")
        seeds = body.get("seeds")
        limits = body.get("limits")
        if not isinstance(task_id, str) or not task_id.strip():
            raise HTTPException(status_code=422, detail="task_id_required")
        if (
            not isinstance(seeds, list)
            or not seeds
            or len(seeds) > 100
            or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise HTTPException(status_code=422, detail="seeds_must_be_1_to_100_distinct_integers")
        if not isinstance(limits, dict):
            raise HTTPException(status_code=422, detail="limits_required")
        try:
            instances = platform.materialize_task_instances(task_id.strip(), seeds)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "schema_version": "synth.container.task-instances.v1",
            "instances": [{**instance, "limits": limits} for instance in instances],
        }

    @app.get("/policy")
    async def get_policy() -> dict[str, Any]:
        return platform.policy_state_payload()

    @app.post("/rollouts/prepare")
    async def prepare(request: Request) -> Any:
        try:
            body = await request.json()
            req = parse_prepare_rollout(body)
        except (RequestParseError, ValueError) as exc:
            # Translate once at the HTTP edge: parse failures are 422, not 500.
            raise _http_from_parse(exc) from exc
        if platform.enable_policy_revision and req.policy_revision_id is not None:
            revision_error = platform.check_prepared_policy_revision(req.policy_revision_id)
            if revision_error is not None:
                return _platform_response(revision_error)
        if not req.telemetry.enabled:
            raise HTTPException(status_code=400, detail="prepare_requires_telemetry")
        if req.telemetry.enabled:
            bad = platform._refuse_transport(req.telemetry.transport)
            if bad:
                return _raise_platform(bad)
        rollout_id = req.rollout_id
        if not rollout_id:
            rollout_id = f"roll_{uuid.uuid4().hex[:12]}"
        retention = (
            req.telemetry.retention if req.telemetry.retention is not None else spec.retention
        )
        if rollout_id in platform.logs:
            if platform.logs[rollout_id].closed:
                raise HTTPException(status_code=409, detail=f"event_log_sealed:{rollout_id}")
            bound_transport, bound_retention = platform.stream_bindings.get(
                rollout_id, (req.telemetry.transport, retention)
            )
            if (bound_transport, bound_retention) != (req.telemetry.transport, retention):
                raise HTTPException(
                    status_code=409, detail=f"rollout_prepare_identity_conflict:{rollout_id}"
                )
            pin = platform.pins.get(rollout_id)
            if pin is None:
                raise HTTPException(
                    status_code=409,
                    detail=f"rollout_prepare_identity_missing:{rollout_id}",
                )
            if pin.seed is None:
                raise HTTPException(
                    status_code=500,
                    detail=f"rollout_prepare_seed_missing:{rollout_id}",
                )
            requested_seed = (
                int(pin.seed) if req.seed is None and req.task_instance_id is None else req.resolved_seed()
            )
            requested_task = req.task_instance_id or f"seed:{requested_seed}"
            requested_revision = req.policy_revision_id or pin.policy_revision_id
            if (
                pin.seed != requested_seed
                or (req.replicate_index is not None and req.replicate_index != pin.replicate_index)
                or (req.attempt_index is not None and req.attempt_index != pin.attempt_index)
                or (req.retry_of is not None and req.retry_of != pin.retry_of)
                or (req.policy_version is not None and req.policy_version != pin.policy_version)
                or (
                    req.trace_correlation_id is not None
                    and req.trace_correlation_id != pin.trace_correlation_id
                )
                or pin.task_instance_id != requested_task
                or pin.policy_revision_id != requested_revision
            ):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "error": "rollout_prepare_identity_conflict",
                        "rollout_id": rollout_id,
                        "prepared": {
                            "seed": pin.seed,
                            "task_instance_id": pin.task_instance_id,
                            "policy_revision_id": pin.policy_revision_id,
                        },
                        "requested": {
                            "seed": requested_seed,
                            "task_instance_id": requested_task,
                            "policy_revision_id": requested_revision,
                        },
                    },
                )
            return {
                "rollout_id": rollout_id,
                "seed": pin.seed,
                "task_instance_id": pin.task_instance_id,
                "policy_ref": pin.policy_ref,
                "policy_revision_id": pin.policy_revision_id,
                "stream": platform.stream_descriptor_for(rollout_id),
                "replayed": True,
            }
        try:
            descriptor = platform.prepare(
                rollout_id,
                req.telemetry.transport,
                retention,
                request=req,
            )
        except RuntimeError as exc:
            detail = str(exc)
            if detail.startswith(("event_log_sealed:", "event_log_unrecoverable:")):
                raise HTTPException(status_code=409, detail=detail) from exc
            raise
        pin = platform.pins.get(rollout_id)
        if pin is None:
            raise HTTPException(
                status_code=500,
                detail=f"rollout_prepare_pin_missing:{rollout_id}",
            )
        return {
            "rollout_id": rollout_id,
            "seed": pin.seed,
            "task_instance_id": pin.task_instance_id,
            "policy_ref": pin.policy_ref,
            "policy_revision_id": pin.policy_revision_id,
            "stream": descriptor,
        }

    @app.post("/rollouts")
    async def start(request: Request) -> Any:
        try:
            body = await request.json()
            has_revision_id = (
                isinstance(body, dict)
                and isinstance(body.get("policy_revision_id"), str)
                and bool(body["policy_revision_id"].strip())
            )
            req = parse_create_rollout(
                body,
                require_policy_pin=not (platform.enable_policy_revision and has_revision_id),
            )
        except (RequestParseError, ValueError) as exc:
            # Translate once at the HTTP edge: parse failures are 422, not 500.
            raise _http_from_parse(exc) from exc
        try:
            result = await asyncio.to_thread(platform.start_rollout, req)
        except NestedError as exc:
            # A rollout that named a trial the platform does not carry is a bad
            # request, not a platform fault. A 500 tells the caller nothing; the
            # known ids are in the message, so hand them back.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _platform_response(result)

    @app.post("/rollout", include_in_schema=False)
    async def optimizer_rollout(request: Request) -> Any:
        if spec.compat_rollout is not None:
            if platform.enable_policy_revision:
                try:
                    body = await request.json()
                except ValueError as exc:
                    raise _http_from_parse(exc) from exc
                if isinstance(body, dict) and body.get("policy_revision_id") is not None:
                    revision_error = platform.check_prepared_policy_revision(
                        body["policy_revision_id"]
                    )
                    if revision_error is not None:
                        return _platform_response(revision_error)
            return await spec.compat_rollout(request, platform, spec)
        return await start(request)

    @app.post("/rollouts/{rollout_id}/complete")
    async def complete(rollout_id: str) -> Any:
        result = await asyncio.to_thread(platform.complete_rollout, rollout_id)
        return _platform_response(result)

    @app.get("/rollouts/{rollout_id}")
    async def rollout_status(rollout_id: str) -> Any:
        return _platform_response(platform.rollout_status(rollout_id), default_status=404)

    @app.get("/rollouts/{rollout_id}/events")
    async def poll_events(
        rollout_id: str,
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=1000, ge=1, le=10_000),
        ack: int | None = Query(default=None, ge=0),
        wait_ms: int = Query(default=0, ge=0, le=10_000),
        cursor: str | None = Query(default=None, max_length=4096),
        kinds: list[str] | None = Query(default=None),
        scoped: bool = Query(default=False),
    ) -> Any:
        result = platform.events_payload(rollout_id, after, limit, kinds=kinds, ack=ack, cursor=cursor, scoped=scoped)
        if (wait_ms > 0 and "error" not in result
                and not any(row.get("sequence") is not None for row in result["events"])):
            scanned = result["cursor"].get("scanned_through", result["cursor"]["high_water"])
            deadline = time.monotonic() + wait_ms / 1000.0
            while True:
                log = platform.logs.get(rollout_id)
                if log is None or log.closed or log.high_water > scanned or log._write_failed:
                    break
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(0.05)
            result = platform.events_payload(rollout_id, after, limit, kinds=kinds, ack=ack, cursor=cursor, scoped=scoped)
        return _platform_response(result, default_status=404)

    @app.get("/rollouts/{rollout_id}/frames/{step}.png")
    async def frame_asset(rollout_id: str, step: int) -> FileResponse:
        try:
            frame_path = RolloutEventLog.frame_asset_path(platform.storage_root, rollout_id, step)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="frame_not_found") from exc
        if not frame_path.is_file():
            raise HTTPException(status_code=404, detail="frame_not_found")
        return FileResponse(frame_path, media_type="image/png")

    @app.get("/rollouts/{rollout_id}/frames/{step}/{name}.png")
    async def named_frame_asset(rollout_id: str, step: int, name: str) -> FileResponse:
        try:
            frame_path = RolloutEventLog.frame_asset_path(
                platform.storage_root, rollout_id, step, name
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="frame_not_found") from exc
        if not frame_path.is_file():
            raise HTTPException(status_code=404, detail="frame_not_found")
        return FileResponse(frame_path, media_type="image/png")

    @app.get("/rollouts/{rollout_id}/stream")
    async def sse(
        rollout_id: str, request: Request,
        cursor: str | None = Query(default=None, max_length=4096),
        scoped: bool = Query(default=False),
        kinds: list[str] | None = Query(default=None),
    ) -> StreamingResponse:
        log = platform.logs.get(rollout_id)
        if log is None or not platform.transport_is_bound(rollout_id, "sse"):
            raise HTTPException(status_code=404, detail=f"telemetry_not_enabled:{rollout_id}")
        try:
            after, resume, scoped = sse_resume_position(
                log, last_event_id=request.headers.get("last-event-id"),
                cursor=cursor, scoped=scoped, kinds=kinds,
            )
        except StreamCursorError as error:
            raise HTTPException(status_code=error.status_code, detail=error.code) from error
        return StreamingResponse(
            iter_sse(log, request, after=after, extra={"rollout_id": rollout_id},
                     kinds=kinds, cursor=resume, scoped=scoped),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.websocket("/rollouts/{rollout_id}/ws")
    async def rollout_websocket(websocket: WebSocket, rollout_id: str) -> None:
        log = platform.logs.get(rollout_id)
        if log is None or not platform.transport_is_bound(rollout_id, "websocket"):
            await websocket.close(code=4404, reason="telemetry_not_enabled")
            return
        await websocket.accept()
        after = 0
        try:
            while True:
                emitted = False
                for envelope in log.after(after):
                    if envelope.sequence is not None:
                        after = envelope.sequence
                    await websocket.send_json(_sse_event(rollout_id, envelope))
                    emitted = True
                if log.closed:
                    await websocket.close(code=1000)
                    return
                if not emitted:
                    await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            return

    @app.get("/reward/catalog")
    async def reward_catalog() -> dict[str, Any]:
        return reward_api_catalog(
            calculator=advertised_reward_calculator(spec),
            authority=advertised_reward_authority(spec),
            aggregation=str(spec.reward_kind),
            live=bool(spec.live_reward),
        )

    @app.get("/reward")
    async def get_reward(rollout_id: str = Query(...)) -> dict[str, Any]:
        return platform.get_reward(rollout_id)

    @app.get("/rollouts/{rollout_id}/reward")
    async def get_reward_path(rollout_id: str) -> dict[str, Any]:
        return platform.get_reward(rollout_id)

    @app.get("/rollouts/{rollout_id}/reward/events")
    async def reward_events(
        rollout_id: str,
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=1000, ge=1, le=10_000),
        cursor: str | None = Query(default=None, max_length=4096),
        scoped: bool = Query(default=False),
    ) -> Any:
        result = platform.events_payload(rollout_id, after, limit, kinds=tuple(REWARD_STREAM_KINDS), cursor=cursor, scoped=scoped)
        return _platform_response(result, default_status=404)

    @app.get("/rollouts/{rollout_id}/reward/stream")
    async def reward_sse(
        rollout_id: str, request: Request,
        cursor: str | None = Query(default=None, max_length=4096),
        scoped: bool = Query(default=False),
    ) -> StreamingResponse:
        log = platform.logs.get(rollout_id)
        if log is None or not platform.transport_is_bound(rollout_id, "sse"):
            raise HTTPException(status_code=404, detail=f"telemetry_not_enabled:{rollout_id}")
        try:
            after, resume, scoped = sse_resume_position(
                log, last_event_id=request.headers.get("last-event-id"),
                cursor=cursor, scoped=scoped, kinds=REWARD_STREAM_KINDS,
            )
        except StreamCursorError as error:
            raise HTTPException(status_code=error.status_code, detail=error.code) from error
        return StreamingResponse(
            iter_sse(
                log,
                request,
                after=after,
                extra={"rollout_id": rollout_id},
                kinds=REWARD_STREAM_KINDS,
                cursor=resume,
                scoped=scoped,
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    @app.post("/reward")
    async def post_reward(request: Request) -> Any:
        try:
            body = await request.json()
            req = parse_reward_post(body)
        except (RequestParseError, ValueError) as exc:
            # Translate once at the HTTP edge: parse failures are 422, not 500.
            raise _http_from_parse(exc) from exc
        result = platform.compute_reward(
            rollout_id=req.rollout_id,
            evidence=req.evidence,
            mode=req.mode,
            rescore=req.rescore,
            plan_ref=req.evaluation_plan_ref,
            after_sequence=req.after_sequence,
        )
        if "error" in result:
            status = int(result["status_code"]) if "status_code" in result else 400
            return JSONResponse(status_code=status, content=result)
        if "http_status" in result and result["http_status"] == 202:
            return JSONResponse(status_code=202, content=result)
        return result

    @app.post("/reward/combine")
    async def combine(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
            req = parse_combine_reward(body)
        except (RequestParseError, ValueError) as exc:
            # Translate once at the HTTP edge: parse failures are 422, not 500.
            raise _http_from_parse(exc) from exc
        return product_combiner(req.bases, req.required)

    @app.get("/evaluations/{evaluation_id}")
    async def get_evaluation(evaluation_id: str) -> dict[str, Any]:
        row = platform.evaluations.get(evaluation_id) or platform.reward_by_execution_id.get(
            evaluation_id
        )
        if row is None:
            raise HTTPException(status_code=404, detail=f"unknown_evaluation:{evaluation_id}")
        return row

    @app.get("/evaluations/{evaluation_id}/events")
    async def evaluation_events(evaluation_id: str) -> dict[str, Any]:
        events = platform.evaluation_logs.get(evaluation_id)
        row = platform.evaluations.get(evaluation_id) or platform.reward_by_execution_id.get(
            evaluation_id
        )
        if events is None and row is None:
            raise HTTPException(status_code=404, detail=f"unknown_evaluation:{evaluation_id}")
        status = row["status"] if row is not None and "status" in row else None
        return {
            "evaluation_id": evaluation_id,
            "status": status,
            "events": events or [],
        }

    if platform.enable_policy_revision:
        @app.post("/policy-revisions")
        async def publish_policy_revision(request: Request) -> Any:
            try:
                body = require_json_object(
                    await request.json(), operation="POST /policy-revisions"
                )
            except (RequestParseError, ValueError) as exc:
                raise _http_from_parse(exc) from exc
            result = await run_in_threadpool(platform.publish_policy_revision, body)
            return _platform_response(result)

        @app.post("/policy-revisions/{policy_revision_id}/prepare")
        async def prepare_policy_revision(policy_revision_id: str, request: Request) -> Any:
            try:
                raw_bytes = await request.body()
                raw_body: object = {} if not raw_bytes.strip() else await request.json()
                body = require_json_object(
                    raw_body, operation="POST /policy-revisions/{policy_revision_id}/prepare"
                )
            except (RequestParseError, ValueError) as exc:
                raise _http_from_parse(exc) from exc
            result = await run_in_threadpool(
                platform.prepare_policy_revision, policy_revision_id, body
            )
            return _platform_response(result)

    @app.post("/policy-configs")
    @app.post("/policy-configs/{config_id}")
    async def policy_configs(request: Request, config_id: str | None = None) -> Any:
        try:
            body = await request.json()
            req = parse_policy_config(body, path_config_id=config_id)
        except (RequestParseError, ValueError) as exc:
            # Translate once at the HTTP edge: parse failures are 422, not 500.
            raise _http_from_parse(exc) from exc
        result = await run_in_threadpool(
            platform.register_policy_config, req.config_id, to_policy_config_dict(req)
        )
        return _platform_response(result)

    @app.put("/policy")
    async def put_policy(request: Request) -> Any:
        try:
            body = await request.json()
            req = parse_put_policy(body)
        except (RequestParseError, ValueError) as exc:
            # Translate once at the HTTP edge: parse failures are 422, not 500.
            raise _http_from_parse(exc) from exc
        result = await run_in_threadpool(platform.put_policy, to_put_policy_dict(req))
        return _platform_response(result)

    @app.post("/policy/restart")
    async def restart_policy() -> dict[str, Any]:
        return await run_in_threadpool(platform.restart_policy)

    @app.post("/world/stop")
    async def world_stop() -> dict[str, Any]:
        return platform.world_stop()

    @app.post("/world/restart")
    async def world_restart() -> Any:
        return _platform_response(platform.restart_world())

    @app.get("/artifacts/{artifact_id}")
    async def get_artifact(artifact_id: str) -> dict[str, Any]:
        row = platform.artifact(artifact_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"unknown_artifact:{artifact_id}")
        payload = {k: v for k, v in row.items() if k != "bytes"}
        blob = row["bytes"] if "bytes" in row and row["bytes"] is not None else b""
        payload["size"] = len(blob)
        return payload

    @app.get("/rollouts/{rollout_id}/trace")
    async def get_trace(rollout_id: str) -> dict[str, Any]:
        trace = platform.trace_payload(rollout_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"trace_not_sealed:{rollout_id}")
        return trace

    @app.get("/rollouts/{rollout_id}/trace/bundle")
    async def get_trace_bundle(rollout_id: str) -> FileResponse:
        archive = platform.trace_bundle_archive(rollout_id)
        if archive is None:
            raise HTTPException(status_code=404, detail=f"trace_bundle_not_sealed:{rollout_id}")
        return FileResponse(
            archive,
            media_type="application/zip",
            filename=f"{rollout_id}.trace-v5.zip",
        )

    @app.post("/rollouts/{rollout_id}/drop_session")
    async def drop_session(rollout_id: str) -> Any:
        result = platform.drop_session(rollout_id)
        return _platform_response(result)

    if spec.mount_routes is not None:
        spec.mount_routes(app, platform, spec)

    return app
