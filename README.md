<h1 align="center">synth-containers</h1>
<p align="center">The task contract for Synth Swarms and evaluations — wrap any task as a small HTTP service with a typed rollout boundary.</p>
<p align="center">
<a href="https://pypi.org/project/synth-containers/">PyPI</a> ·
<a href="https://docs.usesynth.ai">Docs</a> ·
<a href="https://github.com/synth-laboratories/synth-ai">synth-ai</a>
</p>

A Synth container is a small HTTP service around a task. It owns the dataset, the
scoring/verifier logic, the mutable prompt or policy fields, and the policy-model
credential boundary. Callers see one URL and a typed rollout contract — they never
import your task package or read private evaluator state. The same contract works
whether the task is a classifier, a coding agent, or a live environment, and in
Python, Rust, or TypeScript.

## Install

```bash
pip install synth-containers
# or
uv add synth-containers
```

## Development

```bash
git clone https://github.com/synth-laboratories/containers.git
cd containers
uv sync --group dev
uv run --group dev pytest tests
```

## The contract

| Route | Method | Purpose |
| --- | --- | --- |
| `/metadata` | GET | contract version + capabilities |
| `/program` | GET | mutable prompt fields + seed candidate |
| `/dataset` | GET | split names + row counts |
| `/dataset/rows` | POST | rows for a requested seed list |
| `/rollouts` | POST | run a candidate on a row → reward + usage |
| `/health` | GET | liveness |

The Python SDK also provides `Container`, `Container.serve()`,
`ContainerHandle`, `ContainerConnection`, and `ContainerRunner` (url, command,
in-process app, or local `image_id`). CLI: `synth-containers serve` and
`synth-containers up`.

## Runnable local example (no provider credentials)

After `pip install synth-containers`, save this as `smoke.py` and run
`python smoke.py`. It starts a loopback-only server, scores a deterministic
exact-match task, prints `reward: 1.0`, and shuts the server down. This is an
SDK/HTTP smoke test, not a model-quality evaluation.

```python
from datetime import datetime, timezone
import httpx
from synth_containers import Container

container = Container("local-exact-match", default_submission_mode="sync")

@container.rollout
def rollout(payload):
    now = datetime.now(timezone.utc).isoformat()
    reward = float(payload["answer"] == payload["expected"])
    return {
        "rollout_id": payload["rollout_id"],
        "status": "completed", "success_status": "success",
        "created_at": now, "updated_at": now,
        "summary": {"reward": reward},
    }

with container.serve() as running:
    with httpx.Client(timeout=10, trust_env=False) as client:
        response = client.post(running.url + "/rollouts", json={
            "rollout_id": "smoke-1", "answer": "hello", "expected": "hello",
        })
        response.raise_for_status()
        result = response.json()
        assert result["status"] == "completed"
        assert result["summary"]["reward"] == 1.0
        print("reward:", result["summary"]["reward"])
```

## Links

- [Synth Swarms](https://www.usesynth.ai) — homepage
- [Documentation](https://docs.usesynth.ai) — API and SDK guides
- [`synth-ai`](https://github.com/synth-laboratories/synth-ai) — Python SDK, CLI and MCP server for Synth Swarms
- [Agent skill](skills/containers/SKILL.md) — drop into a coding agent to build and debug containers
- [Contract OpenAPI](openapi/container-contract-v1.yaml)
- [Immutable live policy revisions](docs/immutable_policy_revisions.md) — install multiple harness variants and pin each rollout explicitly

## License

MIT
