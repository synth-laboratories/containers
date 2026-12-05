"""Harbor's own IDs and verifier output bind each retained trial to its journal."""

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from synth_containers.harbor_trial_journal import export_trial


def write(path, obj):
    path.write_text(json.dumps(obj))


@pytest.fixture
def trial(tmp_path):
    job_id = str(uuid4())
    directory = tmp_path / "task__trial"
    directory.mkdir()
    lock = {"schema_version": 2, "environment": {"type": "docker"}}
    finished = "2026-12-05T18:00:00Z"
    write(
        tmp_path / "lock.json",
        {"schema_version": 3, "harbor": {"version": "0.26.0"}, "trials": [lock]},
    )
    write(tmp_path / "result.json", {"schema_version": 1, "id": job_id, "finished_at": finished})
    write(directory / "lock.json", lock)
    write(
        directory / "result.json",
        {
            "schema_version": 1,
            "id": str(uuid4()),
            "finished_at": finished,
            "trial_name": directory.name,
            "exception_info": None,
            "config": {
                "job_id": job_id,
                "trial_name": directory.name,
                "environment": {"type": "docker"},
            },
            "verifier_result": {"rewards": {"reward": 0.0}},
            "reward_valid": True,
        },
    )
    (directory / "verifier").mkdir()
    (directory / "verifier/reward.txt").write_text("0\n")
    return directory


def test_atomic_export_and_reopen(trial):
    journal = trial.parent / "run.jsonl"
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _: export_trial(trial, journal), range(2)))
    assert first == second == export_trial(trial, journal)
    rows = [json.loads(line) for line in journal.read_bytes().splitlines()]
    (run,) = [row for row in rows if row["kind"] == "run"]
    assert run["body"] == {"harbor_job_id": first["harbor_job_id"], "workload": "containers"}
    opening = next(row["body"]["envelope"]["payload"] for row in rows
                   if row["kind"] == "containers:rollout")
    assert first["environment"] == "docker"
    assert "environment" not in opening
    (judgment,) = [row for row in rows if row["kind"] == "judgment"]
    assert judgment["body"]["value"] == {"kind": "measured", "value": 0, "unit": "harbor_reward"}
    journal.write_bytes(b"\n".join(journal.read_bytes().splitlines()[:-2]) + b"\n")
    with pytest.raises(ValueError, match="judgment_conflict"):
        export_trial(trial, journal)


def test_mismatched_verifier_file_and_unrelated_job_refused_before_output(trial):
    journal = trial.parent / "run.jsonl"
    (trial / "verifier/reward.txt").write_text("1")
    with pytest.raises(ValueError, match="reward_mismatch"):
        export_trial(trial, journal)
    result = json.loads((trial.parent / "result.json").read_bytes())
    write(trial.parent / "result.json", result | {"id": str(uuid4())})
    with pytest.raises(ValueError, match="trial_job_mismatch"):
        export_trial(trial, journal)
    assert not journal.exists()


def test_unscored_trial_projects_no_judgment(trial):
    journal = trial.parent / "run.jsonl"
    result = json.loads((trial / "result.json").read_bytes())
    write(
        trial / "result.json",
        result
        | {
            "verifier_result": None,
            "reward_valid": False,
            "exception_info": {"exception_type": "RuntimeError"},
        },
    )
    (trial / "verifier/reward.txt").unlink()
    assert export_trial(trial, journal)["reward"] is None
    rows = [json.loads(line) for line in journal.read_bytes().splitlines()]
    assert all(row["kind"] != "judgment" for row in rows)
    assert next(row["body"] for row in rows if row["kind"] == "finish") == {"termination": "error"}
