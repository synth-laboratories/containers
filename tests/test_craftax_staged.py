"""Staged compiler custody tests; no Docker, compiler or provider calls."""
import importlib.util
import json
import sys
from pathlib import Path
from uuid import uuid4

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/prepare_craftax_staged.py"
SPEC = importlib.util.spec_from_file_location("craftax_staged", PATH)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


@pytest.fixture
def plan(tmp_path):
    root = tmp_path / uuid4().hex
    (root / "target").mkdir(parents=True)
    return module.Plan(operation_id=root.name, root=root, source=tmp_path / "source",
        source_revision="a" * 40, source_inputs={}, compiler=tmp_path / "compiler",
        compiler_sha256="b" * 64, launcher=tmp_path / "core_dev_build.py",
        storage_guard=tmp_path / "storage_target_guard.py", code_inputs={}, packages={})


def receipt(plan, stage, **changes):
    if stage == module.Stage.TEST:
        changes.setdefault("library_tests_passed", module.LIBRARY_TEST_COUNT)
    value = module.Receipt(operation_id=plan.operation_id, stage=stage, state=module.State.PASSED,
        plan_sha256="plan", exit_code=0, cleanup="independently_absent", image_id="sha256:" + "c" * 64,
        **changes)
    path = plan.root / stage.value / "receipt.json"
    path.parent.mkdir()
    module.save(path, value)
    return value


def test_seed_is_offline_and_does_not_compile(plan):
    command = module.container_command(plan, module.Stage.SEED, "pinned-base", plan.root / "cid")
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("timeout") + 3] == "1500"
    script = command[-1]
    assert "dpkg -i /seed-debs/*.deb" in script
    assert "apt-get" not in script and "mbx" not in script and "cargo" not in script


def test_compiler_stages_share_target_and_keep_bounded_mbx_commands(plan):
    commands = [module.container_command(plan, stage, "seed-image", plan.root / stage.value / "cid")
                for stage in (module.Stage.TEST, module.Stage.BINARY)]
    for command in commands:
        assert f"type=bind,src={plan.root / 'target'},dst=/owned-target" in command
        assert "CARGO_TARGET_DIR=/owned-target" in command
        assert "CARGO_NET_OFFLINE=true" in command
        assert command[command.index("timeout") + 3] == "1500"
        assert "/mbx/mbx " in command[-1] and "--offline --locked --release" in command[-1]
    assert "test --lib" in commands[0][-1]
    assert "build --bin craftax_gold" in commands[1][-1]


def test_binary_requires_library_receipt(plan):
    with pytest.raises(FileNotFoundError):
        module.prerequisite(plan, module.Stage.BINARY, "plan")


@pytest.mark.parametrize("field,value", [("state", "failed"), ("exit_code", 124),
    ("cleanup", "unknown"), ("plan_sha256", "other"), ("operation_id", "other")])
def test_failed_or_different_seed_cannot_authorize_tests(plan, field, value):
    seed = receipt(plan, module.Stage.SEED)
    path = plan.root / "seed/receipt.json"
    payload = seed.model_dump(mode="json")
    payload[field] = value
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        module.prerequisite(plan, module.Stage.TEST, "plan")


def test_binary_binds_clean_seed_and_exact_library_target(plan):
    receipt(plan, module.Stage.SEED)
    (plan.root / "target/qualified-library").write_bytes(b"qualified")
    receipt(plan, module.Stage.TEST, previous_sha256=module.digest(plan.root / "seed/receipt.json"),
        target_sha256=module.closed_files(plan.root / "target"))
    assert module.prerequisite(plan, module.Stage.BINARY, "plan").stage == module.Stage.TEST
    (plan.root / "target/qualified-library").write_bytes(b"changed")
    with pytest.raises(ValueError, match="library target changed"):
        module.prerequisite(plan, module.Stage.BINARY, "plan")


def test_seed_receipt_change_invalidates_library_chain(plan):
    receipt(plan, module.Stage.SEED)
    receipt(plan, module.Stage.TEST, previous_sha256="stale", target_sha256=module.closed_files(plan.root / "target"))
    with pytest.raises(ValueError, match="seed chain changed"):
        module.prerequisite(plan, module.Stage.BINARY, "plan")


def test_target_symlink_refuses(plan):
    (plan.root / "target/link").symlink_to(plan.source)
    with pytest.raises(ValueError, match="symlink"):
        module.closed_files(plan.root / "target")


def test_no_runtime_before_cleanup(plan):
    value = module.Receipt(operation_id=plan.operation_id, stage=module.Stage.BINARY,
        state=module.State.PASSED, plan_sha256="plan", binary_sha256="a" * 64, cleanup="unknown")
    with pytest.raises(ValueError, match="clean qualified"):
        module.assemble_runtime(plan, value)
    assert not (plan.root / "runtime").exists()


def test_wrong_architecture_never_becomes_qualified(plan):
    binary = plan.root / "target/release/craftax_gold"
    binary.parent.mkdir()
    binary.write_bytes(b"\x7fELF\x02\x01" + b"\0" * 12 + (183).to_bytes(2, "little"))
    binary.chmod(0o755)
    value = module.Receipt(operation_id=plan.operation_id, stage=module.Stage.BINARY,
        state=module.State.INTENT, plan_sha256="plan")
    with pytest.raises(ValueError, match="AMD64 ELF"):
        module.qualify_binary(plan, value)
    assert not (plan.root / "runtime").exists()


def test_bound_cannot_be_increased(plan):
    altered = plan.model_copy(update={"stage_seconds": 1501})
    with pytest.raises(ValueError, match="bound mismatch"):
        module.validate_inputs(altered)


def test_stale_binary_refuses_before_guarded_work(plan, monkeypatch):
    receipt(plan, module.Stage.SEED)
    binary = plan.root / "target/release/craftax_gold"
    binary.parent.mkdir()
    binary.write_bytes(b"stale")
    receipt(plan, module.Stage.TEST, previous_sha256=module.digest(plan.root / "seed/receipt.json"),
        target_sha256=module.closed_files(plan.root / "target"))
    path = plan.root / "plan.json"
    module.save(path, plan)
    # Retain the actual plan hash on both predecessors.
    for stage in (module.Stage.SEED, module.Stage.TEST):
        receipt_path = plan.root / stage.value / "receipt.json"
        value = module.Receipt.model_validate_json(receipt_path.read_text())
        update = {"plan_sha256": module.digest(path)}
        if stage == module.Stage.TEST:
            update["previous_sha256"] = module.digest(plan.root / "seed/receipt.json")
        module.save(receipt_path, value.model_copy(update=update))
    monkeypatch.setattr(module, "validate_inputs", lambda value: None)
    monkeypatch.setattr(module.subprocess, "check_output", lambda *args, **kwargs: "unix:///owned-test.sock")
    monkeypatch.setattr(module, "image_identity", lambda reference, environment: (reference, module.PLATFORM, None))
    def forbidden(*args, **kwargs):
        pytest.fail("guarded work must not start for a stale binary")
    monkeypatch.setattr(module, "guarded", forbidden)
    with pytest.raises(ValueError, match="stale binary"):
        module.run_stage(path, module.Stage.BINARY)


def test_outer_timeout_terminates_owned_launcher_before_return(plan, monkeypatch):
    import subprocess
    from types import SimpleNamespace
    events = []
    class Child:
        def wait(self, timeout):
            events.append(("wait", timeout))
            if len(events) == 1:
                raise subprocess.TimeoutExpired("owned-launcher", timeout)
            return 143
        def poll(self):
            return None
        def terminate(self):
            events.append(("terminate",))
        def kill(self):
            pytest.fail("cooperative maintained cleanup must not be bypassed")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout='{"allowed": true}'))
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: Child())
    monkeypatch.setattr(module.shutil, "disk_usage", lambda path: SimpleNamespace(free=module.HOST_FLOOR))
    with pytest.raises(subprocess.TimeoutExpired):
        module.guarded(plan, ["unused"], plan.root / "guard.log", {}, timeout=1800)
    assert events == [("wait", 1800), ("terminate",), ("wait", 30)]


@pytest.mark.parametrize("summary", [
    "test result: ok. 0 passed; 0 failed; 0 ignored;",
    "test result: ok. 12 passed; 0 failed; 1 ignored;",
    "test result: FAILED. 11 passed; 1 failed; 0 ignored;",
    "",
])
def test_missing_partial_or_ignored_library_tests_refuse(tmp_path, summary):
    log = tmp_path / "stage.log"
    log.write_text(summary)
    with pytest.raises(ValueError, match="unignored library"):
        module.library_test_count(log)


def test_exact_library_result_is_retained(tmp_path):
    log = tmp_path / "stage.log"
    log.write_text("test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.07s\n")
    assert module.library_test_count(log) == 12


def test_seed_rejects_arm_before_admission(plan, monkeypatch):
    path = plan.root / 'plan.json'
    module.save(path, plan)
    monkeypatch.setattr(module, 'validate_inputs', lambda value: None)
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: 'unix:///owned.sock')
    monkeypatch.setattr(module, 'image_identity', lambda *a: ('sha256:' + 'd' * 64, 'linux/arm64', None))
    monkeypatch.setattr(module, 'guarded', lambda *a, **k: pytest.fail('wrong architecture reached admission'))
    monkeypatch.setitem(module.LEGACY, 'cleanup_compiler', lambda *a, **k: {'status': 'independently_absent', 'instance_id': None})
    with pytest.raises(ValueError, match='platform'):
        module.run_stage(path, module.Stage.SEED)


def test_retained_index_bytes_prove_amd64_child(plan):
    module.validate_base_lineage(plan)
    assert 'sha256:' + module.digest(module.BASE_MANIFEST) == module.BASE_IMAGE.split('@')[1]


@pytest.mark.parametrize('field,value', [('base_child', 'rust@sha256:' + '0' * 64),
    ('base_image', 'rust@sha256:' + '0' * 64), ('base_manifest_sha256', '0' * 64)])
def test_wrong_child_or_index_refuses(plan, field, value):
    with pytest.raises(ValueError):
        module.validate_base_lineage(plan.model_copy(update={field: value}))


def test_seed_inspects_pinned_parent(plan, monkeypatch):
    path = plan.root / 'plan.json'
    module.save(path, plan)
    monkeypatch.setattr(module, 'validate_inputs', lambda value: None)
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: 'unix:///owned.sock')
    def inspect(reference, environment):
        assert reference == module.BASE_IMAGE
        raise ValueError('exact child selected')
    monkeypatch.setattr(module, 'image_identity', inspect)
    with pytest.raises(ValueError, match='exact child selected'):
        module.run_stage(path, module.Stage.SEED)


@pytest.mark.parametrize('descriptor', [None, 'sha256:' + '0' * 64])
def test_seed_requires_exact_child_descriptor_before_admission(plan, monkeypatch, descriptor):
    path = plan.root / 'plan.json'
    module.save(path, plan)
    monkeypatch.setattr(module, 'validate_inputs', lambda value: None)
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: 'unix:///owned.sock')
    monkeypatch.setattr(module, 'image_identity', lambda *a: ('sha256:' + 'd' * 64, module.PLATFORM, descriptor))
    monkeypatch.setattr(module, 'guarded', lambda *a, **k: pytest.fail('unproved child reached admission'))
    with pytest.raises(ValueError, match='descriptor'):
        module.run_stage(path, module.Stage.SEED)


def test_image_inspection_explicitly_selects_amd64(monkeypatch):
    def inspect(command, **kwargs):
        assert command == ['docker', 'image', 'inspect', '--platform', 'linux/amd64', module.BASE_IMAGE]
        return json.dumps([{'Id': 'exact', 'Os': 'linux', 'Architecture': 'amd64',
            'Descriptor': {'digest': module.BASE_CHILD.split('@')[1]}}])
    monkeypatch.setattr(module.subprocess, 'check_output', inspect)
    assert module.image_identity(module.BASE_IMAGE, {}) == ('exact', 'linux/amd64', module.BASE_CHILD.split('@')[1])


def test_seed_runs_parent_reference_and_retains_exact_input(plan, monkeypatch):
    path = plan.root / 'plan.json'
    module.save(path, plan)
    monkeypatch.setattr(module, 'validate_inputs', lambda value: None)
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: 'unix:///owned.sock')
    image = 'sha256:' + 'd' * 64
    child = module.BASE_CHILD.split('@')[1]
    monkeypatch.setattr(module, 'image_identity', lambda *a: (image, module.PLATFORM, child))
    def guard(plan, command, *args, **kwargs):
        assert module.BASE_IMAGE in command
        assert module.BASE_CHILD not in command
        assert command[command.index('--platform') + 1] == module.PLATFORM
        assert command[command.index('--pull') + 1] == 'never'
        raise RuntimeError('offline command verified')
    def cleanup(*args, **kwargs):
        assert kwargs['image_id'] == image
        return {'status': 'independently_absent', 'instance_id': None}
    monkeypatch.setattr(module, 'guarded', guard)
    monkeypatch.setitem(module.LEGACY, 'cleanup_compiler', cleanup)
    with pytest.raises(RuntimeError, match='offline command verified'):
        module.run_stage(path, module.Stage.SEED)
    retained = module.Receipt.model_validate_json((plan.root / 'seed/receipt.json').read_text())
    assert retained.input_image_id == image and retained.input_descriptor_digest == child
    assert retained.runtime_descriptor_proof == 'unavailable'
