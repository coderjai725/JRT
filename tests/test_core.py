import json
from pathlib import Path

import pytest

from jrt import core


@pytest.fixture()
def manager(monkeypatch, tmp_path):
    m = core.RunManager()
    monkeypatch.setattr(m, "_spawn", lambda run, cmd, on_done=None: run)
    return m


def base_train(**overrides):
    payload = {
        "dataset": {"repo_id": "local/demo", "root": str(Path("datasets/demo"))},
        "policy": "act",
        "device": "cpu",
        "steps": 10,
        "batch_size": 2,
        "save_freq": 10,
    }
    payload.update(overrides)
    return payload


def test_training_command_contains_real_flags(manager, tmp_path, monkeypatch):
    root = tmp_path / "demo"
    root.mkdir()
    run = manager.start_training(base_train(dataset={"repo_id": "local/demo", "root": str(root)}))
    cmd = run.meta["cmd"]
    assert "-m" in cmd and "jrt.train_main" in cmd
    assert "--policy.type=act" in cmd
    assert "--policy.device=cpu" in cmd
    assert "--policy.push_to_hub=false" in cmd
    assert f"--dataset.root={root}" in cmd
    assert "--trackio.enable=false" in cmd
    assert run.kind == "train"


def test_training_needs_a_dataset(manager):
    with pytest.raises(ValueError):
        manager.start_training({"dataset": {"repo_id": ""}, "policy": "act"})


def test_training_rejects_missing_folder(manager):
    with pytest.raises(ValueError, match="not found"):
        manager.start_training(base_train(dataset={"repo_id": "local/demo", "root": "datasets/does-not-exist"}))


def robot_cfg(**overrides):
    payload = {"robot_type": "so101_follower", "port": "COM9", "robot_id": "arm1"}
    payload.update(overrides)
    return payload


def test_calibrate_command(manager):
    run = manager.start_calibrate(robot_cfg())
    cmd = run.meta["cmd"]
    assert "lerobot.scripts.lerobot_calibrate" in cmd
    assert "--robot.type=so101_follower" in cmd
    assert "--robot.port=COM9" in cmd
    assert "--robot.id=arm1" in cmd


def test_robot_command_needs_port(manager):
    with pytest.raises(ValueError, match="serial port"):
        manager.start_calibrate(robot_cfg(port=""))


def test_record_requires_leader_and_name(manager, tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATASETS_DIR", tmp_path)
    with pytest.raises(ValueError):
        manager.start_record(robot_cfg(repo_id="user/pick", task="pick cup"))
    with pytest.raises(ValueError):
        manager.start_record(robot_cfg(repo_id="pick", task="pick cup", teleop_type="so101_leader", teleop_port="COM8"))
    run = manager.start_record(
        robot_cfg(
            repo_id="user/pick",
            task="pick cup",
            teleop_type="so101_leader",
            teleop_port="COM8",
            record_episodes=3,
        )
    )
    cmd = run.meta["cmd"]
    assert "--dataset.repo_id=user/pick" in cmd
    assert "--dataset.single_task=pick cup" in cmd
    assert "--dataset.num_episodes=3" in cmd
    assert "--dataset.push_to_hub=false" in cmd


def test_rollout_requires_existing_policy(manager, tmp_path):
    with pytest.raises(ValueError, match="Pick a trained skill"):
        manager.start_rollout(robot_cfg(policy_path=""))
    with pytest.raises(ValueError, match="not found"):
        manager.start_rollout(robot_cfg(policy_path=str(tmp_path / "missing")))
    policy = tmp_path / "pretrained_model"
    policy.mkdir()
    run = manager.start_rollout(robot_cfg(policy_path=str(policy), duration=30))
    assert "--policy.path=" + str(policy) in run.meta["cmd"]
    assert "--duration=30.0" in run.meta["cmd"]


def test_eval_command(manager, tmp_path):
    policy = tmp_path / "model"
    policy.mkdir()
    run = manager.start_eval({"policy_path": str(policy), "env_type": "pusht", "eval_episodes": 2})
    cmd = run.meta["cmd"]
    assert "--env.type=pusht" in cmd
    assert "--eval.n_episodes=2" in cmd


def test_script_runner_writes_file(manager, tmp_path, monkeypatch):
    monkeypatch.setattr(core, "SCRIPTS_DIR", tmp_path)
    run = manager.start_script("hello world", "print('hi')\n")
    path = Path(run.meta["path"])
    assert path.name == "hello_world.py"
    assert path.read_text(encoding="utf-8") == "print('hi')\n"
    with pytest.raises(ValueError):
        manager.start_script("empty", "   ")


def test_dataset_info_parses_metadata(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(
        json.dumps(
            {
                "repo_id": "user/demo",
                "fps": 30,
                "total_episodes": 2,
                "total_frames": 120,
                "robot_type": "so101_follower",
                "features": {"observation.images.top": {}, "action": {}},
            }
        ),
        encoding="utf-8",
    )
    info = core._dataset_info(tmp_path)
    assert info["repo_id"] == "user/demo"
    assert info["episodes"] == 2
    assert info["frames"] == 120
    assert info["cameras"] == ["observation.images.top"]


def test_environments_use_valid_names():
    names = {env["type"] for env in core.environments()}
    assert "pusht" in names
    assert "push_t" not in names
    assert len(core.environments()) == 15
