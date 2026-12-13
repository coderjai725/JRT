from pathlib import Path

import pytest

from jrt import robot


@pytest.fixture()
def skills_file(tmp_path, monkeypatch):
    path = tmp_path / "skills.json"
    monkeypatch.setattr(robot, "SKILLS_FILE", path)
    return path


def make_skill(name="ACT - demo", path="/tmp/model"):
    return robot.add_skill({"name": name, "path": path, "policy": "act", "repo_id": "demo", "steps": 10, "loss": 0.5})


def test_add_list_and_dedupe(skills_file):
    first = make_skill()
    second = make_skill()
    assert first["id"] == second["id"]
    assert len(robot.list_skills()) == 1
    assert skills_file.is_file()


def test_rename(skills_file):
    skill = make_skill()
    renamed = robot.rename_skill(skill["id"], "  Pick   cup ")
    assert renamed["name"] == "Pick cup"
    with pytest.raises(ValueError):
        robot.rename_skill(skill["id"], "  ")
    with pytest.raises(ValueError):
        robot.rename_skill("missing", "x")


def test_delete(skills_file):
    skill = make_skill()
    robot.delete_skill(skill["id"])
    assert robot.list_skills() == []


def test_code_snippet_uses_forward_slashes(skills_file):
    skill = make_skill(path="C:\\runs\\run-1\\checkpoints\\000010\\pretrained_model")
    code = robot.code_snippet(skill, dataset_root="C:\\datasets\\demo")
    assert "C:/runs/run-1" in code["load"]
    assert "\\" not in code["deploy"].split("--policy.path=")[1].split(" \\")[0]
    assert "lerobot-rollout" in code["deploy"]
    assert "LeRobotDataset" in code["data"]


def test_snippet_without_skill_has_placeholders():
    code = robot.code_snippet(None)
    assert "<run-id>" in code["deploy"]
    assert "make_policy" in code["load"]


def test_skill_exists_flag(skills_file, tmp_path):
    real = tmp_path / "model"
    real.mkdir()
    robot.add_skill({"name": "real", "path": str(real)})
    robot.add_skill({"name": "gone", "path": str(tmp_path / "gone")})
    flags = {skill["name"]: skill["exists"] for skill in robot.list_skills()}
    assert flags == {"real": True, "gone": False}


def test_serial_ports_is_a_list():
    ports = robot.serial_ports()
    assert isinstance(ports, list)
    for port in ports:
        assert Path(port["device"]).name == port["device"]
