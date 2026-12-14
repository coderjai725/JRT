# JRT

JRT is a local web control room for robot learning. It records demonstrations from a robot arm, trains a policy, keeps every trained policy as a named skill, and runs that skill back on the robot.

JRT is a thin, auditable layer over [LeRobot](https://github.com/huggingface/lerobot). All learning and robot code runs from that library; JRT adds the workflow, the run record and the safety gates.

![JRT control room](docs/ui-full.png)

## Features

- **Datasets**: create a synthetic demo dataset, download a Hub dataset, list local datasets.
- **Training**: pick policy, steps, batch size and save interval; live loss curve and log; stop button.
- **Skills**: each finished run becomes a skill with its checkpoint path, model type and metrics.
- **Robot**: calibrate, record with a leader arm, teleoperate, run a skill.
- **Environments**: 15 simulation environments for testing a skill before hardware.
- **Code**: write Python in the app and run it with the project environment (disabled by default).
- **Run records**: every run writes `manifest.json` (command, Python, platform, git commit) and `metrics.json` (loss points, status, return code).

## Measured results

Numbers from the reference machine: Windows 11, CPU only, Python 3.12.7, torch 2.15.0+cpu, LeRobot 0.7.2, no robot attached.

| Item | Result |
| --- | --- |
| Test suite | 18 tests passed (`python -m pytest`) |
| Lint | `ruff check jrt tests` clean |
| HTTP API | `/api/state` answered in 0.6 to 0.7 ms (local, 3 calls) |
| Demo dataset | 8 episodes, 320 frames, 10 fps, 96x96 RGB images, 184 KB |
| Training run, ACT, CPU | 200 steps, final loss 3.4610 |
| Short run, ACT, CPU | 2 steps, 37 s, checkpoint and skill saved |
| Catalog | 18 robot types, 20 teleoperator types, 15 environments, 2 serial ports |
| Run records | 7 runs, each with `manifest.json` and `metrics.json` |
| Demo without hardware | dataset, training, checkpoint, skill and code snippet all work |
| Real arm | not verified. No arm on the reference machine, and a security policy blocks the motor driver there |

## Architecture

```
run.py                     entry point
jrt/config.py              environment-driven settings
jrt/core.py                dataset metadata, run manager, command builders
jrt/robot.py               robot and port discovery, skill library, code snippets
jrt/server.py              HTTP API, auth, origin checks, request log
jrt/logging_setup.py       logging configuration
jrt/train_main.py          trainer entry point with the Windows checkpoint-link fix
jrt/static/                single page interface (no build step)
tests/                     unit tests for command builders and the skill library
```

The server uses only the Python standard library. No web framework, no build step.

## Requirements

- Python 3.12 or newer
- LeRobot checkout in `lerobot/` (ignored by git)
- LeRobot installed with extras: `training`, `core_scripts`, and `feetech` for SO-100 / SO-101 arms

## Install

JRT is the app. It does not contain the robot learning engine. The engine is [LeRobot](https://github.com/huggingface/lerobot), and it installs next to JRT. That is why the steps clone LeRobot: one folder for the app you cloned, one folder `lerobot/` for the engine.

```bash
# 1. the engine, from its own public repo (Apache-2.0, about 450 MB)
git clone https://github.com/huggingface/lerobot.git lerobot
cd lerobot
pip install -e ".[training,core_scripts,feetech]"
cd ..
# 2. this app
pip install -e ".[dev]"
```

If you already installed LeRobot another way, set `JRT_LIBRARY` to that folder. JRT imports the installed `lerobot` package, so the folder only needs to exist for reference.

## Run

```bash
python run.py
```

Open <http://127.0.0.1:7860>.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `JRT_HOST` | `127.0.0.1` | Bind address. Keep loopback for safety. |
| `JRT_PORT` | `7860` | HTTP port. |
| `JRT_TOKEN` | empty | When set, every API call needs `Authorization: Bearer <token>` or `X-JRT-Token`. Open the page with `?token=<value>` once. |
| `JRT_ALLOW_SCRIPTS` | `0` | Set to `1` to enable the Python code runner. |
| `JRT_LIBRARY` | `./lerobot` | Path to the LeRobot checkout. |
| `JRT_LOG_LEVEL` | `INFO` | Log level for the server log. |

Example for a lab workstation:

```bash
JRT_TOKEN=$(python -c "import secrets;print(secrets.token_urlsafe(24))") \
JRT_ALLOW_SCRIPTS=1 python run.py
```

## Security model

- The server binds to loopback by default. It is a local tool, not a shared service.
- Optional bearer token protects every API route. `/api/health` and static files stay open.
- Cross-origin POST requests are rejected, so another website cannot start a robot run.
- The code runner is off by default. It runs real Python with your user rights; only enable it on a machine you control.
- Run commands are built from a fixed allow-list of LeRobot scripts. User input never becomes a shell string.

## Workflow: demo without hardware

1. Open **Dataset**, create the demo dataset, wait for `dataset ready` in the log.
2. In **Training** keep ACT, 200 steps, batch 4, save every 200. Start.
3. The skill appears under **Skills**. `/api/code` shows a deploy command and Python load snippet.

## Workflow: real arm


1. Connect the follower and the leader arm. Refresh ports in **USB connect**.
2. Run the two setup commands once (motors, port). Copy them from the page.
3. Calibrate the follower, then the leader.
4. Record 20 or more episodes with the leader arm.
5. Train ACT on the new dataset. A GPU is much faster.
6. Test the skill in a simulation environment.
7. Run the skill on the robot. Keep the power switch in reach.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness, version, enabled features, active run |
| GET | `/api/state` | Environment, datasets, skills, scripts, runs |
| GET | `/api/policies` | Registered policy types |
| GET | `/api/robots` | Robot types, leader types, serial ports, driver errors |
| GET | `/api/envs` | Simulation environments |
| GET | `/api/skills` | Saved skills |
| GET | `/api/code?skill=<id>` | Deploy command and Python snippets |
| GET | `/api/runs` | Run history |
| GET | `/api/runs/<id>` | One run: status, step, loss, log, metrics |
| POST | `/api/datasets/demo` | Create the demo dataset |
| POST | `/api/datasets/inspect` | Download and inspect a Hub dataset |
| POST | `/api/train` | Start training |
| POST | `/api/robot/calibrate` | Calibrate the arm |
| POST | `/api/robot/record` | Record demonstrations |
| POST | `/api/robot/teleoperate` | Move the robot with the leader arm |
| POST | `/api/robot/run` | Run a skill on the robot |
| POST | `/api/eval` | Test a skill in a simulation environment |
| POST | `/api/scripts/run` | Save and run a Python script (opt-in) |
| POST | `/api/runs/<id>/stop` | Stop a run |
| POST | `/api/skills/rename` | Rename a skill |
| POST | `/api/skills/delete` | Remove a skill from the list (files stay) |

Errors return `{"ok": false, "error": "..."}` with status 400, 401, 403, 404, 409 or 500.

## Tests and lint

```bash
python -m pytest
ruff check jrt tests
```

CI runs both on Python 3.12 (see `.github/workflows/ci.yml`).

## Data and artifacts

| Path | Content | In git |
| --- | --- | --- |
| `datasets/` | Recorded and downloaded datasets | no |
| `runs/` | Logs, configs, checkpoints, manifests, metrics | no |
| `scripts/` | Python scripts written in the app | no |
| `skills.json` | Skill library | no |
| `lerobot/` | Training library checkout | no |

## Known limitations

- One run at a time. There is no job queue for parallel training.
- No user accounts. Use `JRT_TOKEN` and a private network if more than one person uses it.
- Robot control is not tested in CI. It needs real hardware; CI covers command building and validation only.
- Environment tests need the matching extra, for example `pip install -e "lerobot[pusht]"`.
- On Windows the trainer links `checkpoints/last` with a symlink, which needs Developer Mode or an admin shell. JRT starts the trainer through `jrt/train_main.py` and falls back to a directory junction.
- If a security policy blocks the motor driver (`rustypot`), robot routes fail with the driver error. Install only `[training,core_scripts]` on such a machine.

## License

MIT. LeRobot is Apache-2.0 and is used as a dependency; JRT does not redistribute it.
