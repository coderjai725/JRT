# JRT

A web control room for a real robot arm. Record demonstrations, train a policy, then run that trained skill on the robot. All from the browser.

JRT does not re-implement robot learning. It drives the real training library and the real dataset format:

- records real datasets from the robot and the leader arm,
- starts real training runs and reads their logs,
- saves every finished policy as a named skill you can run again,
- shows the exact command and Python code for each skill.

## What you can do

- **See the environment**: library version, torch version, GPU or CPU, training packages, serial ports.
- **Make a demo dataset** without a robot: a 2D arm moves a red dot to a green target.
- **Download a dataset** from the Hugging Face Hub.
- **Calibrate** the arm and the leader arm.
- **Record demonstrations**: robot moves by the leader arm, JRT saves video, state and actions.
- **Train** a policy with steps, batch size and save frequency. Live loss chart, live log, stop button.
- **USB setup**: port list, the two motor setup commands, and a teleoperate button to move the arm by hand.
- **Run a skill on the robot**: pick a saved skill, set the seconds, press run.
- **Environments**: list of 15 simulation environments, and a test run of a skill inside one.
- **Code**: write Python in the app, save it to `scripts/` and run it with the project environment. Output streams to the live log.
- **Language**: switch the interface between English and Hinglish.
- **Skills memory**: every finished training run becomes a skill in `skills.json`, with its policy folder.
- **Code**: each skill shows a ready command, a Python load snippet and a dataset snippet.

## Requirements

- Python 3.12 or newer
- The training library (LeRobot, Apache-2.0) in `lerobot/` next to `run.py`, installed with extras
- For a real SO-101: two arms (follower and leader), two USB cables, a camera (optional but recommended)

## Setup

```bash
git clone https://github.com/huggingface/lerobot.git lerobot
cd lerobot
pip install -e ".[training,core_scripts,feetech]"
cd ..
```

| Extra | Gives you |
| --- | --- |
| `training` | `accelerate`, `trackio`, the trainer |
| `core_scripts` | `pyserial`, `pynput`, `rerun`, record and calibrate scripts |
| `feetech` | motor driver for SO-100 / SO-101 arms |

Use another folder name for the library? Set `JRT_LIBRARY` to its path.

## Run

```bash
python run.py
```

Open <http://127.0.0.1:7860>.

Set `JRT_PORT` or `JRT_HOST` if you need another address.

## First run, no robot (CPU)

1. Click **Create demo dataset**. Wait for "dataset ready" in the live log.
2. Keep policy **ACT**. Use 200 steps, batch 4, save every 200.
3. Click **Start training**.

The loss drops a lot. Output goes to `runs/<run-id>/output/checkpoints/`. The skill appears in the Skills card.

## Real robot: full path

1. **Plug in both arms.** Follower (robot) and leader (teleop). Two USB ports show up.
2. **Set the ports.** JRT lists them in the port field. Put the follower port in `Port` and the leader port in `Leader port`.
3. **Calibrate.** Run calibrate twice: once with `Robot type` = follower, once with the leader type. Move each joint by hand when asked. The first run writes the calibration files.
4. **Record.** Set dataset name (`your-name/pick-cup`), the task text, episodes and seconds. Press **Start recording**. The leader arm moves the follower; JRT stores video and joint data.
5. **Train.** The new dataset appears in the dataset list. Pick it, pick ACT, set 5000 steps or more, and start. A GPU makes this much faster.
6. **Run the skill.** The finished run appears in Skills. Pick it, set the robot port, press **Run on robot**. The arm now moves by itself.

Safety: the arm moves on its own in step 6. Keep the power switch in reach and the workspace clear.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/state` | Environment, datasets, skills, runs, active run (with log and loss points) |
| GET | `/api/policies` | Policy types registered by the library |
| GET | `/api/robots` | Robot types, leader types, serial ports, driver errors |
| GET | `/api/skills` | Saved skills |
| GET | `/api/envs` | Simulation environments |
| GET | `/api/scripts` | Saved Python scripts |
| GET | `/api/code?skill=<id>` | Deploy command and Python code for a skill |
| GET | `/api/datasets` | Local datasets |
| GET | `/api/runs` | Run history |
| GET | `/api/runs/<id>` | One run: status, step, loss, log, metrics |
| POST | `/api/datasets/demo` | Create the demo dataset |
| POST | `/api/datasets/inspect` | Download and inspect a Hub dataset |
| POST | `/api/train` | Start training |
| POST | `/api/robot/calibrate` | Calibrate the arm |
| POST | `/api/robot/record` | Record demonstrations |
| POST | `/api/robot/run` | Run a skill on the robot |
| POST | `/api/robot/teleoperate` | Move the robot with the leader arm |
| POST | `/api/eval` | Test a skill in a simulation environment |
| POST | `/api/scripts/run` | Save and run a Python script |
| POST | `/api/runs/<id>/stop` | Stop a run |
| POST | `/api/skills/rename` | Rename a skill |
| POST | `/api/skills/delete` | Remove a skill from the list (files stay) |

## Layout

```
run.py                 start the server
jrt/core.py            datasets, policy list, run manager, robot commands
jrt/robot.py           robot and port discovery, skill memory, code snippets
jrt/server.py          HTTP API (stdlib only)
jrt/train_main.py      trainer entry point with the Windows link fix
jrt/static/            single page UI
datasets/              local datasets (git ignored)
runs/                  logs, configs, checkpoints (git ignored)
skills.json            skill memory (git ignored)
scripts/               your Python scripts (git ignored)
lerobot/               training library (git ignored)
```

## Notes

- One run at a time, so a CPU and the robot are not driven twice at once.
- The server binds to `127.0.0.1` only. It is a local tool, not a public service.
- A run is marked `stopped` after a server restart, because its process is gone.
- Calibration and recording print prompts in the live log. Look there when a step seems stuck.
- Windows: the trainer links `checkpoints/last` with a symlink, which needs Developer Mode or an admin shell. JRT starts the trainer through `jrt/train_main.py`, which falls back to a directory junction (`mklink /J`).
- If the motor driver cannot load, the Robot card shows the driver error. Common causes: the `feetech` extra is not installed, or a company policy blocks the driver file.
- On a machine where the driver file is blocked, install `pip install -e ".[training,core_scripts]"` only. The `feetech` extra then breaks training too, because the trainer imports the robot modules.

All training and robot code runs from the library in `lerobot/`. JRT adds the web layer, the dataset builder, the skill memory and the run history.
