# JRT

A web control room for robot learning. Train a robot policy from your browser, with no command line.

JRT does not re-implement robot learning. It drives the real training library and the real dataset format:

- writes real dataset folders that the trainer can read,
- starts real training runs and reads their logs,
- saves checkpoints you can use on a robot.

## What you can do

- **See the environment**: library version, torch version, GPU or CPU, training packages.
- **Make a demo dataset** without a robot: a 2D arm moves a red dot to a green target. 8 episodes, 320 frames, 96x96 images.
- **Download a dataset** from the Hugging Face Hub, for example `your-name/my-task`.
- **Pick a policy**: ACT, Diffusion, VQ-BeT, SmolVLA, Pi0 and every other policy type that your installed version registers.
- **Train** with steps, batch size and save frequency. Live loss chart, live log, stop button.
- **Keep history**: every run gets a folder in `runs/` with the log, config and checkpoints.

## Requirements

- Python 3.12 or newer
- The training library (LeRobot, Apache-2.0) in `lerobot/` next to `run.py`
- The library installed with its training extras

## Setup

```bash
git clone https://github.com/huggingface/lerobot.git lerobot
cd lerobot
pip install -e ".[training]"
cd ..
```

The `[dataset]` extra is enough to read datasets. `[training]` adds `accelerate` and `trackio`, which the trainer needs.

Use another folder name for the library? Set `JRT_LIBRARY` to its path.

## Run

```bash
python run.py
```

Open <http://127.0.0.1:7860>.

Set `JRT_PORT` or `JRT_HOST` if you need another address.

## First run on a CPU (no robot)

1. Click **Create demo dataset**. Wait for "dataset ready" in the live log.
2. Keep policy **ACT**. Use 200 steps, batch 4, save every 200.
3. Click **Start training**.

The loss drops a lot on this demo. Output goes to `runs/<run-id>/output/checkpoints/`.

A CPU run of 200 steps takes a few minutes. A GPU is much faster. Big VLA models such as Pi0 or GR00T need a GPU.

## Train on your own robot data

Record first with the library recorder, for example:

```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=COM5 \
  --teleop.type=so101_leader \
  --teleop.port=COM4 \
  --dataset.repo_id=your-name/my-task \
  --dataset.num_episodes=20
```

The dataset lands in `~/.cache/huggingface/lerobot/your-name/my-task`. Reload the page and JRT lists it. Pick it, pick ACT, and train.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/state` | Environment, datasets, runs, active run (with log and loss points) |
| GET | `/api/policies` | Policy types registered by the library |
| GET | `/api/datasets` | Local datasets |
| GET | `/api/runs` | Run history |
| GET | `/api/runs/<id>` | One run: status, step, loss, log, metrics |
| POST | `/api/datasets/demo` | Create the demo dataset |
| POST | `/api/datasets/inspect` | Download and inspect a Hub dataset |
| POST | `/api/train` | Start training |
| POST | `/api/runs/<id>/stop` | Stop a run |

## Layout

```
run.py                 start the server
jrt/core.py            datasets, policy list, run manager
jrt/server.py          HTTP API (stdlib only)
jrt/train_main.py      trainer entry point with the Windows link fix
jrt/static/            single page UI
datasets/              local datasets (git ignored)
runs/                  logs, configs, checkpoints (git ignored)
lerobot/               training library (git ignored)
```

## Notes

- Only one run at a time, so a CPU is not overloaded.
- The server binds to `127.0.0.1` only. It is a local tool, not a public service.
- A run is marked `stopped` after a server restart, because its process is gone.
- Windows: the trainer links `checkpoints/last` with a symlink, which needs Developer Mode or an admin shell. JRT starts the trainer through `jrt/train_main.py`, which falls back to a directory junction (`mklink /J`). A plain `lerobot-train` can stop with `WinError 1314` after the last step.

All training code runs from the library in `lerobot/`. JRT adds the web layer, the dataset builder and the run history.
