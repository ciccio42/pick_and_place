# Take-home test: pick and place

The task and the rules are in the document you received (part 2). This is the kit that goes with it.

```
env/            the simulated cell, cameras included (do not modify)
scenes/         ten example scenes of each level
requirements.txt
```

Write `solution.py` next to this file, with a function `run(sim)`:

```python
from env import Sim, load_scenes
import solution

sim = Sim(load_scenes(1)[0])      # the first scene of level 1
solution.run(sim)
```

The images are rendered off screen through EGL, as in the check of part 1. To open a MuJoCo window in the same program,
start it with `MUJOCO_GL=glfw`.

AI tools: you may use any of them, as much as you like.

The arm's model comes from MuJoCo Menagerie (`env/assets/agilex_piper`, MIT licence, with a single visual mesh per
link). The dynamics and the depth noise are those of this test, not of the real products.


# Solution
Before running follow the [Installation Instruction](docs/installation.md)

## Running the example scenes

`main.py` runs `solution.run(sim)` on every example scene of the chosen levels, one after the other. Run it from this
folder, with the virtual environment active:

```bash
source .venv/bin/activate
python main.py                       # all levels, no window
python main.py --levels 1            # only level 1
python main.py --levels 1 2          # levels 1 and 2
```

| Option | Default | What it does |
|---|---|---|
| `--levels N [N ...]` | `1 2 3` | levels to run |
| `--render offline\|online` | `offline` | `offline`: no window, camera images rendered off screen with EGL. `online`: opens the MuJoCo viewer on each scene, which follows the simulation (needs a display) |
| `--cameras [head] [wrist]` | none | with `--render online`: draws the cameras' colour images in the viewer, bottom-left. `--cameras` alone: both; `--cameras wrist`: only the wrist's. Each image slows the window down |
| `--speed X` | `1.0` | with `--render online`: simulated seconds per real second, e.g. `2` for twice real time, `0` for as fast as possible |
| `--save-images DIR` | none | saves the camera images the solution uses in `DIR/<scene id>/`: `head_0_color.png` / `head_0_depth.png` (head camera at the localization, depth aligned to colour), `head_blobs_color.png` (bin in blue, objects in magenta), `wrist_<n>_color.png` / `wrist_<n>_depth.png` (every wrist camera reading). Saving does not change what the solution sees |
| `--step` | off | debug: waits for Enter in the terminal before every motion of the arm and of the gripper; type `c` and Enter to continue without pauses. Simulated time does not advance while waiting. Best with `--render online` |

Examples:

```bash
python main.py --levels 1 --render online             # watch level 1 in real time
python main.py --levels 1 --render online --speed 0   # watch it as fast as possible
python main.py --levels 1 --save-images tmp/images    # also save the camera images (tmp/ is not committed)
python main.py --levels 1 --render online --cameras "head"
python main.py --levels 1 --render online --step      # one motion per Enter
```

`main.py` sets `MUJOCO_GL` itself (`egl` offline, `glfw` online) before importing `env`, so it does not need to be
set by hand. A new viewer window opens for every scene, because every scene is a different MuJoCo model; when a
scene ends its window closes and the next one opens.