import argparse
import os
import time
from utils.utils import *


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], help="levels to run (1, 2, 3)")
    parser.add_argument("--render", choices=["offline", "online"], default="offline",
                        help="offline: no window, images through EGL; online: open the MuJoCo viewer")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="online only: simulated seconds per real second (0 = as fast as possible)")
    return parser.parse_args()





def main():
    args = parse_args()
    # env/__init__.py sets MUJOCO_GL=egl only if it is not set yet: a window needs GLFW, so set it before the import.
    os.environ["MUJOCO_GL"] = "glfw" if args.render == "online" else "egl"

    import solution
    from env import OutOfTime, Sim, load_scenes

    for level in args.levels:
        scene_level = load_scenes(level)[0]
        print(f"Running scene_level {scene_level['id']} (level {level}) with render={args.render} and speed={args.speed}")
        sim = Sim(scene_level)
        viewer = attach_viewer(sim, args.speed) if args.render == "online" else None
        try:
            solution.run(sim)
            
            # close the viewer before the simulation is deleted
            if viewer is not None:
                close_viewer(viewer)
            # clean up the simulation to avoid memory leaks
            del sim
            
        except OutOfTime:
            print(f"{scene_level['id']}: out of time")
            


if __name__ == "__main__":
    main()
