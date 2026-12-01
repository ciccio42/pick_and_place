"""Runs solution.run(sim) on the example scenes, optionally in the MuJoCo viewer.

    python main.py --levels 1 2 --scenes 0 3 --render online --cameras --verbose
"""
from __future__ import annotations

import argparse
import logging
import os

logger = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    """Command-line options (see README.md)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3], help="levels to run")
    parser.add_argument("--scenes", type=int, nargs="+", default=None,
                        help="indices of the scenes to run in each level (default: all ten)")
    parser.add_argument("--render", choices=["offline", "online"], default="offline",
                        help="offline: no window, images through EGL; online: open the MuJoCo viewer")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="online only: simulated seconds per real second (0 = as fast as possible)")
    parser.add_argument("--cameras", nargs="*", default=None, choices=["head", "wrist"],
                        help="online only: draw the cameras' colour images in the viewer, bottom-left. "
                             "--cameras alone: both (head, wrist); --cameras wrist: only that one; without the flag: "
                             "none (each image slows the window down)")
    parser.add_argument("--save-images", metavar="DIR", default=None,
                        help="save the camera images with detections in DIR/<scene id>/")
    parser.add_argument("--step", action="store_true",
                        help="debug: wait for Enter before every motion of the arm and of the gripper "
                             "(type c and Enter to continue without pauses)")
    parser.add_argument("--verbose", action="store_true", help="log every motion and measurement (DEBUG level)")
    args = parser.parse_args()
    # --cameras alone gives [] -> both cameras; no --cameras gives None -> none
    args.cameras = [] if args.cameras is None else (args.cameras or ["head", "wrist"])
    return args


def main() -> None:
    """Runs the selected scenes one after the other, each in a new simulation."""
    args = parse_args()
    # the solution's loggers at INFO (DEBUG with --verbose); the external libraries' only from WARNING
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    for name in ("main", "solution", "control", "perception"):
        logging.getLogger(name).setLevel(logging.DEBUG if args.verbose else logging.INFO)
    # env/__init__.py sets MUJOCO_GL=egl only if it is not set yet: a window needs GLFW, so it is set before env and
    # the modules that import it are imported
    os.environ["MUJOCO_GL"] = "glfw" if args.render == "online" else "egl"
    import solution
    from control.arm_controller import ArmController
    from control.controllers import Controller
    from env import Sim, load_scenes
    from visualization.viewer import attach_viewer, close_viewer

    ArmController.STEP_BY_STEP = args.step
    for level in args.levels:
        scenes = load_scenes(level)
        for index in args.scenes if args.scenes is not None else range(len(scenes)):
            scene = scenes[index]
            logger.info(f"scene {scene['id']} (level {level})")
            sim = Sim(scene)
            # the controller that solution.run creates saves its camera images here (None: nothing saved)
            Controller.DEBUG_DIR = None if args.save_images is None else os.path.join(args.save_images, scene["id"])
            viewer = attach_viewer(sim, args.speed, cameras=args.cameras) if args.render == "online" else None
            try:
                solution.run(sim)
            finally:
                # also after an error: close the viewer before the simulation, then free the cameras' renderers
                if viewer is not None:
                    close_viewer(viewer)
                sim.close()


if __name__ == "__main__":
    main()
