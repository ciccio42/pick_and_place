from env import OutOfTime, Sim
import time
from controller import StaticController, BeltController
import os
from PIL import Image
import mujoco

def run(env: Sim | None = None) -> None:

    if env is None:
        raise ValueError("Please provide a valid Sim environment.")

    # check if the env has a belt object
    has_belt = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "belt") >= 0
    controller = BeltController(env) if has_belt else StaticController(env)
    
    # Main loop: until nothing is left to do or the scene's time is over
    try:
        while controller.step():
            pass
    except OutOfTime:
        print("out of time")
