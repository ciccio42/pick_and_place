from env import OutOfTime, Sim
import time
from controller import Controller
import os
from PIL import Image

def run(env: Sim | None = None) -> None:

    if env is None:
        raise ValueError("Please provide a valid Sim environment.")

    # Initialize the controller
    controller = Controller(env)

    # Main loop: one object per step, until none is left or the scene's time is over
    try:
        while controller.step():
            pass
    except OutOfTime:
        print("out of time")
