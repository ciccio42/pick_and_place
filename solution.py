from env import Sim
import time
from controller import Controller
import os
from PIL import Image

def run(env: Sim = None):
    
    if env is None:
        raise ValueError("Please provide a valid Sim environment.")
    
    # Initialize the controller
    controller = Controller(env)
    
    # Main loop
    while True:
        try:
            # Step the controller (which in turn steps the simulation)
            controller.step()
            
        except Exception as e:
            print(f"An error occurred: {e}")
            break