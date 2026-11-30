from env import Sim
import time
def run(env: Sim = None):
    
    if env is None:
        raise ValueError("Please provide a valid Sim environment.")
    
    # Perform 10 steps in the simulation
    for _ in range(10):
        env.step() 
        time.sleep(0.1) 