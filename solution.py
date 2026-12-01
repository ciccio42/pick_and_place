"""Entry point of the solution: run(sim) picks the objects of a scene and places them into the container."""
from __future__ import annotations

import logging
import os
import sys

import mujoco

# the solution's packages (control/, perception/) sit next to this file: importable also when solution.py is loaded
# from another working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from control.controllers import ConveyorController, StaticController
from env import OutOfTime, Sim

logger = logging.getLogger(__name__)


def run(sim: Sim) -> None:
    """Runs the scene in `sim` until every object has been handled or its simulated time is over.

    Static scenes (levels 1 and 2: the objects stand on the table) use the StaticController; a scene with a conveyor
    belt (level 3: a body named "belt" in the model, i.e. the cell's structure, not the objects' positions) uses the
    ConveyorController. Each controller step advances the simulation (sim.step) until it returns False."""
    has_conveyor = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "belt") >= 0
    controller = ConveyorController(sim) if has_conveyor else StaticController(sim)
    try:
        while controller.step():
            pass
    except OutOfTime:
        logger.warning("the scene's time is over")
