from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from utils.perception import HeadPerception, WristPerception
from utils.arm_controller import ArmController
from utils.kinematics import Kinematics
from utils.kinematics_utils import down_rotation
from env.sim import MIN_RANGE

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim


class Controller():
    """Base controller: the parts shared by every level. Perception (head camera for the bin and the objects,
    wrist camera for the grasp point), the arm, and the second half of a pick and place: lifting the held object
    (_lift) and putting it into the bin (_place, with _release_point and _release_height). A subclass implements
    step(): StaticController for objects standing on the table (levels 1, 2), BeltController for objects moving
    on the conveyor (level 3)."""
    BIN_FLOOR = 0.005               # m, the bin's floor above the table (env/world.py: WALL)
    RELEASE_DROP = 0.015            # m, held object's bottom above the bin's floor when released (a small drop)
    BIN_WALL = 0.005                # m, the bin's walls (env/world.py: WALL): its inner side is the footprint's - 2 walls
    RIM_CLEARANCE = 0.01            # m, the gripper's body stays at least this far above the bin's rim
    RELEASE_BELOW_RIM = 0.015       # m, at most this far below the rim is the object's bottom when released: in a deep
                                    # bin (level 2) it is released high and drops; a low tray (level 1) is not affected
    WALL_CLEARANCE = 0.01           # m, the open fingers stay at least this far from the bin's inner walls
    WALL_BAND = 0.02                # m, what is in the bin is measured this far inside its inner walls (_measure_bin)
    UNDER_OBJECT = 0.045            # m: what is in the bin this close to the release point is under the held object
                                    # (an object's radius, up to ~35 mm, + 10 mm)
    MAX_OBJECT_HEIGHT = 0.17        # m, the tallest objects (bottles) of the example scenes
    LIFT_CLEARANCE = 0.02           # m, lifted object's bottom above the tallest objects
    DEBUG_DIR: str | None = None    # debug: where to save the camera images when no debug_dir is passed (main.py)
    

    def __init__(self, sim: Sim, debug_dir: str | None = None) -> None:
        """debug_dir: if given, the camera images the perception uses are saved there; None (default): DEBUG_DIR,
        which main.py sets with --save-images; if that is None too, nothing is saved."""
        debug_dir = debug_dir if debug_dir is not None else self.DEBUG_DIR
        self.sim = sim
        self.step_count = 0
        self.debug_dir = debug_dir
        self.done = False
        self.placed_xy: list[np.ndarray] = []      # where the objects have been released, to keep them apart
        self.bin_points = None                      # what is in the bin, measured by the head camera before a place

        # perception: the head camera for the objects and the bin, the wrist camera for the grasp point
        self.head_perception = HeadPerception(sim, 
                                              debug_dir=debug_dir)
        self.wrist_perception = WristPerception(sim, 
                                                debug_dir=debug_dir)
        self.controller = ArmController(sim, 
                                        Kinematics(sim.model))

    def localize(self) -> tuple[dict | None, list[dict]]:
        """Finds the bin and the objects in the head camera's images. Returns (bin blob, list of object blobs);
        each blob's "xyz" is its position in the base frame (see HeadPerception.localize_objects)."""
        result = self.head_perception.localize_objects()
        b = result["bin"]
        print(f"bin at {None if b is None else b['xyz'].round(3)};\n {len(result['objects'])} objects:")
        for o in result["objects"]:
            seen = "depth only" if o.get("source") == "depth" else f"hue {o['hue']:.2f}"
            print(f"   at {None if o['xyz'] is None else o['xyz'].round(3)}, {seen}, {o['area']} px")
        return result["bin"], result["objects"]

    def step(self) -> bool:
        """One control step; returns False when there is nothing left to do. Implemented by the subclasses."""
        raise NotImplementedError

    def _release_point(self) -> np.ndarray:
        """Where to release the next object: a 3 x 3 grid of points inside the bin's footprint (the rectangle the bin
        covers seen from above, close enough to the centre that the open fingers stay WALL_CLEARANCE from the inner
        walls: half the inner side - FINGER_HALF_SPAN - WALL_CLEARANCE; about 78 mm for the level 1 tray, about
        20-25 mm for the narrow box of level 2), and of these the one farthest from the objects
        already released... precisely: the point where what is already in the bin under the object is lowest (the
        centre when the bin is empty); between points equally low (to the cm), the farthest from the objects already
        released. Objects released apart do not land on each other, and the fingers going down do
        not touch them. If the bin is only partly visible, the footprint is the visible part, and the points stay in
        it, i.e. inside the bin."""
        fp = self.bin.get("footprint")
        if fp is None:
            return self.bin["xyz"][:2]
        c, s = np.cos(fp["yaw"]), np.sin(fp["yaw"])
        reach = self.controller.FINGER_HALF_SPAN + self.WALL_CLEARANCE
        half = [max(0.0, side / 2 - self.BIN_WALL - reach) for side in fp["size"]]
        slots = [fp["centre"] + i * half[0] * np.array([c, s]) + j * half[1] * np.array([-s, c])
                 for i in (0, -1, 1) for j in (0, -1, 1)]
        if not self.placed_xy:
            return slots[0]
        # lowest first: what is under the object there (a tall object already standing in the bin would make it
        # drop from above the rim and bounce out); then farthest from the objects already released
        return min(slots, key=lambda p: (round(self._bin_top_near(p, default=-np.inf), 2),
                                         -min(np.hypot(*(p - q)) for q in self.placed_xy)))

    def _release_height(self, xy: np.ndarray, table_z: float, hanging: float) -> float:
        """TCP height for the release, from the bin's height (its rim, measured by the head camera):
            - the object's bottom RELEASE_DROP above the bin's floor: floor + RELEASE_DROP + hanging;
            - but the gripper's body (BODY_ABOVE_TCP above the TCP) never below the rim + RIM_CLEARANCE: only the
              narrow fingers go into the bin. A deep bin (level 2) stops a low object's release higher, so it drops
              from a few cm; for a long object, or a low bin (the level 1 tray), the first rule wins;
            - the object's bottom RELEASE_DROP above what is already in the bin near the release point (within
              UNDER_OBJECT; measured by the head camera, see _measure_bin): it lands on it instead of being pushed
              into it. The object hangs at least as low as the fingertips, so the fingers stay above it too. But the
              object's bottom never goes above the rim: when something already in the bin stands higher (a bottle
              sticking out), the object is lowered onto it rather than dropped from above the rim, where it could
              bounce out of the bin;
            - the object's bottom at most RELEASE_BELOW_RIM below the rim: in a deep bin it is released higher and
              drops the rest, so that the gripper and the held object stay away from the walls and from what is
              already in the bin. In the low tray of level 1 the floor is within that distance of the rim, so
              nothing changes there.
        hanging: how far the held object hangs below the TCP (grasp height - table)."""
        floor = table_z + self.BIN_FLOOR
        fp = self.bin.get("footprint")
        lowest = -np.inf if fp is None else fp["top"] + self.RIM_CLEARANCE - self.controller.BODY_ABOVE_TCP
        bottom = max(floor, self._bin_top_near(xy, default=floor)) + self.RELEASE_DROP
        if fp is not None:
            # not deeper than RELEASE_BELOW_RIM under the rim: in a deep bin the gripper and the held object stay
            # out of the way of the walls and of what is already in it, and the object drops the rest
            bottom = max(bottom, fp["top"] - self.RELEASE_BELOW_RIM)
            # never above the rim: dropped from there an object can bounce out of the bin
            bottom = min(bottom, fp["top"])
        return max(bottom + hanging, lowest)

    def _measure_bin(self) -> None:
        """Measures what is in the bin now with the head camera (HeadPerception.bin_contents): its points, for the
        carrying and release heights. Called after the grasp, when the arm is over the object, not over the bin."""
        fp = self.bin.get("footprint")
        # wall + WALL_BAND: the head camera sees the inner faces of the walls, which are not contents
        self.bin_points = None if fp is None else self.head_perception.bin_contents(fp, wall=self.BIN_WALL + self.WALL_BAND)

    def _bin_top_near(self, xy: np.ndarray | None, default: float) -> float:
        """Height of what is in the bin within UNDER_OBJECT of xy (anywhere in the bin if xy is None): the 98th
        percentile of the measured points' heights (a few noisy points do not set it); `default` if none."""
        if self.bin_points is None or not len(self.bin_points):
            return default
        p = self.bin_points if xy is None else \
            self.bin_points[np.hypot(*(self.bin_points[:, :2] - xy).T) < self.UNDER_OBJECT]
        return float(np.percentile(p[:, 2], 98)) if len(p) >= 20 else default

    def _lift(self, support_z: float, grasp_R: np.ndarray, clear_z: float | None = None) -> float | None:
        """Phase 3 - Lift up, straight up, the object just grasped: it hangs (grasp height - support_z, the surface
        it stood on) below the TCP, and its bottom must clear the tallest objects and what is already in the bin
        (where the arm cannot reach that high, lift_up goes as high as it can). Returns how far the object hangs
        below the TCP, or None if the lift failed (out of reach, or the object slipped out).
        clear_z: the height the object's bottom must clear (default: support_z + MAX_OBJECT_HEIGHT, i.e. the other
        objects on the table), plus LIFT_CLEARANCE."""
        arm = self.controller
        tcp, _ = arm.tcp()
        hanging = tcp[2] - support_z
        clear_z = support_z + self.MAX_OBJECT_HEIGHT if clear_z is None else clear_z
        lift_z = clear_z + self.LIFT_CLEARANCE + hanging
        self._measure_bin()             # what is in the bin now: a pile may stand higher than the tallest object
        lift_z = max(lift_z, self._bin_top_near(None, default=-np.inf) + self.LIFT_CLEARANCE + hanging)
        if not arm.lift_up([tcp[0], tcp[1], lift_z], grasp_R):
            print("   lift failed (out of reach or object dropped)")
            return None
        print(f"   lifted to z {arm.tcp()[0][2]:.3f} m (object's bottom at about {arm.tcp()[0][2] - hanging:.3f} m)")
        return hanging

    def _place(self, table_z: float, hanging: float, grasp_R: np.ndarray) -> bool:
        """Phase 4 - Place: over a free point of the bin, the object's bottom just above the bin's floor (table_z:
        the table the bin stands on). Returns False if the bin is out of reach (the object is still held)."""
        release_xy = self._release_point()
        release_z = self._release_height(release_xy, table_z, hanging)
        if not self.controller.place([release_xy[0], release_xy[1], release_z], grasp_R):
            print("   place failed (bin out of reach)")
            return False
        self.placed_xy.append(release_xy)
        return True


class StaticController(Controller):
    """Levels 1 and 2: the objects stand still on the table. Blocking, one object per step: the head camera
    localizes the bin and the objects once, at the first step; every step then picks and places one object, the
    nearest to the bin first."""

    def step(self) -> bool:
        """Handles one object per call, blocking: every motion advances the time until it is over.
        The first call localizes the bin and the objects. Returns False when there is nothing left to do."""
        if self.step_count == 0:
            # first step: localize the bin and the objects
            self.bin, self.objects = self.localize()
            # nearest to the bin first: the later, farther objects are carried over the ground the earlier ones
            # have left free. Objects without a 3D position cannot be reached.
            if self.bin is not None and self.bin["xyz"] is not None:
                self.objects = sorted((o for o in self.objects if o["xyz"] is not None),
                                      key=lambda o: np.hypot(*(o["xyz"][:2] - self.bin["xyz"][:2])))
        self.step_count += 1

        if self.done or self.bin is None or self.bin["xyz"] is None or not self.objects:
            self.done = True
            return False
        self.pick_and_place(self.objects.pop(0))
        return not self.done            # False also when pick_and_place ended the scene (a missed grasp)

    def pick_and_place(self, obj: dict) -> bool:
        """The four phases for one object, blocking. Returns True if the object was released over the bin."""
        x, y, z = obj["xyz"]
        bz = self.bin["xyz"][2]                 # the bin's height: the table's, if it cannot be measured near the object
        arm = self.controller
        # gripper pointing down, its x axis along the line base -> object (fingers closing across it)
        grasp_R = down_rotation(np.arctan2(y, x))

        # Phase 1 - Move towards the target object
        if not arm.move_towards([x, y, z+MIN_RANGE], grasp_R):
            return False
        
        # Phase 2 - Pre-grasp
        result = self.wrist_perception.localize_grasp_point(obj)
        
        # Phase 2.1 - Move towards the grasp point
        table_z = result["table_z"] if result["table_z"] is not None else bz   # measured around the object
        if result["yaw"] is not None:       # rectangular top (block): fingers parallel to its sides
            grasp_R = down_rotation(result["yaw"])
        if not arm.pre_grasp(result["position"], grasp_R, table_z=table_z):
            return False
        
        # Phase 2.2 - Grasp the object
        if not arm.grasp_object():
            # missed: first leave the object's surroundings, straight up, then end this scene (run returns, and
            # main.py goes on with the next scene)
            tcp, _ = arm.tcp()
            arm.lift_up([tcp[0], tcp[1], arm.TRAVEL_Z], grasp_R)
            print("   grasp missed: ending the scene")
            self.done = True
            return False
        
        # Phase 3 - Lift up; if it fails (out of reach, object dropped), end the scene as for a missed grasp
        hanging = self._lift(table_z, grasp_R)
        if hanging is None:
            self.done = True
            return False

        # Phase 4 - Place; if the bin is out of reach, end the scene
        if not self._place(table_z, hanging, grasp_R):
            self.done = True
            return False
        return True


class BeltController(Controller):
    """Level 3: the objects arrive on the conveyor, which moves them towards -y. Dynamic: every step starts with
    the head camera's perception (_perceive), which updates the tracks of the objects on the belt (where each one
    was, and when) and from them the belt's speed and height. Then:
        1. as soon as an object is localized, the arm moves towards it (_approach): over where the object will be,
           at a height that clears the tallest objects;
        2. the object picked is always the most downstream one on the belt (the first to arrive, the closest to
           the bin and to the belt's end), among those that can still be reached;
        3. once the belt's speed is known the object is intercepted (_intercept): the open gripper goes down ahead
           of it, at its grasp height, the fingers on the two sides of its path, and closes when the object is
           between them; then it is lifted and placed into the bin as in the static levels (Controller._lift,
           Controller._place). After the release the next step moves straight towards the next detected object.
    The perception goes on while the gripper waits ahead of the object, so the predicted crossing time is refined
    until the fingers close. With no object detected, the gripper waits (WAIT s per step) over the belt."""

    PICK_Y = (-0.30, 0.10)          # m, stretch of the belt (y) where objects are intercepted (reachable from above)
    STRAIGHT_SPEED = 0.2            # m/s, the arm's straight motions (faster than for the static levels)
    VIEW_Y = (-0.12, 0.36)          # m, stretch of the belt (y) where the head camera measures the objects well
    WAIT = 0.2                      # s, simulated time of a step that only waits
    MOVE_TIME = 1.0                 # s, a joint-space move over the object (ArmController.move_to's duration)
    DESCEND_TIME = 2.5              # s, from over the object down to the grasp pose (pre_grasp)
    CLOSE_LEAD = 0.1                # s, the fingers start closing this long before the object reaches the line
    GRASP_WAIT = 0.3                # s, the fingers settle on the object before the lift (the belt drags it)
    MATCH_DIST = 0.04               # m, an observation belongs to a track if this close to where the track predicts it
    MAX_HUE_DIFF = 0.05             # and of the same colour
    SPEED_SPAN = 0.5                # s, a track's observations must span this long to measure a speed from them
    IDLE_TIMEOUT = 30.0             # s without any object on the belt: the scene is over
    BELT_RING = (0.04, 0.065, 0.02) # m, the belt's height is measured beside an object: from, to (along x), within (y)
    FINGERTIP_ABOVE_BELT = 0.005    # m, the fingertips stay this far above the belt
    READY_CLEARANCE = 0.03          # m, the fingertips are this far above the tallest objects when over the belt

    def __init__(self, sim: Sim, debug_dir: str | None = None) -> None:
        super().__init__(sim, debug_dir)
        self.controller.STRAIGHT_SPEED = self.STRAIGHT_SPEED
        self.bin: dict | None = None
        self.tracks: list[dict] = []        # {"hue", "obs": [(t, x, y, z_top)], "state": "on belt"|"picked"|"missed"}
        self.speed: float | None = None     # m/s, the belt's, towards -y
        self.belt_heights: list[float] = []
        self.last_seen = 0.0                # s, the last time an object was seen on the belt

    # ------------------------------------------------------------ perception and tracking
    def _perceive(self) -> None:
        """Head camera: the bin (the first time it is seen whole), the objects on the belt (in VIEW_Y, not in the
        bin), the belt's height beside them; every observation goes to its track, or starts a new one."""
        hp = self.head_perception
        t = self.sim.time
        result = hp.localize_objects()
        b = result["bin"]
        if b is not None and b.get("footprint") is not None and (self.bin is None or self.bin.get("footprint") is None):
            self.bin = b
        for o in result["objects"]:
            if o.get("source") == "depth" or o.get("xy_top") is None:
                continue        # depth-only groups on the belt are the belt itself, raised over the table
            x, y = o["xy_top"]
            if not self.VIEW_Y[0] <= y <= self.VIEW_Y[1] or self._in_bin(o["xy_top"]):
                continue
            belt = hp.surface_height(o["xy_top"], *self.BELT_RING[:2], side=self.BELT_RING[2])
            if belt is not None:
                self.belt_heights.append(belt)
            self._add_observation(o.get("hue"), (t, x, y, o["z_top"]))
            self.last_seen = t
        self._update_speed()

    def _in_bin(self, xy: np.ndarray, margin: float = 0.03) -> bool:
        fp = None if self.bin is None else self.bin.get("footprint")
        if fp is None:
            return False
        c, s = np.cos(fp["yaw"]), np.sin(fp["yaw"])
        d = np.asarray(xy) - fp["centre"]
        local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        return bool(np.all(np.abs(local) < np.asarray(fp["size"]) / 2 + margin))

    def _add_observation(self, hue: float | None, ob: tuple[float, float, float, float]) -> None:
        """Adds ob = (t, x, y, z_top) to the track that predicts it best (same colour, within MATCH_DIST; until the
        speed is known, anywhere up to 15 cm downstream), or starts a new track."""
        t, x, y, _ = ob
        best, best_d = None, np.inf
        for tr in self.tracks:
            if tr["state"] != "on belt":
                continue
            if hue is not None and tr["hue"] is not None and abs((hue - tr["hue"] + 0.5) % 1 - 0.5) > self.MAX_HUE_DIFF:
                continue
            tx, ty = self._position(tr, t)
            dy = ty - y                                  # how far downstream of the prediction
            slack = 0.15 if self.speed is None else 0.0
            if abs(x - tx) < self.MATCH_DIST and -self.MATCH_DIST < dy < self.MATCH_DIST + slack:
                d = np.hypot(x - tx, dy)
                if d < best_d:
                    best, best_d = tr, d
        if best is None:
            self.tracks.append({"hue": hue, "obs": [ob], "state": "on belt"})
        else:
            best["obs"].append(ob)

    def _update_speed(self) -> None:
        """The belt's speed: the median of the tracks' own speeds (least-squares slope of y over t), from the tracks
        observed for at least SPEED_SPAN. Tracks that do not move (an object on the table, or in the bin) are
        dropped."""
        speeds = []
        for tr in self.tracks:
            o = np.array(tr["obs"])
            if tr["state"] != "on belt" or o[-1, 0] - o[0, 0] < self.SPEED_SPAN:
                continue
            v = -np.polyfit(o[:, 0], o[:, 2], 1)[0]
            if v < 0.005:
                tr["state"] = "still"
            else:
                speeds.append(v)
        if speeds:
            self.speed = float(np.median(speeds))

    def _position(self, tr: dict, t: float) -> tuple[float, float]:
        """Where the track's object is at time t: (x, y). x is the median of the observations; y moves at the
        belt's speed from the average of the observations brought to time t (or the last observation's y)."""
        o = np.array(tr["obs"])
        x = float(np.median(o[:, 1]))
        if self.speed is None:
            return x, float(o[-1, 2])
        return x, float(np.mean(o[:, 2] - self.speed * (t - o[:, 0])))

    def _belt_z(self) -> float | None:
        """The belt's height: an upper percentile of the measurements (the lower ones see past an object's edge)."""
        return float(np.percentile(self.belt_heights, 75)) if self.belt_heights else None

    def _crossing_time(self, tr: dict, line: float) -> float:
        """When the track's object reaches y = line."""
        now = self.sim.time
        return now + (self._position(tr, now)[1] - line) / self.speed

    # ------------------------------------------------------------ control
    # the gripper's x axis along the belt (y): the fingers close across it, along x, on the two sides of the path
    GRASP_R = down_rotation(np.pi / 2)

    def step(self) -> bool:
        """Perceives; moves towards the most downstream object, or intercepts it once its speed is known; with no
        object, waits WAIT s. Returns False when no object has been seen on the belt for IDLE_TIMEOUT s."""
        self.step_count += 1
        self._perceive()
        now = self.sim.time
        tr = self._next_target(now)
        if tr is not None:
            if self.speed is None or len(tr["obs"]) < 2 or self._belt_z() is None or self.bin is None:
                self._approach(tr)          # localized, not yet measured: get closer, then perceive again
            else:
                self._intercept(tr)
            return not self.done
        if now - self.last_seen > self.IDLE_TIMEOUT:
            print("no object on the belt any more: done")
            for tr in self.tracks:
                o = np.array(tr["obs"])
                print(f"   track {tr['state']}: {len(o)} obs, t {o[0, 0]:.1f}-{o[-1, 0]:.1f} s, "
                      f"y {o[0, 2]:.2f} -> {o[-1, 2]:.2f}, x {np.median(o[:, 1]):.3f}")
            self.done = True
            return False
        self.sim.step(max(1, int(round(self.WAIT / self.sim.model.opt.timestep))))
        return True

    def _next_target(self, now: float) -> dict | None:
        """The most downstream object on the belt (lowest predicted y) that can still be reached: it must not get
        past PICK_Y[0] before the gripper gets down to it. Tracks that cannot be reached any more are "missed"."""
        best, best_y = None, np.inf
        for tr in self.tracks:
            if tr["state"] != "on belt":
                continue
            y = self._position(tr, now)[1]
            if self.speed is not None and y - self.speed * (self.MOVE_TIME + self.DESCEND_TIME) < self.PICK_Y[0]:
                tr["state"] = "missed"
                print(f"   object at x {self._position(tr, now)[0]:.3f}, y {y:.2f}: out of reach before the gripper "
                      f"gets there, missed")
                continue
            if y < best_y:
                best, best_y = tr, y
        return best

    def _hover_z(self) -> float:
        """TCP height over the belt: the fingertips READY_CLEARANCE over the tallest objects."""
        belt = self._belt_z()
        belt = self.bin["xyz"][2] if belt is None and self.bin is not None else (belt or 0.0)
        return belt + self.MAX_OBJECT_HEIGHT + self.READY_CLEARANCE + self.controller.FINGERTIP_BELOW_TCP

    def _intercept_y(self, tr: dict, lead: float) -> float:
        """Where (y) the object will be `lead` s from now, kept within PICK_Y (if it is still upstream of PICK_Y,
        the gripper waits for it at PICK_Y[1])."""
        y = self._position(tr, self.sim.time)[1] - (self.speed or 0.0) * lead
        return float(np.clip(y, *self.PICK_Y))

    def _approach(self, tr: dict) -> None:
        """Moves the open gripper over where the object will be after the move, at the hover height."""
        x, _ = self._position(tr, self.sim.time)
        y = self._intercept_y(tr, self.MOVE_TIME)
        print(f"Approach: towards the object at x {x:.3f}, over y {y:.2f} (t {self.sim.time:.1f} s)")
        self.controller.move_towards(np.array([x, y, self._hover_z()]), self.GRASP_R)

    def _intercept(self, tr: dict) -> None:
        """Picks the track's object ahead of it on the belt and places it into the bin."""
        arm, R = self.controller, self.GRASP_R
        now = self.sim.time
        x, _ = self._position(tr, now)
        tcp, _ = arm.tcp()
        # over the belt already (after _approach): only the descent; otherwise the move over the object first
        over_belt = abs(tcp[0] - x) < 0.05 and abs(tcp[2] - self._hover_z()) < 0.03
        lead = self.DESCEND_TIME + (0.0 if over_belt else self.MOVE_TIME)
        line = self._intercept_y(tr, lead)
        z_top = float(np.median(np.array(tr["obs"])[:, 3]))
        belt_z = self._belt_z()
        print(f"Intercept: object at x {x:.3f}, top z {z_top:.3f}, on line y {line:.2f} at t "
              f"{self._crossing_time(tr, line):.1f} s (now {now:.1f} s, belt {1000 * self.speed:.0f} mm/s)")
        arm.open_gripper()
        if not ((over_belt or arm.reach(np.array([x, line, self._hover_z()]), R))
                and arm.pre_grasp(np.array([x, line, z_top]), R, table_z=belt_z + self.FINGERTIP_ABOVE_BELT)):
            print("   grasp pose out of reach")
            tr["state"] = "missed"
            return
        # wait for the object on the line, still perceiving: the crossing time is refined
        while True:
            t_close = self._crossing_time(tr, line) - self.CLOSE_LEAD
            if self.sim.time >= t_close:
                break
            self.sim.step(max(1, int(round(min(self.WAIT, t_close - self.sim.time) / self.sim.model.opt.timestep))))
            if t_close - self.sim.time > self.WAIT:
                self._perceive()
        if not arm.grasp_object(wait=self.GRASP_WAIT):
            print("   grasp missed")
            tr["state"] = "missed"
            tcp, _ = arm.tcp()
            arm.lift_up([tcp[0], tcp[1], self._hover_z()], R)
            return
        tr["state"] = "picked"
        # nothing stands between the belt and the bin: the bottom clears the belt and the bin's rim
        fp = self.bin.get("footprint")
        hanging = self._lift(belt_z, R, clear_z=max(belt_z, -np.inf if fp is None else fp["top"]))
        if hanging is None:
            return
        if not self._place(self.bin["xyz"][2], hanging, R):
            self.done = True
        print(f"   placed at t {self.sim.time:.1f} s")
