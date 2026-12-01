# Pick and place with the AgileX PiPER: report

**Where I stopped:** all three levels are solved by the same `run(sim)`, and `./run.sh` installs and runs them. The
solution uses only the two cameras, the robot's joint state and the cell's documented geometry. The ground truth is
read only by the evaluation scripts in `eval/`, to count the results.

## Approach

**Structure.** The code is split into three packages:

- `perception/`: `HeadCamera` finds the container and the objects; `WristCamera` refines the grasp point.
- `control/`: the arm, with IK (`mujoco.minimize`), straight-line Cartesian motions and the gripper.
- `control/controllers.py`: a base `Controller` (lift and place) and two subclasses. `StaticController` handles
  levels 1 and 2. `ConveyorController` handles level 3 and runs perception at every control step.

`solution.run` picks the conveyor controller when the scene contains a belt.

**Perception.** The colour image gives the identity of each object; the depth gives all the geometry.

- **Segmentation.** It is generic, with no colour ranges per object. One saturation threshold separates the objects
  and the container from the grey scene. The hue histogram of each image then splits the colours. Each blob is lifted
  to 3D with the aligned depth.
- **Container.** The container is the largest blob. Its footprint is the minimum-area rectangle of its points seen
  from above, accurate to 2.4 mm in the median.
- **Depth backup (levels 1 and 2).** A second detector finds the objects that the colour filter misses. These are
  objects outside the colour image, whose field of view is narrower than the depth's, and objects with an unexpected
  colour.
  - It builds a top-down height map and estimates the support surface with a grey-scale opening.
  - It clusters the points 1.5–25 cm above that surface.
  - It masks the arm with the robot's own link positions.
  - It drops the clusters near a colour detection or inside the container.
- **Grasp refinement.** Above each object, the wrist camera measures:
  - the centre of its top, from the highest points, because the camera looks 10–25° off the vertical;
  - the table height, in a ring around the object;
  - the yaw of a block, from its minimum-area rectangle;
  - the centre of a cup, from a circle fitted to the arcs of its rim.

**Motion.** Near the objects every motion is a straight line:

1. a vertical descent;
2. a grasp at `max(z_top − 45 mm, table + 15 mm)`;
3. a vertical lift above the tallest objects;
4. a horizontal carry;
5. a vertical descent into the container, the release, and a vertical retreat.

The IK keeps whichever of the two equivalent yaws moves the wrist least. joint5 stops at ±70°, so the gripper can be
vertical only up to a TCP height of about 0.13 m. Above that a small tilt is accepted, which matters for tall bottles.

**Level 2.** The release adapts to the box measured in each scene:

- the centre first, then the slot where the contents are lowest;
- the object's bottom 1.5 cm below the rim, or above the contents if they are higher;
- the gripper's body always above the rim.

**Release slot in the tray (levels 1 and 3).** The tray is filled from its far end: the 3 × 3 slots in order of
distance from the robot's base, farthest first. A slot already used is never used again, whatever the head camera sees
there, because an object in it can be hidden by the arm.

**Level 3.** The conveyor is handled as a tracking problem:

- detections are assigned to tracks by hue and position;
- the belt speed is a pooled least-squares fit over all tracks, within about 2% of the true speed;
- the target is always the most downstream object;
- the wrist camera faces upstream, and the grasp is refined from a hover height with one retry;
- the final descent follows an inclined line at the belt speed, so the fingers close while moving with the object.

## Results

These are the example scenes, run with `python -m eval.eval_pick_and_place`.

| Level | Objects | Picked | In the container | Upright (or balls) | Time per scene |
|---|---|---|---|---|---|
| 1, tray | 40 | 40 | **40/40** | 38 | 42–76 s |
| 2, box | 36 | 36 | **35/36** | 33 | 36–64 s |
| 3, conveyor | 46 | 46 | **45/46** | 32 | 61–116 s |

The table below shows the main steps. `docs/level_*.md` lists every change with its measurements.

| Change | Level | Before | After |
|---|---|---|---|
| Wrist grasp refinement and vertical descent | 1 | 36/38 grasped, 9 contacts | 38/38, 2 contacts |
| Circle fit for the cup rims | 1 | 4/9 cups lifted | 9/9 |
| Depth search outside the colour image | 1 | 38/40 in the tray | 40/40 |
| Release adapted to the box | 2 | 33/36 in the box, 30 upright | 36/36, 34 upright |
| Head yaw, less tilt, retries, inclined descent | 3 | 41/46 in the tray | 45/46 |

The depth backup was tested by turning one object grey, which no hue matches. The colour filter alone found it in
1/10 scenes on level 1 and 2/10 on level 2. With the depth backup it ended in the container in 10/10 on both levels.

## What does not work, and why

- **Release slot from what the camera sees.** Choosing the slot only from the head camera's view of the container
  fails when the arm hides an object already released: its slot has no depth points and counts as empty.
  - In `pub_L3_07`, a cup was released onto a hidden bottle and bounced out of the tray.
  - Filling the tray from its far end, without reusing a slot, fixes that scene. Level 3 still loses one object, now
    in `pub_L3_09`, which I did not analyse.
  - The narrow box keeps the lowest-contents rule; unmeasured slots now come last. It loses one object in
    `pub_L2_02`: 35/36, against 36/36 with the first version of the rule.
- **Depth backup on the conveyor.** The moving belt and the arm over it produce clusters that are not objects, and
  the gripper closed on nothing many times. The backup is therefore disabled on level 3, where an object with an
  unknown colour would be missed. A saturated belt colour would also break the colour segmentation.
- **Objects lying down.** In level 3, 13 of the 45 placed objects lie down, mostly tall objects grasped while moving.
  In level 2, a low object drops 8–9 cm into an empty box.
- **No recovery.** A missed grasp on the belt is not retried. On the static levels the scene is localized once, not
  after each pick.
- **Reach and timeout.** Over the belt the gripper tilts about 1.5° per cm above 0.10 m. The conveyor controller also
  stops after 30 s without a new object, so a longer gap between arrivals would end the scene early.

## What I would do next

1. **Remember the container's contents in the box too.** Track each slot's occupancy from the releases, and use the
   camera only to confirm it.
2. **Detect objects on the belt by geometry.** Model the belt as a moving plane, and accept a depth cluster only if it
   moves at the belt's speed. This makes the backup usable on level 3 and the pipeline independent of colour.
3. **Recover from failures.** Re-localize after each pick, retry missed grasps, and tilt the gripper back to vertical
   before the release.
4. **Test robustness.** Lighting, the ±30 mm table height and more objects per scene, and turn `eval/` into
   regression tests.
