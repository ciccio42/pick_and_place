# Level 1 Solution

## Questions

1. **Are the object positions and the scenes fixed?**
    - Each level has its own scene initialization file.
    - We could read the object positions directly from the simulation. However, a solution built that way would not use **visual perception at all**.
    - **We therefore assume that we do not have access to the object positions.**
2. **Scene analysis**
    - **Important:** every object has a single, uniform color. Moreover:
        - the bin is the object with the largest area.
3. **Lighting:** the luminosity is the same across all scenes.
4. **Minimum Depth:** the camera minimum depth is 0.195 m

## Perception Module

**Goal:** localize the objects in the scene.

- **Idea #1 – Canny edge detection on the depth image.** The main problem is that the depth is noisy at the object borders. This could be mitigated with opening and closing filters.
- **Idea #2 – HSV filter on the RGB image.** This is the **simplest** solution. However, in some scenes an object is not completely visible in the color camera, because the depth camera has a wider field of view.
- **Idea #3 – Point cloud.** Use an algorithm to remove the table plane, then a clustering algorithm to localize the objects.

## Control Module

**Goal:** implement the motion.

- Define four primitives: move, approach, pick and move.
- The pick phase makes no assumption about the order: the robot can pick the objects in list order and continue until all of them are picked. A reasonable approach is to pick first the object nearest to the bin; this way, collisions during the motion are avoided.
- Overall, all the objects allow for a top-down pick.

# After motion primitives

## Results over the changes

Objects in the bin, measured with the true object positions (evaluation only, not used by the solution).

**Full pick and place, level 1 (10 scenes, 40 objects)**

| Version | In the bin | Knocked over |
|---|---|---|
| Blocking pick and place, objects nearest to the robot base first | 27/40 | 4 |
| Objects nearest to the bin first | 31/40 | 2 |
| No 180° wrist spins (same motions otherwise) | 31/40 | 2 |

**Grasp only (observe from 0.30 m, pre-grasp, close, lift), levels 1 and 2 (73 objects, 38 on level 1)**

| Version | Lifted, level 1 | Lifted, levels 1-2 |
|---|---|---|
| Pre-grasp with a vertical gripper only | 35/38 | – |
| + slight tilt where vertical is out of reach | 38/38 | 67/73 |
| + table height measured around the object | 38/38 | 73/73 |
| + straight-line descent | – | 67/73 (cups 15/21) |
| + cup rim centre from a circle fit | 38/38 | 73/73 |

## Error scenarios

1. **Fail in pick.**
    - *Cause:* the gripper does not adjust its grasp pose after reaching the object. The head camera gives a point on the visible surface of the object, 1-2 cm from its centre, and the grasp height was that point's height.
    - *Fix:* a pre-grasp phase, where the wrist camera's depth localizes the grasp point (the centre of the object's top) and the grasp height follows the fingers' length (see 5).

2. **Objects knocked over while carrying another one.**
    - *Cause:* the motions interpolate the joint angles, so between two poses the gripper does not follow a straight line and can sweep low over the objects still on the table (bottles are up to 17 cm tall).
    - *Fix:* pick the object nearest to the bin first, so the later objects are carried over ground already cleared. Knocked-over objects went from 4 to 2 on level 1. It reduces collisions but does not avoid them by construction.

3. **The wrist spins by 180° at the first motion and between object and bin.**
    - *Cause:* the gripper's yaw was aimed from the base to the target, while at HOME it points the other way, so joint6 turned half a circle. The fingers are symmetric, so yaw and yaw + 180° give the same grasp.
    - *Fix:* solve both, from the current angles and from HOME, and keep the solution that moves the wrist least. The largest wrist change in one motion went from 286° to 27°.

4. **Tall bottles cannot be grasped with a vertical gripper.**
    - *Cause:* joint5 stops at ±70°, so a gripper pointing straight down is reachable only with the TCP below about 0.13 m. The grasp height of a 15-17 cm bottle is above that, the IK missed the target by 6 mm and the motion was refused (3 bottles on level 1, e.g. `pub_L1_03`). Turning the wrist does not help: allowing any yaw did not change reachability (66/200 test points either way).
    - *Fix:* where vertical is out of reach, accept a slight tilt (3-6° at the grasp). All bottles are now lifted.

5. **Grasp height.**
    - The finger pads are 6 cm long, from 45 mm above to 15 mm below the TCP; the gripper's body ends 60 mm above the TCP.
    - Rule: `grasp_z = max(z_top - 0.045, table_z + 0.015)`. The object's top reaches the upper end of the pads, and for low objects the fingertips stop just above the table.

6. **Minimum depth of the wrist camera.**
    - *Cause:* nothing closer than 0.195 m is measured. Observing from 0.20 m, the tops of the tall bottles had no depth and their height came out 49 mm too low.
    - *Fix:* observe from 0.30 m.

7. **Top of the object biased towards the camera.**
    - *Cause:* the wrist camera looks 10-25° off the vertical, so the points with the minimum depth along its own axis are the near side of the top, not its centre (cups 22 mm off, blocks 11 mm).
    - *Fix:* take the minimum depth seen from above, i.e. the highest points of the object (within 5 mm). Cups 3 mm, blocks 2.5 mm, bottle caps 2.3 mm.

8. **Wrong table height on the box (level 2).**
    - *Cause:* the bin's height was used as the table's. Fine for the low tray, but the box's high walls put it about 4 cm higher, and the gripper closed above the balls (1/4 lifted).
    - *Fix:* measure the table height in a ring around the object, in the wrist image (error below 0.1 mm).

9. **The gripper almost hits the object while descending.**
    - *Cause:* the descent interpolated the joint angles, so the TCP came in from one side, up to 35 mm away from the vertical over the grasp point (median 21 mm); 4 descents out of 73 touched the object.
    - *Fix:* two straight motions, first horizontally over the grasp point, then straight down, solved from the bottom up so that near the object the gripper is vertical. Median distance from the vertical 2 mm; 2 descents out of 73 touch the object.

10. **Cups missed after the straight descent.**
    - *Cause:* the cup's rim is thin and the depth camera drops the pixels at depth jumps, so only arcs of it are measured. Their median was 12-15 mm off the centre, and 12 cups out of 21 were taken for rectangles. With 6 mm of clearance per side, the fingers landed on the rim (cups 15/21).
    - *Fix:* recognise a ring (its points lie on a circle) and take the centre of the circle through them: 1.2 mm off. Cups 21/21.

11. **Blocks: fingers not parallel to the sides.**
    - *Cause:* the gripper's yaw followed the line from the base, not the block. A 6 cm block turned by 45° is 8.5 cm wide on the diagonal, more than the 7 cm opening.
    - *Fix:* align the fingers with the minimum-area rectangle of the block's top (median 2.3° from the sides).

## Still open

- **Object at the edge of the colour image:** the head's colour camera has a narrower field of view than the depth camera. An object visible only for a few pixels is missed (`pub_L1_06`, a cup with 167 px).
- **Tall bottles:** the tilt near the cap reaches 19° in one case and the gripper touches the bottle (it is still lifted).
- **Carrying:** objects can still be knocked over by the joint-space motions between object and bin (scenario 2).
- **Measured on grasping only:** the grasp-only results do not include carrying and releasing; phases 3 and 4 are not yet run on the new pre-grasp.