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
- **Idea #2 – HSV filter on the RGB image.** This is the **simplest** solution. However, in some scenes an object is not completely visible in the color camera, because the depth camera has a wider field of view. Used, together with a depth-only search outside the colour image for those objects (scenario 14).
- **Idea #3 – Point cloud.** Use an algorithm to remove the table plane, then a clustering algorithm to localize the objects.

## Control Module

**Goal:** implement the motion.

- Define four primitives: move, approach, pick and move.
- The pick phase makes no assumption about the order: the robot can pick the objects in list order and continue until all of them are picked. A reasonable approach is to pick first the object nearest to the bin; this way, collisions during the motion are avoided.
- Overall, all the objects allow for a top-down pick.

## Results over the changes

All numbers are on level 1: 10 scenes, 40 objects. The head camera's colour image finds 38 of them; with the depth-only
search outside the colour image (scenario 14), all 40. The true object positions are used only to count the results,
never by the solution.

### Grasp: from v1 to the grasp refinement

Grasp only: the gripper goes to the grasp pose with the fingers open, closes and lifts; an object counts as grasped if
it rises by more than 5 cm. Carrying and releasing are not part of this test.

| Version | Grasp point (x, y) | Grasp height (TCP) | Descent to the grasp pose | Grasped | Descents touching an object |
|---|---|---|---|---|---|
| **v1**, no grasp refinement | head camera: a point on the object's visible surface | height of that point | joint-space interpolation (curved path) | 36/38 | 9/38 |
| **A**, refinement | wrist camera: centre of the object's top | height of the head's point | joint-space interpolation (curved path) | 38/38 | 5/38 |
| **B**, refinement + gripper depth | wrist camera: centre of the object's top | from the fingers' length (scenario 5) | joint-space interpolation (curved path) | 35/38 | 14/38 |
| **C**, refinement + gripper depth + vertical descent | wrist camera: centre of the object's top | from the fingers' length (scenario 5) | straight lines: over the grasp point, then straight down | **38/38** | **2/38** |

- **Problem of v1:** the head camera sees each object from the side, so its point is 1-2 cm from the object's centre
  and at a height that has nothing to do with the fingers (scenario 1). Two objects are missed, and the gripper touches
  an object in 9 descents out of 38.
- **A:** the wrist camera's grasp point alone recovers every grasp, but the curved descent still touches 5 objects.
- **B:** going deeper, as the fingers' length allows, with the same curved descent makes it worse: deeper means the
  fingers sweep along more of the object, 14 touches and 3 objects missed.
- **C:** with a vertical descent the deeper grasp is safe: every object grasped, 2 touches (a tall bottle, where the
  gripper must tilt near the cap, scenario 4; and one ball).

### Lift up and place

Grasp C, then:

- **Lift up:** straight up, until the object's bottom is 2 cm above the tallest objects (17 cm); where the arm cannot
  reach that high, as high as it can.
- **Place:**
  - carry the object along a straight horizontal line at the lifted height;
  - go straight down into the bin, the object's bottom 1.5 cm above its floor;
  - open the fingers and go straight up again.

  The release point is on a 3 x 3 grid inside the bin, 5 cm from its edges, as far as possible from the objects
  already released.

Lift up only (the object is then taken out of the scene): 38/38 lifted and still in the gripper at the top, at a TCP
height of 0.18-0.34 m; no other object moved, over 30 lifts with objects still on the table.

Full pick and place (grasp, lift, carry, release), 40 objects:

| Version | In the bin | Knocked over outside the bin | Places moving another object > 5 mm | Time per scene |
|---|---|---|---|---|
| **v1** grasp, joint-space motions, release over the bin's centre pixel | 31/40 | 2 | – | – |
| **C** grasp, straight lift, carry and release; bin centre from its blob | 37/40 | 0 | 4/38 (max 12 mm) | 29-75 s |
| **C** grasp, as above; release points inside the bin's footprint | 38/40 | 0 | 1/38 (11 mm) | 29-76 s |
| **C** grasp, as above; objects outside the colour image found by depth | **40/40** | **0** | – (not measured) | 41-76 s |

- With release points inside the footprint, the 2 objects still missing were the 2 the head camera's colour image does
  not find (`pub_L1_03`, a bottle; `pub_L1_06`, a cup): every object found ended in the bin.
- The depth-only search finds them (14 mm and 6 mm from their true positions, no false object), and every scene puts
  all its objects in the bin.
- The objects moved during a place were already in the bin, and stayed in it.
- One object (not a ball) lies down in the bin.

## Error scenarios

All numbers are on level 1.

1. **Fail in pick.**
    - *Cause:* the gripper does not adjust its grasp pose after reaching the object. The head camera gives a point on the visible surface of the object, 1-2 cm from its centre, and the grasp height was that point's height.
    - *Fix:* a pre-grasp phase, where the wrist camera's depth localizes the grasp point (the centre of the object's top) and the grasp height follows the fingers' length (see 5). Grasped objects: 36/38 → 38/38 (version C).

2. **Objects knocked over while carrying another one.**
    - *Cause:* the motions interpolate the joint angles, so between two poses the gripper does not follow a straight line and can sweep low over the objects still on the table (bottles are up to 17 cm tall).
    - *Fix, first:* pick the object nearest to the bin first, so the later objects are carried over ground already cleared. Knocked-over objects went from 4 to 2. It reduces collisions but does not avoid them by construction.
    - *Fix, then:* lift straight up until the object's bottom clears the tallest objects, and carry it along a straight horizontal line at that height. Knocked-over objects: 0.

3. **The wrist spins by 180° at the first motion and between object and bin.**
    - *Cause:* the gripper's yaw was aimed from the base to the target, while at HOME it points the other way, so joint6 turned half a circle: 17 motions did it. The fingers are symmetric, so yaw and yaw + 180° give the same grasp. Near the base, the IK could also land on a "flipped" wrist (joint6 turned by 286° in `pub_L1_00`).
    - *Fix:* solve both yaws, from the current angles and from HOME, and keep the solution that moves the wrist least. No motion turns a wrist joint by more than 30° any more. (In the pre-grasp the wrist now turns on purpose, by up to 90°, to align the fingers with a block, scenario 11.)

4. **Tall bottles cannot be grasped with a vertical gripper.**
    - *Cause:* joint5 stops at ±70°, so a gripper pointing straight down is reachable only with the TCP below about 0.13 m. The grasp height of a 15-17 cm bottle is above that, the IK missed the target by 6 mm and the motion was refused (3 bottles, e.g. `pub_L1_03`). Turning the wrist does not help: allowing any yaw did not change reachability (66/200 test points over the table either way).
    - *Fix:* where vertical is out of reach, accept a slight tilt (a few degrees at the grasp; 19° on the tallest bottle, `pub_L1_06`). All 9 bottles are now lifted.

5. **Grasp height.**
    - The finger pads are 6 cm long, from 45 mm above to 15 mm below the TCP; the gripper's body ends 60 mm above the TCP.
    - Rule: `grasp_z = max(z_top - 0.045, table_z + 0.015)`. The object's top reaches the upper end of the pads, and for low objects the fingertips stop just above the table.

6. **Minimum depth of the wrist camera.**
    - *Cause:* nothing closer than 0.195 m is measured. Observing from 0.20 m, the tops of the tall bottles had no depth and their height came out 49 mm too low.
    - *Fix:* observe from 0.30 m.

7. **Top of the object biased towards the camera.**
    - *Cause:* the wrist camera looks 10-25° off the vertical, so the points with the minimum depth along its own axis are the near side of the top, not its centre.
    - *Fix:* take the minimum depth seen from above, i.e. the highest points of the object (within 5 mm). Centre error from 0.25 m, median:

      | Object | Minimum depth along the camera axis | Highest points |
      |---|---|---|
      | cup | 22.2 mm | 4.6 mm |
      | block | 12.0 mm | 2.7 mm |
      | ball | 9.5 mm | 1.9 mm |
      | bottle cap | 6.5 mm | 2.4 mm |

8. **Table height.**
    - *Cause:* the bin's height was used as the table's. On level 1 the bin is a low tray, and its height is 3-9 mm above the table: the grasp height of the lowest objects was off by as much.
    - *Fix:* measure the table height in a ring around the object, in the wrist image (error below 0.1 mm). It does not depend on the bin.

9. **The gripper almost hits the object while descending.**
    - *Cause:* the descent interpolated the joint angles, so the TCP came in from one side: up to 45 mm away from the vertical over the grasp point (median 25 mm). With the deeper grasp of scenario 5, 14 descents out of 38 touched an object (version B).
    - *Fix:* two straight motions, first horizontally over the grasp point, then straight down, solved from the bottom up so that near the object the gripper is vertical. Distance from the vertical: median 2.0 mm, max 2.4 mm; 2 descents out of 38 touch an object (version C).

10. **Cups missed after the straight descent.**
    - *Cause:* the cup's rim is thin and the depth camera drops the pixels at depth jumps, so only arcs of it are measured. Their median was 12 mm off the centre (max 14 mm), and 5 cups out of 9 were taken for rectangles. With 6 mm of clearance per side, the fingers landed on the rim: 4 cups out of 9 lifted.
    - *Fix:* recognise a ring (its points lie on a circle) and take the centre of the circle through them: 1.1 mm off (max 1.5 mm). All 9 cups lifted.

11. **Blocks: fingers not parallel to the sides.**
    - *Cause:* the gripper's yaw followed the line from the base, not the block. A 6 cm block turned by 45° is 8.5 cm wide on the diagonal, more than the 7 cm opening.
    - *Fix:* align the fingers with the minimum-area rectangle of the block's top: 2.3° from the sides (median over 10 blocks, max 11.8°).

12. **Object released outside the bin.**
    - *Cause:* the bin's centre was its blob's centre pixel, at the blob's median depth: with the perspective and the parts hidden by the arm it is 10 mm off in the median, and 73 mm off in `pub_L1_09`, where half the tray is outside the colour image. A release point 6 cm from that centre put a block outside the tray.
    - *Fix:* the bin's footprint, the minimum-area rectangle of its 3D points seen from above: 2.4 mm off in the median. Where the bin is only partly visible, the rectangle covers the visible part, and the release points stay inside it, i.e. inside the bin. 37/40 → 38/40 in the bin.

13. **Objects disturbed while releasing.**
    - *Cause:* releasing next to an object already in the bin; a joint-space motion back up could also sweep the fingers through the bin.
    - *Fix:* release points as far as possible from the objects already released, a vertical descent into the bin and a vertical retreat. 1 place out of 38 moves another object by more than 5 mm (11 mm; it stays in the bin).

14. **Objects outside the colour image.**
    - *Cause:* the head's colour camera has a narrower field of view than its depth camera. An object near the border of the scene is seen only for a few pixels, or not at all, in the colour image, and the HSV filter misses it (`pub_L1_03`, a bottle; `pub_L1_06`, a cup with 167 px). They were the only 2 objects of level 1 not ending in the bin.
    - *Fix:* a second search in the depth image alone, only where its rays fall outside the colour image. The points 1-25 cm above the table and away from the robot's base are grouped into connected regions. A group near an object already found in colour is a piece of that object and is dropped. A group near the bin, at its rim's height, is a piece of the bin's wall and is dropped too. The remaining groups are objects without a hue: once the gripper is above one, it is inside the wrist camera's colour image, and the wrist accepts any blob close to it. Found: the bottle (14 mm off) and the cup (6 mm off), no false object. 38/40 → 40/40 in the bin.

## Still open

- **Depth-only search on the other levels:** not yet checked. On level 3 the belt is a long surface 3 cm above the table that also extends outside the colour image, and parts of it could be taken for objects.
- **Tall bottles:** the tilt near the cap reaches 19° in one case and the gripper touches the bottle (it is still lifted).
- **High lift:** where the arm reaches the full lift height, the gripper is tilted by up to 38° (median 19°); the objects stay in the gripper.
- **Release:** one place out of 38 moves an object already in the bin by 11 mm, and one object lies down in the bin.
