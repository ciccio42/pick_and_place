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
Error scenarios:
1. Fail in pick ()