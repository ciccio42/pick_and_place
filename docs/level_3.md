# Level 3 Solution

## Questions

1. What is the belt speed?
2. Which camera do I use to detect the object?
  - Here the camera (head or wrist) must perform detection at each step
3. Is the belt in a fixed position?
4. Is a top-down pick the best choice?
  - Given the belt position, in this case the best solution would be the gripper perpendicular.
  - During preliminary analysis also the top-down grasp is reasonable.

The procedure to pick the objects with convayer belt should be the following:
- The robot arm should move towards the robot as soon as the object is localized.
- On the belt I should pick always the left most detected object.
- After the release move towards the detected object.