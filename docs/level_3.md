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
- Overall, the motion is always along y. Specifically, towards -y. Since the belt motion is always toward -y the robot can rotate the gripper in such a way the camera is able to see the objects. 
- How the bin is detected in Level-3?

## Errors:
- L3_03: the gripper does not align the the longest object edge
- L3_05: we need to increase the gripper height during intercept

## Results

All 10 scenes of level 3; ground truth used only for the evaluation.
Picked: the fingers closed on an object. Placed: the release over the bin was completed.

- **v1**: grasp refinement with the wrist camera, gripper always closing across the belt.
- **v2**: the gripper aligned with the object's longer side, as in levels 1 and 2: preliminary orientation from the
  head camera (while approaching), then the wrist camera's grasp refinement. The gripper waits just above the
  object's path and goes down onto it; a wrist measurement of an object cut by the image's border is discarded.
- **v3**: less tilt at the grasp refinement (TCP 0.14 m over the top instead of 0.195 m: over the belt the gripper
  tilts ~1.5 deg per cm above ~0.10 m, and the wrist camera with it); the refinement is tried twice, then the
  head's estimate is used with 3 cm more clearance; the head's orientation is used only if at least 3 consistent
  measurements (otherwise round: a bottle's cap seen from afar can look rectangular).

| Scene | v1 picked | v1 placed | v1 in the bin | v2 picked | v2 placed | v2 in the bin | v3 picked | v3 placed | v3 in the bin |
|---|---|---|---|---|---|---|---|---|---|
| pub_L3_00 | 5 | 5 | 5/5 | 5 | 5 | 5/5 | 5 | 5 | 5/5 |
| pub_L3_01 | 4 | 4 | 4/4 | 4 | 4 | 4/4 | 4 | 4 | 4/4 |
| pub_L3_02 | 5 | 5 | 3/4 | 4 | 4 | 4/4 | 4 | 4 | 4/4 |
| pub_L3_03 | 3 | 2 | 2/3 | 3 | 3 | 3/3 | 3 | 3 | 2/3 |
| pub_L3_04 | 5 | 5 | 5/5 | 5 | 5 | 5/5 | 5 | 5 | 5/5 |
| pub_L3_05 | 5 | 5 | 5/5 | 5 | 5 | 5/5 | 5 | 5 | 5/5 |
| pub_L3_06 | 6 | 5 | 5/6 | 5 | 5 | 5/6 | 6 | 6 | 6/6 |
| pub_L3_07 | 5 | 5 | 5/5 | 6 | 5 | 5/5 | 6 | 5 | 5/5 |
| pub_L3_08 | 5 | 5 | 5/5 | 5 | 5 | 5/5 | 5 | 5 | 5/5 |
| pub_L3_09 | 4 | 4 | 2/4 | 4 | 4 | 4/4 | 4 | 4 | 4/4 |
| **Total** | **47** | **45** | **41/46** | **46** | **45** | **45/46** | **47** | **46** | **45/46** |

- Head camera's preliminary orientation of the blocks on the belt (232 observations): error median 1.7 deg, below
  10 deg in 92% of them, longer and shorter side swapped in 6%.
- v1, pub_L3_02: one object picked twice; pub_L3_02 and pub_L3_09: two placed objects each ended outside the bin.
- v1, pub_L3_03: the last block was not picked, as the gripper did not align with its longer side.
- v2, pub_L3_06: the wrist camera's image cut the object, so the head's estimate was used; with the fast belt
  (69 mm/s) the gripper got over the object's path 0.41 s late and the grasp missed.
- v2, pub_L3_07: one object slipped out while being lifted, and was picked again.
- v3, pub_L3_06: the bottle that the gripper hit in v2 is picked (6/6).
- v3, pub_L3_03: the 46 x 63 mm block is grasped with the fingers 87.7 mm apart (more than their 70 mm opening: an
  anomalous grasp, to be analysed) and ends outside the bin after the release.
- v3: the wrist camera measured the object at the first try in ~41 of ~57 refinements; when both tries fail, the
  3 cm clearance over the head's estimate avoids collisions.
- v3: false detections near the robot's base (x ~0.00-0.06 m) are still approached until they are out of reach:
  time lost, no object lost.
