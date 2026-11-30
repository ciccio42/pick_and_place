# Level 2 Solution

## Questions

1. What are the box dimentions? The box has varying dimension:
    - Height: 106–116 mm (level 1: 40mm)
    - Internal side: 148–158 mm (level 1: 260 mm)
2. Does the perception performed for level 1 work also for level 2? **Yes** (see below).
3. Is the top-down pick-place task valid? The highest bottle is 169.4 mm (Lv.3). After the pick the object is lifted up to 190 mm above the table. There 
are 20,6 mm available to avoid collision.  

## Perception on level 2

| Scene | Box found | Objects found / present | Of which by depth only | False objects |
|---|---|---|---|---|
| pub_L2_00 | yes | 3/3 | 0 | 0 |
| pub_L2_01 | yes | 3/3 | 0 | 0 |
| pub_L2_02 | yes | 5/5 | 1 | 0 |
| pub_L2_03 | yes | 3/3 | 0 | 0 |
| pub_L2_04 | yes | 3/3 | 0 | 0 |
| pub_L2_05 | yes | 3/3 | 0 | 0 |
| pub_L2_06 | yes | 5/5 | 0 | 0 |
| pub_L2_07 | yes | 3/3 | 0 | 0 |
| pub_L2_08 | yes | 5/5 | 0 | 0 |
| pub_L2_09 | yes | 3/3 | 0 | 0 |
| **Total** | **10/10** | **36/36** | **1** | **0** |

## Motion on level 2 (release not included)

Pick, lift and carry to over the box with the level 1 controller; the descent into the box and the release are not
part of this test.

| | Result |
|---|---|
| Objects carried to over the box | 36/36 |
| Contacts (gripper, wrist camera or held object with the box or other objects) | 0 |
| Held object's bottom above the box's rim while carrying | min 67 mm, median 75 mm |
| Closest held object - box while carrying | 63 mm |

The descent into the box and the release: see the next section.

## Release parametrized on the box

The release adapts to the box measured by the head camera in each scene (its rim height and inner side):

- **Release height (TCP):** `max(floor + 0.015 + hanging, rim + 0.01 - 0.06)`. The object's bottom goes 1.5 cm above the
  floor, but the gripper's body (60 mm above the TCP) stays 1 cm above the rim: only the fingers go into the box.
- **Release points:** within `inner side / 2 - 40 mm (open fingers) - 10 mm` of the centre: about 20-25 mm for the box,
  78 mm for the level 1 tray.
- **Descent into the box:** gripper as vertical as reachable.

| Level 2, 36 releases | Before | After |
|---|---|---|
| Objects in the box | 33/36 | **36/36** |
| Upright (or balls) | 30 | 33 |
| Gripper body - box contacts | 1 | **0** |
| Fingers - box contacts | 6 | 4 |
| Held object - box contacts | 9 | 7 |
| Contacts with objects already in the box | 24 | 25 |

Level 1 with the same rules: 40/40 in the tray.

Still open: the contacts with objects already in the box (it is narrow, and tall objects stick out above the rim).
