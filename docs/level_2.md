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

Still to check: the descent into the box and the release.
