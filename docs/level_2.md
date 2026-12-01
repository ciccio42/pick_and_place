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

The release adapts to the box measured by the head camera in each scene (rim height, inner side) and to what is
already in it:

- **Box contents:** measured by the head camera after each grasp (points 2 cm inside the inner walls; an empty box
  reads at most 3.8 mm above its floor). The lift goes above the highest content too.
- **Release point:** 3x3 grid within `inner side / 2 - 40 mm (open fingers) - 10 mm` of the centre; the first object
  goes to the centre, the next ones to the slot with the lowest contents under the object (within 45 mm), then the
  farthest from the objects already released.
- **Release height (object's bottom):** `max(contents + 15 mm, rim - RELEASE_BELOW_RIM)`, never above the rim; the
  gripper's body (60 mm above the TCP) always stays 1 cm above the rim.
- **Descent into the box:** gripper as vertical as reachable.

`RELEASE_BELOW_RIM` sweep (level 2, 36 releases):

| `RELEASE_BELOW_RIM` | In the box | Upright (or balls) | Gripper - placed objects | Held - placed objects | Box contacts |
|---|---|---|---|---|---|
| 0.08 | 36/36 | 31 | 5 | 10 | 1 |
| 0.05 | 36/36 | 33 | 2 | 7 | 0 |
| 0.03 | 36/36 | 33 | 3 | 7 | 0 |
| **0.015 (chosen)** | **36/36** | **34** | **2** | **5** | **0** |
| 0 | 35/36 | 29 | 0 | 5 | 0 |

Compared with the first release (rim-based only): 33/36 → 36/36 in the box, 30 → 34 upright.
Level 1 with the same rules: 40/40 in the tray, 39 upright.

Note: in the empty box a low object is released 1.5 cm below the rim and drops ~8-9 cm to the floor.
