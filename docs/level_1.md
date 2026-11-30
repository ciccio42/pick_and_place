# Level 1 Solution
Questions:
1. The objects positions and scenes are fixed?
    - For each level there are different scene initialization files
    - We can access directly to the sim object position. However, with this solution we do not use the **visual perception at all**.
    - **Assume that we do not have access to the object positions**
2. Scene Analysis. 
    - **Important**, all the objects are characterized by a single color. Moreover:
        - The bin is characterized by the biggest area
3. The luminosity is fixed across the scenes.
    
    


# Perception Module
**Goal** - Localize objects in the scene:
* Idea #1: Canny-Edge on Depth.
* Idea #2: HSV filter on RGB image. This is the **simplest** solution. However, there are scenes where the object is not completely visible by the camera (the depth has a greater FOV),
* Idea #3: Point-Cloude, use  algoritm to remove the plane. Then, clustering algorithms to localize objects.  

# Control Module
**Goal** - Implement the motion
- Defines three primitives (move, approach, pick, move) 
