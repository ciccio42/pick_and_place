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
* Idea #1: Canny-Edge on Depth. The main problem here is that the depth is noise on the boarder. We can solve this problem with openening and closin filters.
* Idea #2: HSV filter on RGB image. This is the **simplest** solution. However, there are scenes where the object is not completely visible by the camera (the depth has a greater FOV),
* Idea #3: Point-Cloude, use  algoritm to remove the plane. Then, clustering algorithms to localize objects.  

# Control Module
**Goal** - Implement the motion
- Defines three primitives (move, approach, pick, move) 
- About the pick phase there is no assumption on the order. The robot can pick the in the list and the continue untill all objects are picked. One reasonable approach is to pick the object that is nearest to the bin. In this way we avoid collision during motion.