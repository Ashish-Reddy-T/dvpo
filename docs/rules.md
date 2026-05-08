Introduction  
Autonomous driving usually involves complex systems and expensive equipment like lidar, but it doesn’t have to be. The NYU self-drive competition aims to demonstrate that autonomous driving can be achieved through inexpensive equipment (one camera) and simple systems (Earthrover Mini+).

Throughout the semester, you will develop your hardware and software solutions for this competition. You will start with a baseline solution (a really simple solution that solves the task using fundamental solutions) and continually improve it with new algorithms and strategies. During the semester, you can build your solution and compete at the end of the semester.

Competition Rules  
The competition is divided into two stages: exploration, navigation.   
You need to complete both exploration and navigation to receive a score. 

1. **Exploration Stage**: In this stage, you need to collect geometric information about an unknown maze using a monocular front-facing camera. The exploration can be autonomous or manual through teleoperation. You can manually explore the maze as many times as you want, but each additional exploration will result in a point deduction.  
2. **Navigation Stage**: In this stage, you need to reconstruct the map of the maze using data collected in the exploration stage and navigate the car to the target location. The navigation needs to be autonomous.  
3. **Bonus**: You can score bonus points for the points listed below:  
* Score Metric

| Item |  | Points |
| ----- | :---- | :---- |
|  **Exploration** (5 min max) | Complete exploration in a single traversal | \+20 |
|  |      (every additional traversal) | \-5n(traversals) |
|  | Exploration takes less than 4 minutes | \+20 |
|  |      (every additional minute taken) | \-1.5add.\_minutes\_taken |
|  **Navigation** (3 min max) | Match the target image | \+ 30 |
|  | Reach the target within 3 minute | \+30 |
|  |      (every additional minute taken) | \-2add.\_minutes\_taken |
|  | Collision with walls (shift location by \>1cm) | \-2\*n(collision) |
|  **Bonus**  | Retrieve objects from the target image using foundation models to improve perception. | \+20 |
|  | Obtain a colored point cloud of the maze | \+20 |
|  | Navigating using the optimal path | \+20 |
|  | Fully autonomous exploration | \+20 |
|  | Creating a visual map of the maze | \+20 |
| **Full score (base \+ bonus)** |  | 100+bonus |


