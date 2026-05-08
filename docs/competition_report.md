# Autonomous Maze Navigation: Competition Strategy & Technical Report

**Team: Self-Drive — NYU**
**Date: April 3, 2026**
**Prepared for: FrodoBots Earth Rover Challenge**

---

## 1. Competition overview

The challenge requires an Earth Rover to autonomously navigate an unknown maze environment, locate a target specified by a reference image, and drive to that target with minimal collisions. The rover must accomplish this without any prior map or GPS signal.

### 1.1 What we are given

- **Monocular camera**: A single front-facing RGB camera providing a 2D video stream. This is our primary perception sensor.
- **IMU (Inertial Measurement Unit)**: A 9-DOF sensor providing acceleration at 100Hz, gyroscope at 1Hz, and magnetometer at 1Hz. This gives us motion and orientation information.
- **Wheel RPM data**: Rotational speed readings from the four wheels, useful for estimating distance traveled and turning.
- **A target image**: A reference photograph of the goal location that the rover must find and navigate to.
- **Baseline code**: Keyboard teleoperation, data logging during exploration, and an offline image-based navigation baseline.

### 1.2 What we are not given

- **No GPS**: The rover has no access to any global positioning system. It cannot know its absolute position in the world. Every estimate of "where am I" must be derived from onboard sensors alone.
- **No prior map**: The maze layout is completely unknown. The rover cannot plan a path before it starts moving — it must build spatial understanding on the fly.
- **No depth sensor**: There is no LiDAR, stereo camera, or structured light sensor. Depth must be inferred from 2D images, which is fundamentally ambiguous without additional information.

### 1.3 Evaluation metric — LPIPS

The competition uses LPIPS (Learned Perceptual Image Patch Similarity) to evaluate how well the rover has reached the target. LPIPS passes two images through a pretrained neural network (such as AlexNet), extracts intermediate feature maps, and computes a weighted distance between them. A lower LPIPS score means the rover's camera view is perceptually closer to the target image. This metric aligns much more closely with human visual judgment than pixel-level comparisons like MSE or SSIM — two images can have very different raw pixels but look nearly identical to a human, and LPIPS captures that.

### 1.4 The fundamental challenge

The rover faces a chicken-and-egg problem. To plan a path to the target, it needs a map. To build a map, it needs to know where it is. To know where it is, it needs a map. This circular dependency is the core of the SLAM (Simultaneous Localization and Mapping) problem, and solving it is the foundation upon which everything else — exploration, target identification, path planning, obstacle avoidance — depends.

---

## 2. The autonomy pipeline

The full system decomposes into a sequential pipeline where each stage feeds the next:

**Perception → Motion Estimation → Mapping → Target Localization → Path Planning → Motion Control**

Each stage addresses a distinct subproblem, and failures in earlier stages cascade downstream. A poor map leads to bad planning. Bad planning leads to collisions. This is why getting the foundation right matters more than optimizing any single component.

---

## 3. Perception and motion estimation

### 3.1 Why we need Visual SLAM

SLAM is the general problem of simultaneously building a map and localizing within it. "Visual SLAM" specifically means using a camera as the primary sensor. The reason Visual SLAM gets its own designation is that camera data is fundamentally different from sensors like LiDAR. A LiDAR directly measures depth — it emits a laser pulse, measures the return time, and gives you an exact distance. A monocular camera gives you a flat 2D projection of the 3D world. There is no direct depth information whatsoever.

This means Visual SLAM must perform extra computational work to recover 3D structure from 2D images. Depth is inferred through triangulation: the same feature observed from two different camera positions produces parallax (the feature shifts more in the image when it is closer). By tracking how features move across consecutive frames as the rover drives, the system can triangulate the 3D position of each feature and simultaneously estimate the camera's trajectory.

However, monocular triangulation has an inherent scale ambiguity. The system can tell that the geometry is consistent — "these walls are twice as far apart as those walls" — but it cannot determine whether the maze is 2 meters across or 20 meters across. The absolute metric scale is unrecoverable from images alone.

### 3.2 Why we need the IMU

The IMU resolves the scale ambiguity. Its accelerometer measures linear acceleration in real physical units (m/s²), which anchors the visual estimates to the real world. Beyond scale, the IMU provides several critical capabilities:

- **Bridging visual gaps**: When the camera sees a featureless wall, a motion-blurred frame during a fast turn, or temporarily loses tracking, the IMU continues providing motion estimates. It fills in the dead time between reliable visual observations.
- **Gravity reference**: The accelerometer always senses Earth's gravitational field (9.81 m/s² downward), providing an absolute reference for which direction is "up." This constrains the roll and pitch of the rover's orientation estimate, preventing the map from gradually tilting.
- **Heading reference**: The magnetometer provides a compass heading relative to magnetic north. While noisy and susceptible to local interference (metal objects, electronics), it provides a weak but useful absolute heading constraint that prevents the yaw estimate from drifting over long trajectories.
- **High-frequency motion prediction**: At 100Hz, the accelerometer captures fast dynamics that the camera (typically 20-30 FPS) would miss. This helps predict where features will appear in the next image frame, making the visual feature matching faster and more robust.

### 3.3 Visual odometry — the frame-to-frame engine

Visual odometry is the process of estimating the rover's motion between consecutive camera frames. It is the workhorse of the SLAM frontend. The process works as follows:

1. **Feature extraction**: Algorithms like ORB (Oriented FAST and Rotated BRIEF) scan each image and identify distinctive points — corners, edges, blobs — that are likely to be recognizable in subsequent frames. Each feature is described by a compact numerical descriptor (a binary string for ORB) that encodes its local appearance.

2. **Feature matching**: For each new frame, the extracted features are compared against those from the previous frame using descriptor similarity. Good matches indicate the same physical point observed from two viewpoints. Outlier rejection (typically RANSAC) removes false matches that would corrupt the motion estimate.

3. **Motion estimation**: Given a set of matched feature pairs and (optionally) the IMU's prediction of motion, the system solves for the camera's rotation and translation between the two frames. With a monocular camera, this is done via the essential matrix (which encodes the geometric relationship between two views).

4. **Triangulation**: Once the relative camera motion is known, matched features observed from both positions can be triangulated into 3D points. These points become landmarks in the growing map.

### 3.4 Why ORB-SLAM3

ORB-SLAM3 is the recommended SLAM system for our baseline because it directly addresses our sensor configuration. It supports monocular visual-inertial operation (camera + IMU), which is exactly what we have. It packages four critical capabilities into a single integrated system:

- **Tracking**: Real-time camera pose estimation against the current map.
- **Local mapping**: Adding new landmarks, removing outliers, running local bundle adjustment to refine recent poses and points.
- **Loop closure**: Detecting when the rover revisits a previously seen location and correcting the accumulated drift.
- **Multi-map handling**: If tracking is lost (e.g., the rover enters a completely new area), ORB-SLAM3 can start a new local map and later merge it with existing maps when a connection is found.

Alternative systems worth considering if ORB-SLAM3 proves problematic include VINS-Mono/VINS-Fusion (specifically designed for visual-inertial estimation, often more robust in practice), OpenVSLAM, and RTAB-Map.

### 3.5 Bundle adjustment — the global optimizer

Bundle adjustment is the mathematical core of SLAM's backend. The name refers to "bundles of light rays" — the rays from 3D points through camera lenses to image pixels.

The problem: the frontend estimates each camera pose incrementally ("I moved roughly this much from frame N to frame N+1"). Small errors in each estimate compound over time — after hundreds of frames, the accumulated drift can be substantial, causing the map to be geometrically inconsistent.

Bundle adjustment fixes this by setting up a single large optimization problem. For every observation (feature X seen from camera pose Y at pixel location (u,v)), the system can predict where that feature should appear given the current estimates of the camera pose and the feature's 3D position. The difference between the predicted and actual pixel location is the reprojection error. Bundle adjustment simultaneously adjusts all camera poses and all 3D point positions to minimize the total reprojection error across all observations.

This is a nonlinear least-squares problem, typically solved with the Levenberg-Marquardt algorithm. It is computationally tractable despite its size because the Jacobian matrix is sparse — each observation involves only one camera and one 3D point, so most partial derivatives are zero. The Schur complement trick exploits this sparsity by eliminating the (many) 3D point variables algebraically, solving a much smaller system over camera poses, and then back-substituting to recover point positions.

In practice, SLAM systems run two forms of bundle adjustment. Local bundle adjustment optimizes only the most recent keyframes and their associated landmarks — this runs frequently and keeps the local map accurate without excessive computation. Global bundle adjustment optimizes the entire trajectory and map — this runs after loop closure detection to distribute the correction across the full history.

### 3.6 Loop closure — correcting long-range drift

Even with bundle adjustment, drift accumulates over long trajectories. Loop closure is the mechanism that detects when the rover returns to a previously visited location and uses that recognition to correct the entire trajectory.

The detection step typically uses a bag-of-visual-words approach: each keyframe's features are quantized into a compact vocabulary, producing a signature that can be efficiently compared against all previous keyframes. When a match is found, geometric verification confirms that the two views are genuinely of the same place (not just visually similar). The confirmed match adds a strong constraint to the pose graph — "the current pose and that historical pose are at the same physical location" — and global bundle adjustment re-optimizes the graph, spreading the accumulated drift correction across the entire trajectory.

In a maze environment, loop closure is particularly valuable because the rover will frequently revisit corridors and intersections. Each revisit is an opportunity to refine the map.

---

## 4. Map representation

### 4.1 Why the sparse SLAM map is insufficient

ORB-SLAM3 produces two things: a camera trajectory (sequence of poses) and a sparse 3D point cloud (the triangulated landmarks). While geometrically accurate, this representation is inadequate for navigation. The sparse points tell you where features exist but not where free space is. A navigation planner needs to know "can the rover drive through this cell?" — which requires understanding both where obstacles are and where they aren't.

### 4.2 Occupancy grid mapping

An occupancy grid discretizes the environment into a 2D grid of cells, where each cell has a probability of being occupied (obstacle), free (drivable), or unknown (not yet observed). Since our maze is essentially flat ground with vertical walls, a 2D grid is sufficient — we project the 3D information onto the ground plane.

The construction process:

1. **Back-projection**: For each keyframe, take the camera pose (from SLAM) and the observed image features or estimated depth. Project image points into 3D using the known camera intrinsics and estimated depth.

2. **Ray casting**: For each projected 3D point, trace a ray from the camera origin through the point. Cells along the ray between the camera and the point are marked as free (the ray traveled through them without hitting anything). The cell at the point itself is marked as occupied (something reflected light back to the camera there).

3. **Probabilistic updating**: Each new observation updates cell probabilities using a log-odds formulation. Multiple consistent observations increase confidence; contradictory observations (noise, dynamic objects) are averaged out. Over time, frequently observed cells converge to either clearly free or clearly occupied.

### 4.3 Dense depth estimation with DepthAnything

The sparse features from ORB-SLAM produce a patchy occupancy grid — thin obstacles might be missed, and large textureless regions (blank walls, uniform floors) have no feature points at all. DepthAnything (a monocular depth estimation network) can produce dense, per-pixel depth maps from single images, dramatically improving grid density.

However, there are important caveats. DepthAnything's depth predictions are typically relative rather than metric — it correctly orders "nearer" and "farther" but may not give accurate absolute distances. The metric depth variants (DepthAnything V2 metric) improve this but are still less precise than triangulation-based estimates. Additionally, running a neural network per frame is computationally expensive and may be too slow for real-time use given the rover's limited edge compute and network latency.

The recommended hybrid approach: use ORB-SLAM3 for pose estimation and trajectory (it handles this well and is computationally lightweight), but augment the sparse point cloud with DepthAnything's dense depth to build a richer occupancy grid. SLAM handles "where am I" and DepthAnything handles "what's around me in detail." The SLAM trajectory provides the metric scale reference that DepthAnything lacks, so the dense depth maps can be scaled and aligned using the SLAM poses before being projected into the grid.

### 4.4 Semantic mapping (optional enhancement)

Beyond pure geometry, semantic understanding of the scene can improve navigation. A semantic mapping layer assigns object labels to regions of the image — "wall," "floor," "obstacle," "doorway" — using models like YOLO for detection or SAM (Segment Anything Model) for segmentation. These labels can be projected into the occupancy grid to create a semantic costmap where, for example, "doorway" cells have lower traversal cost than "near-wall" cells, and "obstacle" cells are impassable.

This is an enhancement rather than a baseline requirement, but it can meaningfully improve navigation quality in complex environments.

---

## 5. Exploration strategy

### 5.1 The exploration phase

Before the rover can navigate to the target, it must explore the maze to build a map and collect visual data. During this phase, the rover doesn't know where the target is — it needs to see as much of the environment as possible to maximize the chance of having captured the target location.

### 5.2 Frontier-based exploration

The occupancy grid naturally defines three cell types: free, occupied, and unknown. The boundaries between known free space and unknown space are called frontiers. These represent the edges of the explored region — places where the rover could drive to and potentially see new territory.

Frontier-based exploration works as follows:

1. **Identify frontiers**: Scan the occupancy grid for clusters of unknown cells adjacent to free cells. Each cluster is a frontier.
2. **Score frontiers**: Rank frontiers by some heuristic. Common choices include nearest frontier (minimizes travel time), largest frontier (maximizes expected information gain), or a weighted combination.
3. **Navigate to the best frontier**: Plan a path through free space to the selected frontier using A* or similar.
4. **Arrive and observe**: Upon reaching the frontier, the camera captures new observations, SLAM processes them, and the occupancy grid expands.
5. **Repeat**: With the updated map, identify new frontiers and continue until the maze is sufficiently explored or the target is found.

### 5.3 Interleaving exploration with target search

Rather than fully exploring the entire maze before searching for the target, the system should periodically check whether any collected keyframes match the target image. After each exploration waypoint:

1. Encode the target image and recent keyframes with the retrieval method (see Section 6).
2. If a strong match is found, switch from exploration mode to goal navigation mode.
3. If no match, continue exploring.

This interleaving avoids wasting time exploring regions far from the target when a match has already been found.

---

## 6. Target localization — finding the goal

### 6.1 The image retrieval problem

The competition provides a target image and the rover must navigate to the location where that image was taken (or a perceptually similar viewpoint). This is fundamentally an image retrieval problem: given a query image (the target), find the most similar image from a database (the keyframes collected during exploration).

### 6.2 Feature-based matching (ORB)

The simplest approach: extract ORB features from both the target image and each keyframe, then count the number of good matches. The keyframe with the most matches is the best candidate. This is purely geometric — it looks for identical corner patterns.

Limitations: ORB matching is sensitive to viewpoint changes, lighting differences, and partial occlusions. If the target image was taken from a slightly different angle than the rover's exploration keyframes, the number of matches drops sharply.

### 6.3 Semantic embedding retrieval (CLIP/SigLIP)

A more robust approach uses learned visual embeddings. Models like CLIP (Contrastive Language-Image Pre-training) or SigLIP (Sigmoid Loss Image-text Pre-training) encode images into high-dimensional embedding vectors that capture semantic content rather than pixel-level details.

The pipeline:

1. During exploration, encode each keyframe into an embedding vector using CLIP or SigLIP.
2. When the target image is received, encode it the same way.
3. Compute cosine similarity between the target embedding and all keyframe embeddings.
4. The keyframe with the highest similarity is the best match. Its associated SLAM pose becomes the goal location.

Why this is better: semantic embeddings understand that two images show "the same scene" even when the exact pixels differ due to viewpoint, lighting, or minor occlusions. Since the competition metric (LPIPS) is itself perceptual, using a perceptual retrieval method aligns well with the evaluation.

SigLIP may have a slight edge over CLIP for this task because it uses a sigmoid loss trained on individual image-text pairs rather than CLIP's contrastive batch loss, making its similarity scores more calibrated for pairwise comparison.

### 6.4 Direct LPIPS comparison

Since LPIPS is the evaluation metric, it could also be used directly for retrieval — compute the LPIPS distance between the target image and every keyframe, then select the keyframe with the lowest distance. This guarantees alignment with the evaluation metric but is computationally expensive (requiring a forward pass through AlexNet or VGG for every comparison). It is best suited as a refinement step: first narrow candidates using CLIP/SigLIP (which is fast), then re-rank the top-K candidates using LPIPS (which is precise but slow).

---

## 7. Path planning

### 7.1 A* search

Once the target location is identified as a cell in the occupancy grid and the rover's current position is known from SLAM, path planning reduces to finding the shortest collision-free path through the grid.

A* is the standard choice. It combines Dijkstra's algorithm (which explores cells by actual cost from the start) with a heuristic estimate of remaining distance to the goal. The evaluation function for each cell is:

**f(n) = g(n) + h(n)**

Where g(n) is the actual cost from the start to cell n, and h(n) is the heuristic estimate from n to the goal (typically Euclidean distance). If the heuristic never overestimates the true cost (admissible), A* guarantees the shortest path.

In the occupancy grid context: free cells are traversable (cost = distance), occupied cells are impassable (infinite cost), and unknown cells can be treated as impassable (conservative) or slightly penalized (if the rover should prefer known paths but can explore if necessary).

### 7.2 Costmap inflation

Raw A* on a binary occupancy grid can produce paths that graze walls — technically collision-free but dangerously close. Costmap inflation adds a gradient of increasing cost around obstacles: cells immediately adjacent to occupied cells have high cost, cells slightly further have moderate cost, and cells well clear of obstacles have minimal cost. This naturally pushes planned paths toward the center of corridors, providing safety margin without requiring explicit clearance constraints.

### 7.3 Replanning

The map is not static — it improves as the rover makes new observations. The planner should periodically recompute the path using the latest occupancy grid, especially when newly observed obstacles block the current planned route. A simple approach: replan every N steps or whenever the current path intersects newly discovered occupied cells.

---

## 8. Motion control

### 8.1 Path following

The path planner outputs a sequence of waypoints (grid cells) from the current position to the goal. The motion controller converts these into actual motor commands (wheel velocities).

For the baseline, a simple proportional controller on heading error is sufficient:

1. Compute the bearing from the rover's current position to the next waypoint.
2. Compute the heading error (difference between current heading and desired bearing).
3. Set turning rate proportional to heading error — large error means sharp turn, small error means gentle correction.
4. Drive forward at a fixed speed when heading error is small, slow down or stop when it's large.

This is not optimal but it works and is easy to debug. More sophisticated controllers (pure pursuit, MPC, MPPI) can be substituted later as upgrades.

### 8.2 Reactive obstacle avoidance

The planned path assumes the map is correct, but the map may be incomplete or slightly inaccurate. A reactive layer provides a safety net:

- **Proximity detection**: If features in the camera image are expanding rapidly (high optical flow in the center), something is getting close fast. Slow down or stop.
- **DepthAnything fallback**: If dense depth estimation is available, directly check if any depth measurement in the forward driving corridor is below a safety threshold.
- **Emergency stop**: If any sensor indicates imminent collision, override the planner and stop. It's always better to stop and replan than to collide.

### 8.3 Handling network latency

The Earth Rover is controlled remotely, introducing 1-1.5 seconds of round-trip latency between sending a command and seeing its effect. For autonomous operation, this matters primarily for the control loop's responsiveness.

Mitigations:

- **Stop-and-go execution**: Drive to a waypoint, stop, wait for fresh sensor data, update the map, plan the next segment, then drive again. This is slower but avoids acting on stale information.
- **Command buffering**: Instead of sending individual velocity commands, send short trajectory segments (e.g., "drive forward 0.5m then turn left 30°"). The rover executes the segment while the next one is being computed.
- **IMU-based dead reckoning during transit**: Between command updates, use the IMU to maintain a rough estimate of the rover's motion, even if camera data is delayed.

For the baseline, stop-and-go is the safest approach. Speed optimization can come later.

---

## 9. Recommended implementation plan

### Phase 1 — Data collection and offline validation

**Goal**: Verify that SLAM works on real maze data before attempting any autonomy.

1. Use the provided keyboard teleoperation baseline to manually drive through the maze.
2. Record all sensor streams: camera frames, IMU data, wheel RPM, timestamps, control inputs.
3. Run ORB-SLAM3 in visual-inertial mode offline on the recorded data.
4. Evaluate: does it produce a reasonable trajectory and sparse map? Are there tracking failures? Does loop closure fire when revisiting locations?
5. If ORB-SLAM3 struggles, try VINS-Mono/VINS-Fusion as a backup.

**Why this first**: Each subsequent component depends on SLAM working. Validating it offline with recorded data is zero-risk — if it fails, you haven't wasted time building other components that depend on it.

### Phase 2 — Occupancy grid construction

**Goal**: Convert SLAM output into a navigable map.

1. Take the sparse point cloud and trajectory from Phase 1.
2. Project 3D points onto a 2D grid using ray casting.
3. Visualize the grid. Does it look like the maze? Are corridors clearly free? Are walls clearly occupied?
4. Optionally augment with DepthAnything dense depth for better coverage.

**Why this second**: The occupancy grid is the representation that all downstream components (exploration, planning, control) operate on. If the grid is garbage, nothing else matters.

### Phase 3 — Target image retrieval

**Goal**: Given a target image and collected keyframes, identify the goal location.

1. Encode all exploration keyframes with CLIP or SigLIP embeddings.
2. Encode the target image.
3. Find the best match by cosine similarity.
4. Verify: does the matched keyframe's pose correspond to a sensible location in the occupancy grid?
5. Optionally refine the top candidates with LPIPS comparison.

**Why this third**: This is a standalone component that can be tested independently using the Phase 1 data and any arbitrary target image.

### Phase 4 — Path planning

**Goal**: Plan a collision-free path from any position to the target.

1. Implement A* on the occupancy grid from Phase 2.
2. Add costmap inflation around obstacles.
3. Test with various start/goal pairs. Do the paths look reasonable? Do they avoid walls with adequate clearance?

### Phase 5 — Basic autonomy (stop-and-go)

**Goal**: Close the loop — the rover drives itself.

1. Connect SLAM (running live), occupancy grid updates, and A* planning.
2. Implement the simple proportional path follower.
3. Use stop-and-go execution: drive one segment, stop, update, replan, repeat.
4. Test in the maze. Does the rover reach known locations without collisions?

### Phase 6 — Full pipeline integration

**Goal**: End-to-end autonomous target finding.

1. Add frontier-based exploration for the initial exploration phase.
2. Interleave exploration with target image retrieval checks.
3. Upon finding a match, switch to goal navigation.
4. Test the complete pipeline: exploration → target localization → path planning → navigation.

### Future enhancements (beyond baseline)

- Semantic mapping with YOLO/SAM for richer environment understanding.
- Learned depth estimation (DepthAnything V2 metric) for denser, more accurate occupancy grids.
- Learning-based planning where a policy network directly predicts actions from observations, bypassing explicit mapping and planning.
- Visual-language navigation using models that can interpret instructions like "find the red door at the end of the corridor."
- More sophisticated controllers (MPC, MPPI) for smoother, faster path execution.
- Foundation model navigation where a generalist vision-language-action model handles the entire pipeline end-to-end.

---

## 10. Risk assessment and mitigation

| Risk | Impact | Mitigation |
|---|---|---|
| SLAM tracking loss in featureless corridors | Map breaks, rover is lost | IMU provides motion continuity; ORB-SLAM3 multi-map can recover; ensure adequate lighting |
| Scale drift in monocular estimation | Map geometry distorts over time | Visual-inertial fusion with IMU anchors metric scale; loop closure corrects accumulated drift |
| Target image not matched to any keyframe | Rover cannot find the goal | Ensure thorough exploration coverage; use semantic embeddings (CLIP/SigLIP) which are robust to viewpoint changes |
| Network latency causes stale control | Collisions, overshooting waypoints | Stop-and-go execution; command buffering; conservative speed limits |
| Occupancy grid too sparse for safe planning | Paths graze or hit undetected obstacles | Augment with DepthAnything dense depth; use costmap inflation; add reactive obstacle avoidance layer |
| Computational constraints on rover | Cannot run all components in real time | Offload heavy computation to remote server; run SLAM and planning remotely, send motor commands to rover |

---

## 11. Summary

The competition reduces to a sequence of well-defined subproblems: perceive the environment (Visual SLAM with camera + IMU), represent it usefully (occupancy grid), find the target within it (image retrieval with semantic embeddings), plan a route (A*), and execute that route safely (proportional controller + reactive avoidance). Each component has mature, well-understood solutions. The key to success is not brilliance in any single component but reliable integration across all of them — a working end-to-end system, even a simple one, is worth more than a perfect component that isn't connected to anything. Build the baseline first, verify each stage independently, then upgrade incrementally.
