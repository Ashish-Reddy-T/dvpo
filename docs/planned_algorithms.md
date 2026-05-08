Here is the complete, algorithmic breakdown of the SOTA pipeline we discussed. This completely replaces the traditional SLAM/Occupancy Grid baseline with a modern, deep-learning-centric architecture tailored for an offloaded-compute setup.

### 1. Perception & Odometry (The "Where am I?" Layer)

**Goal:** Extract continuous, reliable motion and depth from a bouncy, compressed monocular feed, even on textureless walls.

- **Primary Algorithm:** **DROID-SLAM** (Deep Recurrent Optical Flow Odometry).
- **Underlying Network:** **RAFT** (Recurrent All-Pairs Field Transforms). Instead of extracting corner features (like ORB), RAFT computes a dense, pixel-by-pixel optical flow field between pairs of images.
- **State Estimation:** **ConvGRU** (Convolutional Gated Recurrent Unit). This recurrent network iteratively refines the camera pose and depth map by "learning" how to update its estimates based on the optical flow and the system's confidence in that flow.
- **Backend Optimization:** **Dense Bundle Adjustment (DBA)**. Unlike traditional SLAM which optimizes a sparse web of points, DROID applies a Levenberg-Marquardt solver over the entire dense flow field, heavily weighting the pixels the ConvGRU is confident about and ignoring the blurry/noisy ones.

### 2. Semantic Mapping (The "What is around me?" Layer)

**Goal:** Build an environment representation that understands objects and pathways, not just "obstacles."

- **Primary Representation:** **Open-Vocabulary 3D Scene Graph** (e.g., ConceptGraphs).
- **2D Segmentation:** **SAM 2** (Segment Anything Model 2). Runs on incoming keyframes to generate class-agnostic, zero-shot instance masks (it groups pixels into "objects" or "regions" without needing to know their names beforehand).
- **3D Fusion & Registration:** **Colored ICP** (Iterative Closest Point) or **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise). These algorithms take the 2D masks, project them into 3D space using the depth from DROID-SLAM, and cluster them. If the rover sees a wall from two different angles, DBSCAN merges those observations into a single "Wall Node" in the graph.

### 3. Target Localization (The "Where is the goal?" Layer)

**Goal:** Match the provided target image to a location in the map.

- **Embedding Algorithm:** **SigLIP** (Sigmoid Loss Image-text Pre-training) or **OpenCLIP**.
- **The Process:** Each 3D node in your scene graph is encoded into a high-dimensional semantic vector using SigLIP. When you receive the target image, it is also encoded. You then use **Cosine Similarity** to find the graph node whose embedding most closely matches the target.
- **Spatial Reasoning & Debugging:** Standard Vision-Language Models often suffer from a systematic loss of spatial structure when trying to map a 2D image directly to physical space. By grounding the search strictly within the discrete nodes of your scene graph, you inherently prevent this spatial reasoning failure. Furthermore, if the system misallocates attention over the image tokens during the retrieval task, you can directly apply mechanistic interpretability techniques to the network. By analyzing the attention heads between the graph nodes, you can establish a structured causal story of exactly _why_ the model selected the wrong node, completely bypassing trial-and-error debugging.

### 4. Path Planning (The "How do I get there?" Layer)

**Goal:** Find the optimal route to the target node.

- **Primary Algorithm:** **A\* Search on a Topological Graph**.
- **The Difference:** You are no longer running A* over a massive, pixelated 2D occupancy grid where the rover grazes walls. You are running A* over the semantic graph edges. The "nodes" are safe, explorable regions (like the center of a corridor), and the edge weights are the Euclidean distances (derived from DROID's trajectory) between them. This practically guarantees the "+20 optimal path" bonus because the topological path inherently avoids structural bottlenecks.

### 5. Motion Control (The "Drive the motors" Layer)

**Goal:** Execute the path smoothly while handling the 1–1.5 second network latency inherent to the EarthRover Mini+.

- **Primary Algorithm:** **MPPI** (Model Predictive Path Integral Control).
- **The Process:** Instead of a basic proportional controller that reacts to current errors (which fails under high latency), MPPI is a sampling-based predictive controller. It simulates thousands of potential control sequences (rollouts) into the future using a dynamic model of the rover. It evaluates each rollout against the path and the scene graph, and sends the single optimal sequence of motor commands over the network.
- **Fallback:** If MPPI is too computationally heavy for your host machine alongside DROID-SLAM, a heavily tuned **Pure Pursuit** algorithm operating in a "stop-and-go" command buffering mode is the mathematically sound alternative.

### 6. Telemetry & Data Logging (The Silent Backbone)

Because this pipeline relies entirely on an offloaded-compute model, streaming high-frequency IMU data and dense optical flow requires robust, real-time tracking to ensure frames aren't dropping. Utilizing a distributed tracing framework like OpenTelemetry to route your metrics to a structured backend (such as Databricks or Firebase) will give you the exact latency visibility needed to synchronize the DROID-SLAM poses with the motor execution commands.
