# GitHub repos for the NYU Self-Drive SOTA pipeline

## Context

The team is building autonomous maze navigation for the FrodoBots EarthRover Mini+ (NYU Self-Drive competition). Current state of `nyu-earthrover/`: only the FrodoBots scaffolding exists — FastAPI + Agora WebRTC for video/RTM, keyboard teleop via `pynput`, HDF5 data logging, and a naive `examples/navigation.py` doing ORB+RANSAC frame matching to replay control commands. **No SLAM, no mapping, no planning, no learned perception is implemented.** Every algorithm in the SOTA design needs to be pulled in fresh.

### Actual environment (confirmed from photo)

The competition "maze" is an **open classroom**, not a walled labyrinth:
- **Targets**: ~8–10 picture frames (landscape photos) placed on the floor in a rough circle around the room. The robot must reach the specific frame matching a provided query image.
- **Obstacles**: A table + chairs cluster. No other major obstacles.
- **Floor**: Carpet. **Walls**: Cinder block + whiteboard + door — feature-rich, ideal for DPV-SLAM.
- **SAM 3 text prompts**: `"picture frame"`, `"table"`, `"chair"` (not "wall"/"doorway").
- **Path planning**: Trivial in open space — direct line to target frame, swerve around table cluster.

### Confirmed decisions
- **Stack**: SOTA deep-learning pipeline only
- **Compute**: cloud GPU server; latency to rover is the bottleneck
- **Pipeline mode**: exploration = data collection; reconstruction = offline; navigation = live
- **Calibration**: No checkerboard session. DA3-METRIC-LARGE outputs per-frame `.intrinsics` from exploration footage — this is used as the camera intrinsics source (averaged over keyframes).

Goal of this plan: enumerate every GitHub repo we will need to pull, what each one provides, license/compute notes, and where each plugs into the existing repo.

---

## Architecture (recap, for repo mapping)

```
Stage 1 — Exploration (live on rover, mostly existing teleop)
    ↓ HDF5 logs (frames + IMU + RPM + control)
Stage 2 — Offline reconstruction (cloud GPU, between competition stages)
    DPV-SLAM           →  per-frame poses (sparse map + loop closure)
    Depth-Anything-3   →  per-frame metric dense depth
                          (+ free per-frame intrinsics estimate as calibration sanity-check)
    SAM 3              →  text-prompted open-vocab masks
                          ("wall", "doorway", "obstacle", + target-image captions for the bonus)
    ConceptGraphs / Open3D Colored-ICP / DBSCAN
                       →  open-vocabulary 3D scene graph
    SigLIP             →  embed every node + the target image
    Cosine sim (+ LPIPS re-rank)
                       →  goal node = best-matching graph node
Stage 3 — Live navigation (cloud GPU + Agora command stream)
    DPV-SLAM (live mode) →  current pose / relocalization
    Topological A* on scene graph → waypoint sequence
    MPPI controller       → motor commands sent over Agora
```

---

## Required GitHub repositories

All repos below are canonical sources verified by web research. License, maintenance status, and GPU/VRAM notes are included where relevant.

### Layer 1 — Perception & odometry

| Algorithm | Repo | License / VRAM | Notes |
|---|---|---|---|
| **DPVO / DPV-SLAM** (primary) ✅ cloned | [princeton-vl/DPVO](https://github.com/princeton-vl/DPVO) — `REPOS/DPVO/` | MIT / **~3 GB VRAM** | Patch-based monocular VO from Princeton VL, same lineage as DROID. DPV-SLAM loop-closure mode is integrated — just set `LOOP_CLOSURE = True` in `REPOS/DPVO/dpvo/config.py:28`. Real-time on modest GPUs, lower cloud cost. **Install requires CUDA — must be built on the cloud Linux host, not macOS.** Entry point: `REPOS/DPVO/demo.py`. |
| **DROID-SLAM** (only if DPVO underperforms) | [princeton-vl/DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) | BSD-3 / 11+ GB VRAM | DROID's differentiator is its dense flow-field depth — but our pipeline gets dense depth from **DA3** anyway, so the upside is wasted on us. Keep as a fallback only if DPV-SLAM trajectories drift on our footage. |
| **SEA-RAFT** (preferred RAFT, optional) | [princeton-vl/SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT) | BSD-3 / GPU | ECCV 2024 successor to RAFT, 2.3× faster. Pull only if we want a standalone optical-flow signal (e.g., for reactive obstacle avoidance). DPVO already handles tracking internally. |
| **Depth Anything 3 (DA3-METRIC-LARGE)** ✅ cloned | [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) — `REPOS/Depth-Anything-3/` | Apache-2.0 (code + METRIC-LARGE weights) / 6–8 GB for ViT-L | Successor to DA2 — upgraded in every dimension. **DA3-METRIC-LARGE (0.35B, Apache-2) is the target model.** Output is a `Prediction` object with `.depth` (metric), `.extrinsics`, `.intrinsics`, `.conf` — the free per-frame intrinsics estimate is a bonus for calibration sanity-checking. **Avoid DA3-GIANT/LARGE-standard** (CC-BY-NC). NOT a drop-in for DA2 — different Python API (`Prediction` object vs raw array), but we're writing fresh code anyway. |

### Layer 2 — Semantic mapping

| Algorithm | Repo | License / VRAM | Notes |
|---|---|---|---|
| **SAM 3** (primary) ✅ cloned | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) — `REPOS/sam3/` | MIT (per `pyproject.toml`) / GPU | **Text-prompted open-vocabulary segmentation.** `set_text_prompt(prompt, state)` returns masks for *all* instances of a concept in one pass — no hand-crafted prompt pipeline. 848M parameters. Directly enables the **+20 "retrieve objects from target image using foundation models"** bonus. Inference: `build_sam3_image_model()` for keyframes, `build_sam3_video_predictor()` for video propagation. |
| **SAM 2** (fallback) | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) | Apache-2 / 4–8 GB | Visual-prompt only (points/boxes/masks). Keep as a fallback if SAM 3's text-grounded masks prove noisy, or for fine interactive mask refinement. |
| **ConceptGraphs** ✅ cloned | [concept-graphs/concept-graphs](https://github.com/concept-graphs/concept-graphs) | MIT / GPU | Reference open-vocab 3D scene-graph builder. **Assumes posed RGB-D.** Wiring: `(DPV-SLAM pose, DA3-METRIC-LARGE depth + conf, SAM 3 text-prompted masks)` → graph nodes. Budget ~1 week for that glue. |
| **Open3D** | [isl-org/Open3D](https://github.com/isl-org/Open3D) | MIT / CPU+GPU | `o3d.pipelines.registration.registration_colored_icp` for the colored ICP step; point-cloud utilities; visualization. `pip install open3d`. |

### Layer 3 — Target localization

| Algorithm | Repo | License | Notes |
|---|---|---|---|
| **OpenCLIP** | [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip) | MIT | Active, the de-facto OSS CLIP loader. `pip install open_clip_torch`. |
| **SigLIP (PyTorch path)** | HuggingFace `transformers` (`google/siglip-*` weights) | Apache-2 weights | SigLIP's "real" home is JAX (`google-research/big_vision`); for our PyTorch stack the HuggingFace `transformers` integration is the canonical PyTorch path. |
| **LPIPS** (re-ranker) | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | BSD-2 | `pip install lpips`. Use as a top-K re-ranker over SigLIP cosine — aligns with the competition metric. |

### Layer 4 — Planning

| Algorithm | Repo | License | Notes |
|---|---|---|---|
| **PythonRobotics** | [AtsushiSakai/PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) | MIT | Reference A* / pure-pursuit / frontier code, pure NumPy/SciPy. Crib algorithms; not a runtime dep. ~25k stars, very active. |
| **NetworkX** (no GitHub clone needed) | `pip install networkx` | BSD-3 | Topological A* over the scene graph is just `networkx.astar_path`. No new repo to vendor. |

### Layer 5 — Motion control

| Algorithm | Repo | License | Notes |
|---|---|---|---|
| **pytorch_mppi** | [UM-ARM-Lab/pytorch_mppi](https://github.com/UM-ARM-Lab/pytorch_mppi) | MIT / GPU-friendly | Recommended for prototyping. Same GPU as the perception models. |
| **Nav2 MPPI** (production reference) | [ros-navigation/navigation2 — `nav2_mppi_controller`](https://github.com/ros-navigation/navigation2/tree/main/nav2_mppi_controller) | Apache-2 | Runs at 50+ Hz on a 4th-gen i5 CPU. Reference for dynamics/cost design. We don't need to pull ROS2 in; just read it. |
| **Pure Pursuit fallback** | from PythonRobotics: `PathTracking/pure_pursuit/pure_pursuit.py` | MIT | Drop-in if MPPI tuning runs over budget. |

### Layer 6 — Calibration

| Tool | Repo | License | Notes |
|---|---|---|---|
| **OpenCV `calibrateCamera`** | already in `requirements.txt` (`opencv-python-headless`) | Apache-2 | Sufficient for monocular intrinsics. ~10 min checkerboard session. **Recommended primary path.** |
| **Kalibr** (only if IMU fusion later) | [ethz-asl/kalibr](https://github.com/ethz-asl/kalibr) | BSD-3 | Camera-IMU extrinsics + IMU noise model. Skip for the SOTA pipeline (visual-only) unless we add IMU later. |

### Layer 7 — Telemetry

| Tool | Repo | License | Notes |
|---|---|---|---|
| **OpenTelemetry Python** | [open-telemetry/opentelemetry-python](https://github.com/open-telemetry/opentelemetry-python) | Apache-2 | Trace SLAM-pose ↔ command-issued ↔ command-executed timestamps to debug Agora latency. `pip install opentelemetry-sdk opentelemetry-exporter-otlp`. |

### Repos explicitly NOT recommended (despite appearing in `competition_report.md`)

| Repo | Why skipped for SOTA-only stack |
|---|---|
| ORB-SLAM3 | Classical baseline; user chose SOTA only. (Also GPLv3, copyleft.) |
| VINS-Mono / VINS-Fusion | Same — classical visual-inertial; ROS1-centric; GPLv3. |
| RTAB-Map | RGB-D / stereo focused; we have monocular. |
| `openai/CLIP` | Stale reference; use OpenCLIP instead. |
| **Ultralytics YOLO** | **AGPL-3.0** — requires source disclosure for network-served software. NYU legal review needed if used. SAM 3 covers our segmentation needs without YOLO. |
| OpenVSLAM | Repo taken down in 2021 over license dispute; the maintained successor `stella-cv/stella_vslam` is classical-stack anyway. |

---

## Where each repo plugs into `nyu-earthrover/`

Existing entrypoints to preserve:
- `main.py` — FastAPI + Agora session brokerage. Unchanged.
- `browser_service.py` — Playwright video/IMU pipe. Unchanged.
- `examples/exploration.py` and `examples/utils/data_logger.py` — keep as the Stage 1 data-collection path.
- `examples/navigation.py` — supersede with the new live-navigation entrypoint, but keep the file as a reference baseline.

New top-level structure to add:

```
REPOS/                    # already cloned external repos
  DPVO/                   # DPV-SLAM (CUDA — build on cloud host)
  sam3/                   # SAM 3 (pip install -e ., macOS OK)
  Depth-Anything-3/       # DA3 (pip install -e ., macOS OK)
  Depth-Anything-V2/      # superseded by DA3, keep as reference
  concept-graphs/         # ✅ cloned: ConceptGraphs scene-graph builder

slam/                     # DPV-SLAM wrapper: consumes HDF5 logs → poses
mapping/                  # Scene-graph builder: DA3 depth + SAM 3 masks + Open3D → graph
retrieval/                # SigLIP target-image → graph node + LPIPS re-rank
planning/                 # networkx topological A* over the scene graph
control/                  # pytorch_mppi controller → /control endpoint
calibration/              # cv2.calibrateCamera intrinsics workflow → intrinsics.yaml
telemetry/                # OpenTelemetry exporters for latency tracing
```

The pip-installable ones (`open3d`, `open_clip_torch`, `transformers`, `pytorch-mppi`, `lpips`, `networkx`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp`) get added to `requirements.txt`. SAM 3 and DA3 are installed as editable packages from `REPOS/`.

---

## Critical gotchas

1. **DPV-SLAM has no native IMU fusion.** Scale recovery options, in order of recommended effort:
   - (a) **DA3-METRIC-LARGE** already outputs metric (absolute) depth — its scale anchors the map. Lowest effort, and it's already in the pipeline.
   - (b) **Wheel RPM odometry** as a post-hoc scale anchor — convert RPM → linear distance via wheel radius, fit a single scale factor. ~1 day.
   - (c) **Accept relative scale** — MPPI can operate on normalized commands since we follow a topological graph, not metric waypoints.
   - (d) **IMU pre-integration sidecar** via g2o/GTSAM — high effort, not recommended unless (a)–(c) fail.

2. **DPVO install requires CUDA.** `setup.py` uses `CUDAExtension` for `cuda_corr`, `cuda_ba`, and `lietorch_backends`. Cannot build on macOS — **must be compiled on the cloud Linux GPU host.** On macOS only Python-level imports are possible; any actual inference will throw a CUDA error.

3. **ConceptGraphs assumes posed RGB-D.** Wiring is `(DPV-SLAM pose, DA3-METRIC-LARGE depth + conf, RGB frame)` → ConceptGraphs. The DA3 `.conf` map (confidence per pixel) is valuable here — low-confidence depth pixels can be down-weighted in the 3D fusion step. Budget ~1 week.

4. **DA3 model weights license split.** Code (`pyproject.toml`) is Apache-2.0. Model weights: DA3-BASE/SMALL and DA3-METRIC-LARGE are Apache-2.0; DA3-GIANT/LARGE-standard are CC-BY-NC. **Only ever download DA3-METRIC-LARGE weights** for this competition.

5. **DPVO is sparse.** Patch-based tracking produces a sparse map, not a dense one. All dense-depth needs are served by DA3 — do not use DPVO's point cloud directly for scene-graph fusion.

6. **SAM 3 ↔ SigLIP text-encoder unification (optimization, not blocker).** SAM 3 ships with a shared text-image embedding space — the same encoder could replace SigLIP for *text → keyframe* queries. Explore after the baseline SOTA pipeline is running; for now keep them separate so each component can be verified independently.

---

## Calibration

No physical checkerboard session. The feature-rich classroom environment (textured walls, door frame, whiteboard) gives DA3-METRIC-LARGE enough signal to produce reliable per-frame `.intrinsics` estimates.

**Approach**: During offline reconstruction, average DA3's `.intrinsics` output across all keyframes from the exploration log → `calibration/intrinsics.yaml`. Feed into DPV-SLAM and the scene-graph projection step. Camera-IMU extrinsics skipped (visual-only stack).

---

## Verification (how to test after implementation)

1. **Calibration**: reprojection error from `cv2.calibrateCamera` < 0.5 px. Cross-check: DA3-METRIC-LARGE's per-frame `.intrinsics` output should be in the same ballpark as the checkerboard result.
2. **DPV-SLAM**: feed a recorded HDF5 log (on the cloud host with CUDA); visualize the trajectory in `DPViewer` or Open3D — corridors should show consistent loop-closed geometry.
3. **DA3 depth**: for a sample keyframe, render the `.depth` and `.conf` maps; metric values should match rough expected maze corridor widths (~0.5–2m). Low-confidence regions (textureless walls) should show clearly in `.conf`.
4. **SAM 3 + scene graph**: render the resulting graph in Open3D; node count should be in the 10s–100s, not 1000s (over-segmentation) or single digits (under-segmentation). Verify text prompts ("wall", "doorway") produce reasonable masks.
5. **Retrieval**: encode all graph nodes + a held-out target image; the top-1 cosine SigLIP match should land at the correct graph node on a manually inspected log.
6. **Planning**: `networkx.astar_path` from rover's current node to the target node returns a path; visualize it overlaid on the scene graph.
7. **MPPI**: replay a planned path in simulation (differential-drive model) with ~1.2 s latency injection; check the controller doesn't destabilize.
8. **End-to-end**: dry run on a known maze, score against the rubric in `docs/rules.md`.

---

## Decisions (resolved)

### 1. Wheel-RPM odometry → YES, use it as the scale anchor

Wheel RPM is already logged in HDF5 (`examples/utils/data_logger.py`). DPVO is purely visual and has no metric scale; wheel odometry resolves this for free.

Integration: after DPV-SLAM runs on the exploration log, derive meter-traveled per frame from `RPM × wheel_circumference / 60`. Fit a single global scale factor between the DPVO trajectory length and the odometry-derived distance using linear regression. Apply that scale factor to all DPVO poses before projecting into the scene graph. This is a ~50-line script and costs nothing in latency.

DA3's metric depth serves as a secondary scale check — if the wheel-derived scale and DA3 metric agree, we have high confidence.

### 2. Docker microservices on the cloud host

Two containers, split on the offline/online boundary:

```
┌─────────────────────────────────────────────────────────┐
│  RECONSTRUCTION container  (offline, runs between stages)│
│                                                         │
│  DPV-SLAM  →  poses                                     │
│  DA3       →  metric depth + intrinsics + conf          │
│  SAM 3     →  text-prompted masks                       │
│  ConceptGraphs + Open3D  →  scene_graph.pkl             │
│  SigLIP    →  node embeddings embedded into graph       │
│  LPIPS re-rank  →  goal_node identified                 │
│                                                         │
│  GPU-heavy. Runs once per exploration. Output: two files │
│    scene_graph.pkl  (graph + embeddings)                │
│    goal_node.json   (target node ID + pose)             │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  NAVIGATION container  (live, runs during navigation)   │
│                                                         │
│  DPV-SLAM (live relocalization mode)  →  current pose   │
│  NetworkX A*  →  next waypoint                          │
│  pytorch_mppi  →  motor commands                        │
│  Agora RTM  →  command stream to rover                  │
│  OpenTelemetry  →  latency traces                       │
│                                                         │
│  Medium GPU. Latency-critical. Reads scene_graph.pkl    │
└─────────────────────────────────────────────────────────┘
```

Wheel-RPM scale fitting and calibration verification are lightweight scripts that run between the two containers (no separate container needed).

### 3. Calibration → do the checkerboard session (10 min, allowed)

- Print a 9×6 checkerboard, capture ~30 frames at varied angles in front of the rover camera, run `cv2.calibrateCamera` → `calibration/intrinsics.yaml`.
- Cross-check: DA3-METRIC-LARGE outputs per-frame `.intrinsics` from exploration footage — this is exactly the "compare against images taken during exploration" approach. If checkerboard and DA3 agree to within ~5%, we proceed with checkerboard values (more precise). If they diverge, investigate before running the full pipeline.
- Camera-IMU extrinsics (Kalibr) skipped — SOTA stack is purely visual.
