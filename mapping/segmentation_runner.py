"""
SAM 3 text-prompted segmentation runner.

Text prompts for the open-classroom environment:
  "picture frame"  — the target landmarks on the floor
  "table"          — primary obstacle
  "chair"          — secondary obstacle
  "wall"           — room boundary (for scene-graph structure)

These prompts are passed to SAM 3's set_text_prompt(), which returns masks
for ALL instances in a single forward pass.

For the +20 bonus ("retrieve objects from target image using foundation models"):
  - Caption the target image with a VLM (e.g. "a framed coastal landscape photo")
  - Pass that caption as an additional text prompt during exploration keyframe scan
  - Nodes whose mask overlaps with that prompt become the candidate goal set
"""
import sys
from pathlib import Path

SAM3_ROOT = Path(__file__).resolve().parents[1] / "REPOS" / "sam3"
sys.path.insert(0, str(SAM3_ROOT))

SCENE_PROMPTS = ["picture frame", "table", "chair", "wall"]


def load_model(checkpoint: str, device: str = "cuda"):
    """Returns (model, processor) tuple."""
    from sam3.model import build_sam3_image_model
    from sam3.processor import SAM3Processor
    model = build_sam3_image_model(checkpoint=checkpoint, device=device)
    processor = SAM3Processor(model)
    return model, processor


def segment_keyframe(model, processor, frame, extra_prompts: list[str] | None = None):
    """
    Segment a single keyframe with all scene prompts.

    Returns dict mapping prompt → list of binary masks (H, W, bool).
    """
    prompts = SCENE_PROMPTS + (extra_prompts or [])
    results = {}
    state = processor.init_state(frame)
    for prompt in prompts:
        processor.set_text_prompt(prompt, state)
        masks = processor.get_masks(state)
        results[prompt] = masks
    return results
