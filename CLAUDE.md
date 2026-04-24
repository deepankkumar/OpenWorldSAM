# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OpenWorldSAM (NeurIPS 2025) extends SAM2 for open-vocabulary image segmentation driven by language prompts. A single model is trained to perform panoptic, instance, semantic, and referring-expression segmentation. SAM2 weights are frozen; only a small set of projection/positional/cross-attention parameters (~4.5M) are trained on top of a frozen BEiT-3 multimodal extractor (via EVF-SAM2) and frozen SAM2 image encoder/decoder.

## Environment Setup

- Target stack: **Python 3.10**, **PyTorch 2.5.1 + CUDA 12.1**.
- After `pip install -r requirements.txt`, build the SAM2 CUDA extension before anything else will work:
  ```bash
  cd model/segment_anything_2 && python setup.py build_ext --inplace
  ```
- Detectron2 must be installed with the pinned wheel from `miropsota/torch_packages_builder` (version `0.6+2a420edpt2.5.0cu121`) — the standard PyPI Detectron2 is not compatible with the pinned torch.
- Set `DETECTRON2_DATASETS=/path/to/datasets` before training or evaluation. Dataset layouts are documented in `DATASETS.md`.
- Place the SAM2 backbone checkpoint at `checkpoints/sam2_hiera_large.pt` (path hardcoded as the default in `model/config.py`).

## Common Commands

All training/eval goes through `train_net.py` (Detectron2's `DefaultTrainer`). Use `--run_idx N` to scope outputs to `OUTPUT_DIR/run_N`. `-b` maps to `SOLVER.IMS_PER_BATCH`, `--lr` to `SOLVER.BASE_LR`. Extra args after the flags are Detectron2 `--opts` key/value overrides.

Train (COCO panoptic):
```bash
python train_net.py --config-file configs/coco/panoptic-segmentation/Open-World-SAM2-CrossAttention.yaml --run 0 -b 8 MODEL.WEIGHTS ""
```

Evaluate (any dataset):
```bash
python train_net.py --config-file configs/DATASET/config.yaml --eval-only MODEL.WEIGHTS path/to/weights
```

For the Pascal semantic suite, switch the evaluation split by overriding `DATASETS.TEST` (options: `pascal_context_459_sem_seg_val`, `pascal_context_59_sem_seg_val`, `pascalvoc20_sem_seg_val`).

Inference demos (run from repo root, see `demo/README.md` for the full matrix):
```bash
python demo/instance_inference.py  --config-file <cfg> --weights <pth> --image <img> --prompts "cat" "dog" --output <png>
python demo/semantic_inference.py  ...
python demo/panoptic_inference.py  ...
python demo/referring_inference.py ...   # free-form language; requires RefCOCO-trained weights
```

**Multi-GPU training is not supported.** The dataloader returns a variable number of prompts per image, so the computational graph differs batch-to-batch. Keep `num_gpus=1`.

## Architecture

### Top-level flow
`train_net.py` builds a `Trainer(DefaultTrainer)` that wires together:
1. A model registered in Detectron2's `META_ARCH_REGISTRY` as `"OpenWorldSAM2"` (see `model/open_world_sam2.py`).
2. A dataset mapper chosen by `cfg.INPUT.DATASET_MAPPER_NAME` (one of `open_world_instance`, `open_world_instance_all`, `open_world_panoptic`, `open_world_panoptic_all`, `refcoco`).
3. Evaluators chosen in `Trainer.build_evaluator` from `MetadataCatalog.get(dataset).evaluator_type` — supports `sem_seg`, `coco`, `coco_panoptic_seg`, `ade20k_panoptic_seg`, `scannet_panoptic_seg`, and `grounding_refcoco`.

Config extension happens in `model/config.py::add_open_world_sam2_config`. All OpenWorldSAM-specific options live under `cfg.MODEL.OpenWorldSAM2.*`. `setup()` in `train_net.py` calls `cfg.set_new_allowed(True)` before merging, so YAML files may introduce new keys.

### Model composition (`model/`)
- `OpenWorldSAM2` (`open_world_sam2.py`) is the meta-architecture. It owns:
  - `EvfSam2Model` (from `evf_sam2.py`, HuggingFace `PreTrainedModel`) which internally bundles **BEiT-3** (`mm_extractor`) and **SAM2** (`visual_model`).
  - `text_hidden_fcs`: small MLP projecting BEiT-3 hidden states to SAM2's 256-d prompt space.
  - `positional_tokens`: `nn.Parameter` of shape `[NUM_OBJECT_QUERIES, QUERY_DIM]` — the learned query bank added to each prompt embedding.
  - Optional `CrossAttentionTransformer` between per-prompt tokens and SAM2 image features when `USE_CROSS_ATTENTION=True`.
  - `HungarianMatcher` + `SetCriterion` (`matcher.py`, `criterion.py`) with mask + dice losses only (`OBJECTNESS_WEIGHT` and `NO_OBJECT_WEIGHT` default to 0).
- Frozen-by-default: SAM2 visual model, BEiT-3 (unless `TRAIN_VLM=True`), SAM2 mask decoder & prompt encoder (unless `TRAIN_MASK_DECODER` / `TRAIN_PROMPT_ENCODER` set). Only the projection MLP, positional tokens, and (if enabled) cross-attention stack are trainable — this is the ~4.5M parameter budget advertised in the paper.
- `segment_anything_2/` is a vendored SAM2 (with CUDA ops); `unilm/beit3/` is the vendored BEiT-3 backbone. Avoid editing these unless intentionally forking upstream behavior.

### Forward pass specifics
Each `batched_inputs[i]` must include `"image"` (1024×1024 for SAM2), `"evf_image"` (224×224 for BEiT-3), and `"prompt"` (list of strings). The model flattens prompts across the batch and uses an offset array to re-split features per image — see `forward()` in `open_world_sam2.py`. The `num_tokens` positional queries are broadcast to each prompt, optionally refined via cross-attention against SAM2 image embeddings, then fed through SAM2's mask decoder.

### Data pipeline (`datasets/`)
- `datasets/datasets/` has one `register_*.py` per dataset; they run at import time via `datasets/__init__.py` and `datasets/datasets/__init__.py`, populating `DatasetCatalog` / `MetadataCatalog` with `evaluator_type` metadata that drives evaluator selection.
- `datasets/dataset_mappers/` contains the mapper classes. The `*_all` variants emit **all** class prompts per image (for panoptic/semantic eval with full taxonomy); the non-`all` variants emit only the prompts present in ground-truth annotations (for instance-style training where sampling prompts saves memory).
- `RefCOCODatasetMapper` produces free-form expression prompts; `refcoco2json.py` and `refer.py` convert RefCOCO annotations into a Detectron2-compatible JSON format.

### Evaluation (`evaluation/`)
- `SemSegEvaluator` (`segmentation_evaluation.py`) and `COCOPanopticEvaluator` (`panoptic_evaluation.py`) are overrides of Detectron2's defaults that handle language-guided predictions.
- `GroundingEvaluator` (`grounding_evaluation.py`) implements RefCOCO-style cumulative IoU for referring expression segmentation.
- When `evaluator_type == "coco_panoptic_seg"`, the trainer layers on additional evaluators based on `MODEL.OpenWorldSAM2.TEST.{INSTANCE_ON,SEMANTIC_ON}` so the same panoptic-trained checkpoint yields instance/semantic numbers in one pass.

### Configs (`configs/`)
Configs are organized as `configs/<dataset>/<task>/Open-World-SAM2-CrossAttention.yaml` with a sibling `Base-*.yaml` that holds shared `SOLVER`/`DATASETS`/`INPUT` defaults. When adding a new config, follow this two-file layout and set `META_ARCHITECTURE: "OpenWorldSAM2"`, `INPUT.DATASET_MAPPER_NAME`, the correct `DATASETS.{TRAIN,TEST}` tuples, and the appropriate `MODEL.OpenWorldSAM2.TEST.{SEMANTIC,INSTANCE,PANOPTIC,REFER}_ON` flags — these flags determine both the post-processing path and the evaluators attached.

### Demo inference (`demo/`)
`demo/inference_utils.py` centralizes config loading, checkpoint loading, and prompt→contiguous-ID mapping using dataset metadata. Instance/semantic/panoptic demos **require prompts that exist in the configured dataset taxonomy** (`cfg.DATASETS.TEST[0]`); referring demos accept any free-form text. Outputs are rendered via `utils/visualizer.py::SegmentationResultVisualizer`.

## Conventions Worth Knowing

- **Do not edit `model/segment_anything_2/` or `model/unilm/beit3/` casually** — they are vendored third-party code. Rebuild the SAM2 extension after any change.
- `cfg.freeze()` is called in `setup()`, so any config mutation must happen via YAML or `--opts` before that point.
- `OUTPUT_DIR` is suffixed with `run_{--run_idx}` automatically; don't bake `run_0` into YAML files.
- Seeds are set in `set_seed(42)` and `cudnn.benchmark=False` is forced — do not re-enable benchmark mode without reason.
- The `_BASE_` key in YAML uses paths relative to the including config's directory (Detectron2 convention).
- `checkpoints/` and `output/` are in `.gitignore`; do not commit weights or run artifacts.
