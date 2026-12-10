"""E-B5: the SAM 3 zero-shot baseline (`docs/preregistration.md`, subsection "E-B5: SAM 3
zero-shot baseline").

SAM 3 segments each layer from one noun-phrase prompt through its transformers implementation. A
layer prediction is the union of the instance masks with a score above a threshold. One forward
pass per window and prompt serves every threshold of the matrix section `zeroshot`. Each
threshold writes the outputs of its own experiment to `results/runs/<name>/seed0` in the format
of `orx.markings.evaluate_layers`, so `orx report` compares these runs with the trained arms.
The extra prompt for all road markings scores against the union of the marking layers.
"""

from __future__ import annotations

import functools
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from orx.layer_metrics import LAYERS, layer_tile_metrics, read_label, summarize_layers
from orx.metrics import confusion_counts

log = logging.getLogger(__name__)

VERSION = 1
CKPT = "best"  # the stem of the evaluation outputs, as for the trained runs
SEED = 0  # inference is deterministic, so each threshold has one run
MARKING_COLS = ["marking_tp", "marking_fp", "marking_fn", "marking_valid"]


def prompts(c: DictConfig) -> list[str]:
    """The prompts of the five layers in the order of `LAYERS`, then the marking prompt."""
    return [str(c.prompts[name]) for name in LAYERS] + [str(c.marking_prompt)]


def windows(h: int, w: int, size: int) -> list[tuple[int, int, int, int]]:
    """(y, x, height, width) of the windows that tile an h x w image without overlap. The last
    window of a side is smaller when the side is no multiple of `size`."""
    return [
        (y, x, min(size, h - y), min(size, w - x))
        for y in range(0, h, size)
        for x in range(0, w, size)
    ]


class Sam3:
    """SAM 3 through transformers. The image features of a window serve every prompt."""

    def __init__(self, c: DictConfig, device: str | None = None):
        import torch
        from transformers import Sam3Model, Sam3Processor

        from orx.paths import data_dir

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        kw = {"revision": str(c.revision), "cache_dir": data_dir() / "hf"}
        self.processor = Sam3Processor.from_pretrained(str(c.checkpoint), **kw)
        model = Sam3Model.from_pretrained(str(c.checkpoint), dtype=self.dtype, **kw)
        self.model = model.to(self.device).eval()
        self.text = [
            self.processor(text=p, return_tensors="pt").to(self.device) for p in prompts(c)
        ]
        self.mask_threshold = float(c.mask_threshold)

    def predict(self, img: np.ndarray, thresholds: list[float]) -> dict[float, np.ndarray]:
        """Per threshold, the union masks (prompts x H x W) of an H x W x 3 uint8 window."""
        torch = self.torch
        h, w = img.shape[:2]
        out = {t: np.zeros((len(self.text), h, w), bool) for t in thresholds}
        with torch.inference_mode():
            pix = self.processor(images=img, return_tensors="pt").pixel_values
            vision = self.model.get_vision_features(pixel_values=pix.to(self.device, self.dtype))
            for k, txt in enumerate(self.text):
                res = self.model(
                    vision_embeds=vision, input_ids=txt.input_ids, attention_mask=txt.attention_mask
                )
                for key in ("pred_logits", "pred_masks", "presence_logits"):
                    if getattr(res, key, None) is not None:
                        setattr(res, key, getattr(res, key).float())
                r = self.processor.post_process_instance_segmentation(
                    res,
                    threshold=min(thresholds),
                    mask_threshold=self.mask_threshold,
                    target_sizes=[(h, w)],
                )[0]
                if len(r["scores"]) == 0:
                    continue
                masks, scores = r["masks"].bool(), r["scores"]
                for t in thresholds:
                    keep = scores > t
                    if keep.any():
                        out[t][k] = masks[keep].any(0).cpu().numpy()
        return out


def predict_tile(model, img: np.ndarray, size: int, thresholds: list[float]) -> dict:
    """Per threshold, the union masks (prompts x H x W) of a 3 x H x W uint8 tile, predicted
    window by window."""
    _, h, w = img.shape
    out = None
    for y, x, wh, ww in windows(h, w, size):
        win = np.ascontiguousarray(img[:, y : y + wh, x : x + ww].transpose(1, 2, 0))
        pred = model.predict(win, thresholds)
        if out is None:
            out = {t: np.zeros((p.shape[0], h, w), bool) for t, p in pred.items()}
        for t, p in pred.items():
            out[t][:, y : y + wh, x : x + ww] = p
    return out


def tile_metrics(task: dict) -> dict:
    """`orx.layer_metrics.layer_tile_metrics` of one tile, plus the counts of the marking prompt
    (`marking`: packed bits of an H x W array) against the union of the marking layers. A union
    pixel is positive when a marking layer is 1, negative when all are 0, and unknown otherwise."""
    row = layer_tile_metrics(task)
    gt = read_label(Path(task["mask"]))[1:]
    h, w = task["shape"][1:]
    pred = np.unpackbits(task["marking"], count=h * w).reshape(h, w).astype(bool)
    pred = pred[: gt.shape[1], : gt.shape[2]]
    pos = (gt == 1).any(0)
    valid = pos | (gt == 0).all(0)
    counts = confusion_counts(pred, pos, valid)
    row |= {f"marking_{c}": int(counts[c]) for c in ("tp", "fp", "fn")}
    row["marking_valid"] = int(valid.sum())
    return row


def marking_summary(df: pd.DataFrame) -> dict:
    """Pooled IoU of the marking prompt and its mean over the tiles where it is defined."""
    tp, fp, fn = (df[f"marking_{c}"] for c in ("tp", "fp", "fn"))
    union = tp + fp + fn
    tile = (tp / union.where(union > 0)).dropna()
    pooled = float(tp.sum() / union.sum()) if union.sum() else float("nan")
    mean = float(tile.mean()) if len(tile) else float("nan")
    return {"pooled_iou": pooled, "mean_tile_iou": mean, "tiles": len(tile)}


def settings(c: DictConfig, threshold: float) -> dict:
    import transformers

    return {
        "version": VERSION,
        "checkpoint": str(c.checkpoint),
        "revision": str(c.revision),
        "prompts": prompts(c),
        "score_threshold": float(threshold),
        "mask_threshold": float(c.mask_threshold),
        "window": int(c.window),
        "transformers": transformers.__version__,
    }


def evaluate_target(m: DictConfig, target: str, load, force: bool = False) -> dict[str, dict]:
    """Evaluate every threshold of `m.zeroshot` on `target` and write the outputs of its runs.
    `load()` returns the model. Skips a target whose outputs exist with the same settings."""
    from orx.config import load_config
    from orx.data.layer_dataset import label_fingerprint, read_rgb, split_dataset
    from orx.evaluate import target_config
    from orx.report import results_run_dir, run_name

    c = m.zeroshot
    runs = {run_name(exp): float(t) for exp, t in c.runs.items()}
    data_cfg, split = target_config(load_config(c.base), target)
    stem = f"{target}_{CKPT}"
    s = {n: settings(c, t) for n, t in runs.items()}
    if data_cfg.data.get("fingerprint"):
        fp = label_fingerprint(data_cfg, split)
        for v in s.values():
            v["labels"] = fp
    dirs = {n: results_run_dir(n, SEED) for n in runs}
    done = {}
    for n in runs:
        js = dirs[n] / f"eval_{stem}.json"
        if js.is_file() and not force:
            d = json.loads(js.read_text())
            if d.get("settings") == s[n]:
                done[n] = d
    if len(done) == len(runs):
        return done
    ds = split_dataset(data_cfg, split, scale=1.0)
    model, thresholds = load(), sorted(set(runs.values()))
    workers = int(c.get("workers", 8))
    rows, pending = {n: [] for n in runs}, []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(ds.rows.itertuples(index=False)):
            pred = predict_tile(model, read_rgb(ds.root / r.image), int(c.window), thresholds)
            for n, t in runs.items():
                p = pred[t]
                task = {
                    "id": str(r.id),
                    "mask": str(ds.root / r.mask),
                    "pred": np.packbits(p[:-1]),
                    "shape": p[:-1].shape,
                    "marking": np.packbits(p[-1]),
                }
                pending.append((n, pool.submit(tile_metrics, task)))
            while len(pending) > 4 * workers:  # bound the predictions held in memory
                n, f = pending.pop(0)
                rows[n].append(f.result())
            if (i + 1) % 50 == 0:
                log.info(
                    "%s: %d of %d tiles, %.0f s", target, i + 1, len(ds.rows), time.time() - t0
                )
        for n, f in pending:
            rows[n].append(f.result())
    seconds = round(time.time() - t0, 1)
    out = {}
    for n in runs:
        df = pd.DataFrame(rows[n]).sort_values("id").reset_index(drop=True)
        dirs[n].mkdir(parents=True, exist_ok=True)
        df.to_csv(dirs[n] / f"eval_{stem}_tiles.csv", index=False, lineterminator="\n")
        summary = {
            "name": n,
            "seed": SEED,
            "target": target,
            "split": split,
            "ckpt": CKPT,
            "settings": s[n],
            **summarize_layers(df.drop(columns=MARKING_COLS)),
            "marking": marking_summary(df),
            "seconds": seconds,
        }
        (dirs[n] / f"eval_{stem}.json").write_text(json.dumps(summary, indent=2))
        out[n] = summary
    return out


def run(m: DictConfig, force: bool = False, device: str | None = None) -> dict:
    """Evaluate the targets of `m.zeroshot`. The model loads once, at the first target that
    needs it."""
    load = functools.cache(lambda: Sam3(m.zeroshot, device))
    return {t: evaluate_target(m, t, load, force) for t in m.zeroshot.targets}


def tables(m: DictConfig) -> dict[str, str]:
    """The marked E-B5 table of `docs/report.md`: the marking prompt and the inference time."""
    from orx.data.card import md
    from orx.report import _num, results_run_dir, run_name

    label = {str(v): str(k) for k, v in m.report.arms.items()}
    rows = []
    for exp, t in m.zeroshot.runs.items():
        for target in m.zeroshot.targets:
            js = results_run_dir(run_name(exp), SEED) / f"eval_{target}_{CKPT}.json"
            if not js.is_file():
                continue
            d = json.loads(js.read_text())
            mk = d["marking"]
            rows.append(
                {
                    "Arm": label.get(str(exp), str(exp)),
                    "Score threshold": _num(float(t), 1),
                    "Target": target,
                    "Tiles with markings": mk["tiles"],
                    "Pooled IoU": _num(mk["pooled_iou"], 3),
                    "Mean tile IoU": _num(mk["mean_tile_iou"], 3),
                    "Inference and metrics (s)": _num(d["seconds"], 0),
                }
            )
    return {f"{m.name}: marking prompt": md(pd.DataFrame(rows))} if rows else {}


def report(m: DictConfig, doc: Path | None = None) -> None:
    """Fill the E-B5 table of `docs/report.md`."""
    from orx.data.card import fill
    from orx.paths import repo_root

    doc = doc or repo_root() / "docs" / "report.md"
    body = tables(m)
    if body and doc.is_file():
        doc.write_text(fill(doc.read_text(encoding="utf-8"), body), encoding="utf-8", newline="\n")
