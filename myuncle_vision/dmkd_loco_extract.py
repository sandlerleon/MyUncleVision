# -*- coding: utf-8 -*-
"""Extract DINOv2 ViT-S/14 patch embeddings for MVTec LOCO AD (Bergmann et al. 2022) and cache them.

Each image is resized, keeping its aspect ratio, to a grid of about 1024 patches of 14 x 14 pixels; the final-layer patch tokens are L2-normalised and stored as float16.
Ground-truth masks of anomalous test images are reduced to the same grid (a patch is anomalous if any of its pixels is).  No anomaly label is used here.

    python -m myuncle_vision.dmkd_loco_extract <loco_root> <cache_dir>
"""
import glob
import json
import os
import sys
import time

import numpy as np

CATS = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
TARGET_PATCHES = 1024
MODEL = "vit_small_patch14_dinov2.lvd142m"


def grid_for(w, h):
    hp = int(round(np.sqrt(TARGET_PATCHES * h / w)))
    wp = int(round(TARGET_PATCHES / hp))
    return hp, wp


def main(root, cache):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import timm
    import torch
    from PIL import Image
    torch.set_num_threads(8)
    model = timm.create_model(MODEL, pretrained=True, dynamic_img_size=True).eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    for cat in CATS:
        splits = {"train": sorted(glob.glob(os.path.join(root, cat, "train", "good", "*.png"))),
                  "validation": sorted(glob.glob(os.path.join(root, cat, "validation", "good", "*.png")))}
        test = []
        for ty in ("good", "logical_anomalies", "structural_anomalies"):
            test += [(f, ty) for f in sorted(glob.glob(os.path.join(root, cat, "test", ty, "*.png")))]
        splits["test"] = [f for f, _ in test]
        w, h = Image.open(splits["train"][0]).size
        hp, wp = grid_for(w, h)
        meta = dict(category=cat, grid=[hp, wp], input=[14 * hp, 14 * wp], model=MODEL, original_size=[w, h], files={}, test_types=[t for _, t in test])
        for sp, files in splits.items():
            out = np.empty((len(files), hp, wp, 384), np.float16)
            for i, f in enumerate(files):
                im = Image.open(f).convert("RGB").resize((14 * wp, 14 * hp), Image.BICUBIC)
                x = (np.asarray(im, np.float32) / 255.0 - mean) / std
                with torch.no_grad():
                    tok = model.forward_features(torch.from_numpy(x.transpose(2, 0, 1)[None]))
                tok = tok[0, model.num_prefix_tokens:].numpy().reshape(hp, wp, -1)
                tok /= np.linalg.norm(tok, axis=-1, keepdims=True) + 1e-12
                out[i] = tok.astype(np.float16)
            np.save(os.path.join(cache, "%s_%s.npy" % (cat, sp)), out)
            meta["files"][sp] = [os.path.relpath(f, root) for f in files]
            print(cat, sp, len(files), "images, grid", hp, wp, "%.0f s" % (time.time() - t0), flush=True)
        masks = np.zeros((len(test), hp, wp), np.uint8)
        for i, (f, ty) in enumerate(test):
            if ty == "good":
                continue
            stem = os.path.splitext(os.path.basename(f))[0]
            m = np.zeros((h, w), bool)
            for g in glob.glob(os.path.join(root, cat, "ground_truth", ty, stem, "*.png")):
                m |= np.asarray(Image.open(g).convert("L")) > 0
            mm = m
            ys = np.linspace(0, h, hp + 1).astype(int)
            xs = np.linspace(0, w, wp + 1).astype(int)
            for a in range(hp):
                for b in range(wp):
                    masks[i, a, b] = mm[ys[a]:ys[a + 1], xs[b]:xs[b + 1]].any()
        np.save(os.path.join(cache, "%s_test_masks.npy" % cat), masks)
        with open(os.path.join(cache, "%s_meta.json" % cat), "w") as fh:
            json.dump(meta, fh, indent=1)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
