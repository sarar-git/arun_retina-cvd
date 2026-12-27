"""Fundus crop, CLAHE and resize. Processed images are cached to disk once."""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from common import load_config, parser


def fundus_mask(rgb, threshold=12):
    """Boolean mask of the lit field of view."""
    return cv2.medianBlur(rgb.max(axis=2), 5) > threshold


def crop_fundus(rgb):
    mask = fundus_mask(rgb)
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    if len(rows) < 10 or len(cols) < 10:
        return rgb
    rgb = rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    # Pad to a square so resizing does not distort the disc.
    h, w = rgb.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(rgb, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def preprocess(rgb, cfg):
    rgb = cv2.resize(crop_fundus(rgb), (cfg["image_size"],) * 2, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    tiles = (cfg["clahe_tiles"],) * 2
    lab[..., 0] = cv2.createCLAHE(cfg["clahe_clip"], tiles).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out[~fundus_mask(rgb)] = 0  # CLAHE brightens the black surround; put it back
    return out


def cache_dir(cfg):
    return cfg["work_dir"] / f"images_{cfg['image_size']}_{cfg['clahe_clip']}_{cfg['clahe_tiles']}"


def main():
    cfg = load_config(parser(__doc__).parse_args())
    out = cache_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    paths = pd.read_csv(cfg["work_dir"] / "image_paths.csv")
    unreadable = []

    def one(item):
        image, path = item
        target = out / f"{image}.png"
        if target.exists():
            return
        bgr = cv2.imread(path)
        if bgr is None:
            unreadable.append(image)
            return
        rgb = preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cfg)
        cv2.imwrite(str(target), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    with ThreadPoolExecutor(os.cpu_count()) as pool:  # OpenCV releases Python's lock
        list(pool.map(one, paths.itertuples(index=False)))
    print(f"{len(paths) - len(unreadable)} images ready in {out}")
    if unreadable:
        for name in ("splits.csv", "all_eyes.csv"):
            path = cfg["work_dir"] / name
            if path.exists():
                table = pd.read_csv(path)
                table[~table.image.isin(unreadable)].to_csv(path, index=False, lineterminator="\n")
        print(f"Dropped {len(unreadable)} unreadable files from the tables: {unreadable}")


if __name__ == "__main__":
    main()
