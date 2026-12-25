"""Draw fake fundus images in the ODIR-5K folder layout, to test the code without the dataset."""
import cv2
import numpy as np
import pandas as pd

from common import is_synthetic, load_config, parser

NORMAL, HYPER = "normal fundus", "hypertensive retinopathy"


def draw(rng, hyper, size=256):
    img = np.zeros((size, size + 60, 3), np.uint8)
    centre = (size // 2 + 30, size // 2)
    cv2.circle(img, centre, size // 2 - 6, tuple(int(v) for v in rng.integers([20, 50, 130], [40, 80, 190])), -1)
    disc = (centre[0] + int(rng.choice([-1, 1])) * size // 5, centre[1])
    cv2.circle(img, disc, size // 16, (110, 190, 235), -1)
    for angle in rng.uniform(0, 2 * np.pi, 9):
        t = np.linspace(0, size * 0.4, 25)
        xs = disc[0] + t * np.cos(angle + t / size * rng.uniform(-1.5, 1.5))
        ys = disc[1] + t * np.sin(angle + t / size * rng.uniform(-1.5, 1.5))
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, (15, 20, 90), 1 if hyper else 3)
    if hyper:
        for _ in range(8):
            spot = centre + rng.normal(0, size / 7, 2)
            cv2.circle(img, tuple(int(v) for v in spot), int(rng.integers(3, 7)), (10, 10, 70), -1)
    lit = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(lit, centre, size // 2 - 6, 1, -1)
    noisy = img + rng.normal(0, 5, img.shape)
    return (np.clip(noisy, 0, 255) * lit[..., None]).astype(np.uint8)


def main():
    cfg = load_config(parser(__doc__).parse_args())
    if not is_synthetic(cfg):
        raise SystemExit("Refusing to write fake images into the real data folder. "
                         "Use --config config.smoke.yaml")
    rng = np.random.default_rng(0)
    folder = cfg["raw_dir"] / "ODIR-5K" / "ODIR-5K" / "Training Images"
    folder.mkdir(parents=True, exist_ok=True)
    kinds = ([(HYPER, HYPER)] * 18 + [(HYPER, NORMAL)] * 8 + [(NORMAL, NORMAL)] * 40
             + [("lens dust，" + NORMAL, NORMAL)] * 3 + [("glaucoma", NORMAL)] * 5)
    rows = []
    for pid, pair in enumerate(kinds):
        flags = dict.fromkeys("NDGCAHMO", 0)
        flags["H" if HYPER in pair else "G" if "glaucoma" in pair else "N"] = 1
        row = {"ID": pid, "Patient Age": int(rng.integers(35, 80)),
               "Patient Sex": str(rng.choice(["Female", "Male"]))}
        for side, words in zip(("Left", "Right"), pair):
            name = f"{pid}_{side.lower()}.jpg"
            cv2.imwrite(str(folder / name), draw(rng, words == HYPER))
            row[f"{side}-Fundus"], row[f"{side}-Diagnostic Keywords"] = name, words
        rows.append({**row, **flags})
    pd.DataFrame(rows).to_csv(cfg["raw_dir"] / "full_df.csv", index=False)
    print(f"Wrote {2 * len(rows)} synthetic images to {folder}")


if __name__ == "__main__":
    main()
