"""Grad-CAM and Integrated Gradients heatmaps, border check and deletion test on test images."""
import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients, LayerAttribution, LayerGradCam

from common import GROUPS, device, group_config, is_synthetic, load_config, parser, settings_id
from dataset import MEAN, STD, FundusDataset
from models import build_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_checkpoint(path, cfg, dev):
    # weights_only keeps a checkpoint from an unknown source from running code.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["image_size"] != cfg["image_size"]:
        raise SystemExit("Checkpoint was trained at a different image size than this config.")
    model = build_model(saved["group"], group_config(cfg, saved["group"]), pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v
                           for k, v in saved["state"].items()})
    return model.to(dev).eval(), saved


def normalise(a):
    a = a / (np.percentile(a, 99) + 1e-12)
    return np.clip(a, 0, 1)


def heatmaps(model, x, sign, ig_steps):
    """Evidence for the predicted class: sign is +1 for hypertension, -1 for normal."""
    def score(inp):
        return sign * model(inp)

    x = x.clone().requires_grad_(True)
    cam = LayerGradCam(score, model.cam_layer).attribute(x, relu_attributions=True)
    cam = LayerAttribution.interpolate(cam, x.shape[2:], interpolate_mode="bilinear")
    black = ((torch.zeros(3, 1, 1) - MEAN) / STD).to(x).expand_as(x)
    ig = IntegratedGradients(score).attribute(x, baselines=black, n_steps=ig_steps,
                                              internal_batch_size=2)
    ig = ig.sum(1).clamp(min=0)[0].detach().cpu().numpy()
    return cam[0, 0].detach().cpu().numpy(), cv2.GaussianBlur(ig, (0, 0), x.shape[-1] / 128)


def border_share(attribution, rgb):
    """Share of attribution on the rim or outside the fundus, where no anatomy exists."""
    mask = (rgb.max(axis=2) > 0).astype(np.uint8)
    k = max(3, rgb.shape[0] // 20) | 1
    inner = cv2.erode(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)),
                      np.ones((k, k), np.uint8), borderValue=0)
    return float(attribution[inner == 0].sum() / (attribution.sum() + 1e-12))


@torch.no_grad()
def confidence(model, x, sign):
    return torch.sigmoid(sign * model(x)).item()


def deletion_drop(model, x, attribution, sign, fraction, rgb):
    """Fall in confidence after replacing the most-attributed fundus pixels with the mean colour."""
    lit = rgb.max(axis=2) > 0
    scores = np.where(lit, attribution, -np.inf)
    chosen = np.argsort(scores, axis=None)[::-1][:int(lit.sum() * fraction)]
    mask = torch.zeros(scores.size, dtype=torch.bool)
    mask[torch.from_numpy(chosen.copy())] = True
    mask = mask.view(scores.shape).to(x.device)
    fill = x[0][:, torch.from_numpy(lit).to(x.device)].mean(1).view(1, 3, 1, 1)
    return confidence(model, x, sign) - confidence(model, torch.where(mask, fill, x), sign)


def overlay(rgb, heat):
    colour = cv2.applyColorMap((normalise(heat) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(rgb, 0.55, cv2.cvtColor(colour, cv2.COLOR_BGR2RGB), 0.45, 0)


def explain_image(model, x, rgb, threshold, ig_steps):
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()
    sign = 1 if prob >= threshold else -1
    cam, ig = heatmaps(model, x, sign, ig_steps)
    return prob, sign, cam, ig


def main():
    p = parser(__doc__)
    p.add_argument("--group", type=int, choices=[1, 2], default=2)
    p.add_argument("--run", type=int, default=1)
    args = p.parse_args()
    cfg, dev = load_config(args), device()
    path = cfg["out_dir"] / "runs" / f"group{args.group}_run{args.run:02d}" / "model.pt"
    model, saved = load_checkpoint(path, cfg, dev)
    if saved["settings_id"] != settings_id(cfg):
        raise SystemExit("This checkpoint was trained on a different split or settings.")

    test = FundusDataset(cfg, "test", saved["fold"])
    out = cfg["out_dir"] / "explain" / path.parent.name
    out.mkdir(parents=True, exist_ok=True)
    rng, records = np.random.default_rng(0), []
    picks = test.rows.groupby("label").head(cfg["explain_per_class"]).index
    for i in picks:
        row, rgb = test.rows.loc[i], test.images[i]
        x = test[i][0].unsqueeze(0).to(dev)
        prob, sign, cam, ig = explain_image(model, x, rgb, saved["threshold"], cfg["ig_steps"])
        drops = {name: deletion_drop(model, x, a, sign, cfg["deletion_fraction"], rgb)
                 for name, a in (("gradcam", cam), ("ig", ig), ("random", rng.random(cam.shape)))}
        truth, pred = int(row.label), int(sign > 0)
        records.append(dict(image=row.image, label=truth, predicted=pred, probability=prob,
                            border_share_gradcam=border_share(cam, rgb),
                            border_share_ig=border_share(ig, rgb),
                            **{f"deletion_drop_{k}": v for k, v in drops.items()}))

        names = ["normal", "hypertension"]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), dpi=150)
        for ax, img, title in zip(axes, (rgb, overlay(rgb, cam), overlay(rgb, ig)),
                                  ("Fundus (processed)", "Grad-CAM", "Integrated Gradients")):
            ax.imshow(img)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        prefix = "SYNTHETIC DATA - NOT A RESULT\n" if is_synthetic(cfg) else ""
        fig.suptitle(f"{prefix}True: {names[truth]}   Predicted: {names[pred]}   "
                     f"P(hypertension) = {prob:.2f}", fontsize=10)
        fig.tight_layout()
        tag = "correct" if truth == pred else "wrong"
        fig.savefig(out / f"{names[truth]}_{tag}_{row.image.removesuffix('.jpg')}.png")
        plt.close(fig)

    table = pd.DataFrame(records).assign(data_source=cfg["data_source"])
    table.to_csv(out / "explain_metrics.csv", index=False)
    print(f"{GROUPS[args.group]}, run {args.run}: {len(table)} heatmaps saved in {out}")
    print(table.filter(regex="border|drop").mean().round(4).to_string())


if __name__ == "__main__":
    main()
