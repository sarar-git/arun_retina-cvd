"""Group 1: ResNet-50 baseline. Group 2: ConvNeXt-V2-Tiny + ViT-S/16 with gated fusion.

All backbones use ImageNet-1k supervised weights, so neither group gets extra pretraining data.
"""
import common  # noqa: F401  (sets the weight cache folder; keep first)
import timm
import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from dataset import MEAN, STD

CONVNEXT = "convnextv2_tiny.fcmae_ft_in1k"
VIT = "vit_small_patch16_384.augreg_in1k"


class ResNet50Baseline(nn.Module):
    def __init__(self, cfg, pretrained=True, outputs=1):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Linear(2048, outputs)

    @property
    def cam_layer(self):
        return self.backbone.layer4

    def head_parameters(self):
        return self.backbone.fc.parameters()

    def forward(self, x):
        return self.backbone(x).squeeze(1)  # squeeze does nothing when there are several outputs


class ConvNeXtViTFusion(nn.Module):
    def __init__(self, cfg, pretrained=True, outputs=1, dim=512):
        super().__init__()
        self.convnext = timm.create_model(CONVNEXT, pretrained=pretrained, num_classes=0)
        self.vit = timm.create_model(VIT, pretrained=pretrained, num_classes=0,
                                     img_size=cfg["image_size"])
        self.project_c = nn.Linear(self.convnext.num_features, dim)
        self.project_v = nn.Linear(self.vit.num_features, dim)
        self.gate = nn.Linear(2 * dim, dim)
        self.head = nn.Linear(2 * dim, outputs)
        # Each branch can also predict alone during training, so that neither is ignored.
        self.branch_heads = nn.ModuleList(
            nn.Linear(dim, outputs) for _ in range(2 if cfg["branch_loss"] else 0))
        # Input arrives with ImageNet normalisation; this ViT was trained on [-1, 1].
        self.register_buffer("vit_scale", STD / 0.5)
        self.register_buffer("vit_shift", (MEAN - 0.5) / 0.5)

    @property
    def cam_layer(self):
        return self.convnext.stages[-1]

    def head_parameters(self):
        for module in (self.project_c, self.project_v, self.gate, self.head, self.branch_heads):
            yield from module.parameters()

    def forward(self, x, return_gate=False, return_branches=False):
        f_c = self.project_c(self.convnext(x))
        f_v = self.project_v(self.vit(x * self.vit_scale + self.vit_shift))
        alpha = torch.sigmoid(self.gate(torch.cat([f_c, f_v], dim=1)))
        fused = torch.cat([alpha * f_c, (1 - alpha) * f_v], dim=1)
        logit = self.head(fused).squeeze(1)
        if return_branches:
            return logit, [h(f).squeeze(1) for h, f in zip(self.branch_heads, (f_c, f_v))]
        return (logit, alpha) if return_gate else logit


def build_model(group, cfg, pretrained=None, outputs=1):
    pretrained = cfg["pretrained"] if pretrained is None else pretrained
    return {1: ResNet50Baseline, 2: ConvNeXtViTFusion}[group](cfg, pretrained, outputs)


def load_disease_weights(model, path):
    """Copy everything except the output layers from a disease-pretrained model."""
    state = torch.load(path, map_location="cpu", weights_only=True)["state"]
    skip = ("backbone.fc.", "head.", "branch_heads.")
    state = {k: v.float() if v.is_floating_point() else v
             for k, v in state.items() if not k.startswith(skip)}
    missing, unexpected = model.load_state_dict(state, strict=False)
    wrong = [k for k in missing if not k.startswith(skip)] + list(unexpected)
    if wrong:
        raise SystemExit(f"Pretrained weights do not fit the model: {wrong[:5]}")
