"""The WASB ball detector network (HRNet, three frames in, three heatmaps out).

From "Widely Applicable Strong Baseline for Sports Ball Detection and
Tracking", Tarashima et al., BMVC 2023, https://github.com/nttcom/WASB-SBDT
(MIT, Copyright (c) 2023 NTT Communications), itself built on HRNet
(MIT, Copyright (c) Microsoft, Bin Xiao, Bowen Cheng). Trimmed to the one
configuration WASB ships (no deconvolutions, one output scale); module
names are kept so that the published weights load as they are.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

BN_MOMENTUM = 0.1
FRAMES = 3  # in and out
INPUT_WH = (512, 288)
MEAN = (0.485, 0.456, 0.406)  # ImageNet, RGB
STD = (0.229, 0.224, 0.225)

# stage: (branches, block, blocks per branch, channels per branch)
STAGES = (
    (2, "basic", (2, 2), (16, 32)),
    (3, "basic", (2, 2, 2), (16, 32, 64)),
    (4, "basic", (2, 2, 2, 2), (16, 32, 64, 128)),
)
STEM = 64
STAGE1 = 32  # bottleneck width, one block


def _bn(c: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(c, momentum=BN_MOMENTUM)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin: int, c: int, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, c, 3, 1, 1, bias=False)
        self.bn1 = _bn(c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.bn2 = _bn(c)
        self.downsample = downsample

    def forward(self, x):
        r = x if self.downsample is None else self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(y)) + r)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, cin: int, c: int, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, c, 1, bias=False)
        self.bn1 = _bn(c)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.bn2 = _bn(c)
        self.conv3 = nn.Conv2d(c, c * 4, 1, bias=False)
        self.bn3 = _bn(c * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        r = x if self.downsample is None else self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        return self.relu(self.bn3(self.conv3(y)) + r)


def _layer(block, cin: int, c: int, n: int) -> nn.Sequential:
    down = None
    if cin != c * block.expansion:
        down = nn.Sequential(
            nn.Conv2d(cin, c * block.expansion, 1, bias=False), _bn(c * block.expansion)
        )
    layers = [block(cin, c, down)]
    layers += [block(c * block.expansion, c) for _ in range(1, n)]
    return nn.Sequential(*layers)


class HRModule(nn.Module):
    """Parallel branches, then every branch fused into every other."""

    def __init__(self, channels: tuple[int, ...], blocks: tuple[int, ...]):
        super().__init__()
        n = len(channels)
        self.branches = nn.ModuleList(
            _layer(BasicBlock, c, c, b) for c, b in zip(channels, blocks, strict=True)
        )
        fuse = []
        for i in range(n):
            row: list[nn.Module | None] = []  # None: a branch to itself
            for j in range(n):
                if j > i:
                    row.append(
                        nn.Sequential(
                            nn.Conv2d(channels[j], channels[i], 1, 1, 0, bias=False),
                            nn.BatchNorm2d(channels[i]),
                            nn.Upsample(scale_factor=2 ** (j - i), mode="nearest"),
                        )
                    )
                elif j == i:
                    row.append(None)
                else:
                    steps = []
                    for k in range(i - j):
                        last = k == i - j - 1
                        cout = channels[i] if last else channels[j]
                        mods = [
                            nn.Conv2d(channels[j], cout, 3, 2, 1, bias=False),
                            nn.BatchNorm2d(cout),
                        ]
                        if not last:
                            mods.append(nn.ReLU(True))
                        steps.append(nn.Sequential(*mods))
                    row.append(nn.Sequential(*steps))
            # torch takes None for a module; its type hints do not
            fuse.append(nn.ModuleList(row))  # type: ignore[arg-type]
        self.fuse_layers = nn.ModuleList(fuse)
        self.relu = nn.ReLU(True)

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        xs = [b(x) for b, x in zip(self.branches, xs, strict=True)]
        out = []
        for i, mods in enumerate(self.fuse_layers):
            row = cast(nn.ModuleList, mods)
            y = xs[0] if i == 0 else row[0](xs[0])
            for j in range(1, len(xs)):
                y = y + (xs[j] if i == j else row[j](xs[j]))
            out.append(self.relu(y))
        return out


def _transition(pre: list[int], cur: tuple[int, ...]) -> nn.ModuleList:
    layers: list[nn.Module | None] = []  # None: the branch goes on as it is
    for i, c in enumerate(cur):
        if i < len(pre):
            layers.append(
                None
                if c == pre[i]
                else nn.Sequential(
                    nn.Conv2d(pre[i], c, 3, 1, 1, bias=False), _bn(c), nn.ReLU(True)
                )
            )
        else:
            steps = []
            for k in range(i + 1 - len(pre)):
                cout = c if k == i - len(pre) else pre[-1]
                steps.append(
                    nn.Sequential(
                        nn.Conv2d(pre[-1], cout, 3, 2, 1, bias=False),
                        _bn(cout),
                        nn.ReLU(True),
                    )
                )
            layers.append(nn.Sequential(*steps))
    return nn.ModuleList(layers)  # type: ignore[arg-type] # None, as above


class WASB(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3 * FRAMES, STEM, 3, 1, 1, bias=False)
        self.bn1 = _bn(STEM)
        self.conv2 = nn.Conv2d(STEM, STEM, 3, 1, 1, bias=False)
        self.bn2 = _bn(STEM)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = _layer(Bottleneck, STEM, STAGE1, 1)
        pre = [STAGE1 * Bottleneck.expansion]
        for k, (_, _, blocks, channels) in enumerate(STAGES, start=1):
            setattr(self, f"transition{k}", _transition(pre, channels))
            setattr(self, f"stage{k + 1}", nn.Sequential(HRModule(channels, blocks)))
            pre = list(channels)
        self.final_layers = nn.ModuleList([nn.Conv2d(pre[0], FRAMES, 1)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3*FRAMES, H, W) normalised RGB -> (B, FRAMES, H, W) logits."""
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        ys = [self.layer1(x)]
        for k in range(1, len(STAGES) + 1):
            trans = getattr(self, f"transition{k}")
            xs = [
                (ys[i] if i < len(ys) else ys[-1])
                if t is None
                else t(ys[min(i, len(ys) - 1)])
                for i, t in enumerate(trans)
            ]
            ys = getattr(self, f"stage{k + 1}")(xs)
        return self.final_layers[0](ys[0])


def load(path, device: str | torch.device = "cpu") -> WASB:
    """The network with published or fine-tuned weights, in eval mode."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = WASB()
    net.load_state_dict(ck.get("model_state_dict", ck))
    return net.to(device).eval()


def for_inference(net: WASB, half: bool) -> nn.Module:
    """The same network, faster to run: every batch norm folded into the
    convolution before it, and the activations laid out channels last (what
    the GPU's tensor cores read fastest); half precision if `half`. Feed it
    channels-last input. The heatmaps differ from `net`'s by rounding only."""
    from torch.fx.experimental.optimization import fuse

    fast = fuse(net.float().eval())
    if half:
        fast = fast.half()
    return fast.to(memory_format=torch.channels_last)
