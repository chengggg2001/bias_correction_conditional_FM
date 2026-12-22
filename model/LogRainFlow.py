"""Time-conditioned encoder-decoder for the 43-channel log-rainfall flow."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):
    def __init__(self, incoming, outgoing, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1), nn.GroupNorm(8, outgoing), nn.GELU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1), nn.GroupNorm(8, outgoing), nn.GELU(),
            nn.Dropout2d(dropout))

    def forward(self, value):
        return self.layers(value)


class LogRainVelocityUNet(nn.Module):
    """Input: x_t, missing01 (1=missing), 41 WRF channels; time is separate.

    Three pooling stages: 80x60 -> 40x30 -> 20x15 -> 10x7.
    Decoder interpolates to each skip's exact shape, including odd widths.
    The legacy VelocityCNN is deliberately kept for existing checkpoints.
    """
    def __init__(self, base_channels=32, dropout=0.1, condition_channels=41):
        super().__init__()
        if condition_channels != 41 or base_channels < 8 or base_channels % 8:
            raise ValueError('Expected 41 conditions and a positive multiple-of-eight width')
        self.condition_channels = condition_channels
        widths = [base_channels * 2**i for i in range(4)]
        self.encoders = nn.ModuleList([ConvBlock(43 if i == 0 else widths[i-1], w, dropout)
                                      for i, w in enumerate(widths)])
        self.time_layers = nn.ModuleList([nn.Sequential(nn.Linear(1, w), nn.GELU(), nn.Linear(w, w))
                                         for w in widths])
        self.decoders = nn.ModuleList([ConvBlock(widths[i+1] + widths[i], widths[i], dropout)
                                      for i in (2, 1, 0)])
        self.output = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x_t, time, missing_mask, condition):
        batch, channels, height, width = x_t.shape
        if channels != 1 or min(height, width) < 8:
            raise ValueError('Expected a one-channel state on a grid at least 8x8')
        if condition.shape != (batch, 41, height, width):
            raise ValueError('Expected 41 WRF channels on the state grid')
        if missing_mask.shape not in ((1, 1, height, width), (batch, 1, height, width)):
            raise ValueError('Expected a broadcastable one-channel TCCIP missing mask')
        if time.shape != (batch, 1):
            raise ValueError('Expected one time scalar per sample')
        features = torch.cat((x_t, missing_mask.expand(batch, -1, -1, -1).to(x_t), condition), dim=1)
        skips = []
        for i, (block, embedding) in enumerate(zip(self.encoders, self.time_layers)):
            if i:
                features = F.avg_pool2d(features, 2)
            features = block(features) + embedding(time)[:, :, None, None]
            skips.append(features)
        for block, skip in zip(self.decoders, reversed(skips[:-1])):
            features = F.interpolate(features, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            features = block(torch.cat((features, skip), dim=1))
        return self.output(features)
