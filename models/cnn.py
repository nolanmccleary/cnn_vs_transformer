import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        return self.block(x)


class SpectrogramCNN(nn.Module):
    """
    5-block CNN for mel spectrogram classification.

    Input shape: (B, 1, 128, 101)
    Output shape: (B, num_classes)

    Spatial trace (freq x time after each MaxPool):
      128x101 → 64x50 → 32x25 → 16x12 → 8x6 → 4x3
    Then Global Average Pool → flatten → Linear.

    ~1M parameters.
    """

    def __init__(self, num_classes: int = 35):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            ConvBlock(256, 512),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)    # (B, 512, 4, 3)
        x = self.gap(x)         # (B, 512, 1, 1)
        x = x.flatten(1)        # (B, 512)
        return self.classifier(x)
