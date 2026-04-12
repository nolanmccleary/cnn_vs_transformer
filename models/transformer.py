import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """
    Splits a mel spectrogram into non-overlapping 16×16 patches and projects
    each to embed_dim via a strided convolution (mathematically equivalent to
    extracting patches and applying a linear layer).
    """

    def __init__(self, embed_dim: int = 256, patch_size: int = 16):
        super().__init__()
        self.proj = nn.Conv2d(
            1, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True
        )

    def forward(self, x):
        # x: (B, 1, 128, 112)
        x = self.proj(x)            # (B, embed_dim, 8, 7)
        B, C, H, W = x.shape
        x = x.flatten(2)            # (B, embed_dim, 56)
        x = x.transpose(1, 2)       # (B, 56, embed_dim)
        return x


class AudioSpectrogramTransformer(nn.Module):
    """
    Mini Audio Spectrogram Transformer (AST), following the ViT architecture.

    Input shape:  (B, 1, 128, 101)
    Output shape: (B, num_classes)

    Steps:
      1. Pad time dim 101 → 112 (divisible by patch_size=16)
      2. PatchEmbedding via Conv2d → (B, 56, embed_dim)
      3. Prepend CLS token → (B, 57, embed_dim)
      4. Add learnable positional embeddings
      5. 4 Transformer encoder layers (Pre-LN, 4 heads, MLP ratio=4)
      6. CLS token → LayerNorm → Linear classifier

    ~3.2M parameters.
    """

    def __init__(
        self,
        num_classes: int = 35,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        patch_size: int = 16,
    ):
        super().__init__()
        self.patch_size = patch_size
        # After padding: freq=128, time=112 → 8*7=56 patches
        num_patches = (128 // patch_size) * (112 // patch_size)
        num_tokens = num_patches + 1  # +1 for CLS

        self.patch_embed = PatchEmbedding(embed_dim=embed_dim, patch_size=patch_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout,
            batch_first=True,
            norm_first=True,    # Pre-LN: more stable without warmup schedule
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        # x: (B, 1, 128, 101)
        # Pad time dimension to 112 for clean 16×16 patching
        x = F.pad(x, (0, 11))                       # (B, 1, 128, 112)

        x = self.patch_embed(x)                      # (B, 56, embed_dim)

        B = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1)       # (B, 1, embed_dim)
        x = torch.cat([cls, x], dim=1)               # (B, 57, embed_dim)
        x = x + self.pos_embed                       # (B, 57, embed_dim)

        x = self.encoder(x)                          # (B, 57, embed_dim)

        cls_out = x[:, 0, :]                         # (B, embed_dim)
        return self.head(self.norm(cls_out))          # (B, num_classes)
