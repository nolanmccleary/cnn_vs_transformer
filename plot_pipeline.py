"""Generate results/pipeline_diagram.png — overall framework figure for the report."""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(14, 4.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 4.5)
ax.axis("off")

# ── colour palette ───────────────────────────────────────────────
C_PROC  = "#dbeafe"   # light blue  — preprocessing steps
C_INPUT = "#fef9c3"   # light yellow — input/output
C_CNN   = "#dcfce7"   # light green  — CNN branch
C_AST   = "#fce7f3"   # light pink   — AST branch
EDGE    = "#374151"   # dark grey
ARROW   = dict(arrowstyle="-|>", color=EDGE, lw=1.4,
               mutation_scale=14, connectionstyle="arc3,rad=0.0")

def box(ax, x, y, w, h, label, sublabel="", color=C_PROC):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.06",
                          facecolor=color, edgecolor=EDGE, linewidth=1.2)
    ax.add_patch(rect)
    ax.text(x, y + (0.13 if sublabel else 0), label,
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=EDGE)
    if sublabel:
        ax.text(x, y - 0.22, sublabel,
                ha="center", va="center", fontsize=7, color="#4b5563")

def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=ARROW)

# ── Row 1: shared preprocessing pipeline (y = 2.9) ───────────────
Y = 2.9
xs = [0.85, 2.55, 4.55, 6.35, 8.15, 10.1]
labels = [
    ("Raw WAV", "1 s, 16 kHz"),
    ("Pad / Truncate", "16 000 samples"),
    ("Mel Spectrogram", "n_fft=1024, hop=160\nn_mels=128"),
    ("Amplitude → dB", "log-power scale"),
    ("Normalise", "μ=−28.19, σ=23.09"),
    ("Tensor", "1 × 128 × 101"),
]
widths = [1.3, 1.5, 1.75, 1.5, 1.45, 1.3]
colors = [C_INPUT, C_PROC, C_PROC, C_PROC, C_PROC, C_INPUT]

for i, ((lbl, sub), w, c) in enumerate(zip(labels, widths, colors)):
    box(ax, xs[i], Y, w, 0.75, lbl, sub, c)

for i in range(len(xs) - 1):
    arrow(ax, xs[i] + widths[i]/2, Y, xs[i+1] - widths[i+1]/2, Y)

# ── Fork lines from tensor box down to two branches ──────────────
# vertical down from tensor
ax.annotate("", xy=(10.1, 2.22), xytext=(10.1, 2.52),
            arrowprops=dict(arrowstyle="-", color=EDGE, lw=1.4))
# horizontal line to CNN branch (left) and AST branch (right)
ax.plot([7.6, 12.6], [2.22, 2.22], color=EDGE, lw=1.4)
# arrows down into each branch
arrow(ax, 7.6,  2.22, 7.6,  1.72)
arrow(ax, 12.6, 2.22, 12.6, 1.72)

# ── CNN branch (y = 1.3) ─────────────────────────────────────────
box(ax, 7.6, 1.3, 2.5, 0.72,
    "CNN (5 Conv Blocks)", "1→32→64→128→256→512\nGAP → Linear(512, 35)", C_CNN)

# ── AST branch (y = 1.3) ─────────────────────────────────────────
box(ax, 12.6, 1.3, 2.5, 0.72,
    "Mini-AST (4 Layers)", "Patch embed 16×16 → 56 tokens\n4-head attn, d=256 → Linear(256, 35)", C_AST)

# ── Output boxes ─────────────────────────────────────────────────
arrow(ax, 7.6,  0.94, 7.6,  0.5)
arrow(ax, 12.6, 0.94, 12.6, 0.5)
box(ax, 7.6,  0.28, 2.0, 0.42, "35-class Softmax", color=C_INPUT)
box(ax, 12.6, 0.28, 2.0, 0.42, "35-class Softmax", color=C_INPUT)

# ── Branch labels ────────────────────────────────────────────────
ax.text(7.6,  2.08, "CNN branch", ha="center", va="center",
        fontsize=7.5, color="#166534", fontstyle="italic")
ax.text(12.6, 2.08, "AST branch", ha="center", va="center",
        fontsize=7.5, color="#9d174d", fontstyle="italic")

# ── Title ────────────────────────────────────────────────────────
ax.text(7.0, 4.2, "Overall Pipeline: Shared Preprocessing → Parallel Model Branches",
        ha="center", va="center", fontsize=10, fontweight="bold", color=EDGE)

plt.tight_layout(pad=0.3)
plt.savefig("results/pipeline_diagram.png", dpi=150, bbox_inches="tight")
print("Saved results/pipeline_diagram.png")
