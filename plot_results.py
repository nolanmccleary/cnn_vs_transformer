import re
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# --- Parse log data ---

CNN_LOG = """
Epoch   1/30 | train loss 0.7964 acc 0.7881 | val loss 0.4421 acc 0.8730 | lr 9.97e-04 | 171.2s
Epoch   2/30 | train loss 0.2727 acc 0.9212 | val loss 0.4139 acc 0.8802 | lr 9.89e-04 | 205.7s
Epoch   3/30 | train loss 0.2032 acc 0.9402 | val loss 0.2433 acc 0.9298 | lr 9.76e-04 | 214.4s
Epoch   4/30 | train loss 0.1579 acc 0.9532 | val loss 0.2782 acc 0.9207 | lr 9.57e-04 | 224.3s
Epoch   5/30 | train loss 0.1297 acc 0.9617 | val loss 0.1943 acc 0.9457 | lr 9.33e-04 | 236.2s
Epoch   6/30 | train loss 0.1043 acc 0.9690 | val loss 0.2189 acc 0.9390 | lr 9.05e-04 | 224.3s
Epoch   7/30 | train loss 0.0837 acc 0.9750 | val loss 0.2387 acc 0.9414 | lr 8.72e-04 | 228.7s
Epoch   8/30 | train loss 0.0686 acc 0.9801 | val loss 0.2697 acc 0.9349 | lr 8.35e-04 | 223.8s
Epoch   9/30 | train loss 0.0565 acc 0.9834 | val loss 0.2246 acc 0.9435 | lr 7.94e-04 | 222.7s
Epoch  10/30 | train loss 0.0437 acc 0.9882 | val loss 0.2511 acc 0.9418 | lr 7.50e-04 | 233.1s
Epoch  11/30 | train loss 0.0371 acc 0.9899 | val loss 0.2157 acc 0.9469 | lr 7.04e-04 | 480.0s
Epoch  12/30 | train loss 0.0275 acc 0.9930 | val loss 0.2256 acc 0.9501 | lr 6.55e-04 | 209.4s
Epoch  13/30 | train loss 0.0232 acc 0.9939 | val loss 0.2406 acc 0.9474 | lr 6.04e-04 | 224.1s
Epoch  14/30 | train loss 0.0150 acc 0.9966 | val loss 0.2565 acc 0.9454 | lr 5.53e-04 | 236.4s
Epoch  15/30 | train loss 0.0115 acc 0.9976 | val loss 0.2284 acc 0.9539 | lr 5.01e-04 | 237.0s
Epoch  16/30 | train loss 0.0088 acc 0.9980 | val loss 0.2339 acc 0.9544 | lr 4.48e-04 | 241.8s
Epoch  17/30 | train loss 0.0063 acc 0.9987 | val loss 0.2633 acc 0.9478 | lr 3.97e-04 | 247.6s
Epoch  18/30 | train loss 0.0042 acc 0.9993 | val loss 0.2692 acc 0.9490 | lr 3.46e-04 | 253.6s
Epoch  19/30 | train loss 0.0022 acc 0.9997 | val loss 0.2281 acc 0.9552 | lr 2.97e-04 | 240.9s
Epoch  20/30 | train loss 0.0016 acc 0.9998 | val loss 0.2424 acc 0.9521 | lr 2.51e-04 | 243.9s
Epoch  21/30 | train loss 0.0009 acc 0.9999 | val loss 0.2429 acc 0.9527 | lr 2.07e-04 | 254.5s
Epoch  22/30 | train loss 0.0005 acc 1.0000 | val loss 0.2530 acc 0.9510 | lr 1.66e-04 | 262.5s
Epoch  23/30 | train loss 0.0008 acc 0.9999 | val loss 0.2341 acc 0.9554 | lr 1.29e-04 | 230.9s
Epoch  24/30 | train loss 0.0002 acc 1.0000 | val loss 0.2368 acc 0.9565 | lr 9.64e-05 | 1136.2s
Epoch  25/30 | train loss 0.0003 acc 1.0000 | val loss 0.2352 acc 0.9564 | lr 6.79e-05 | 1116.4s
Epoch  26/30 | train loss 0.0001 acc 1.0000 | val loss 0.2351 acc 0.9573 | lr 4.42e-05 | 1169.2s
Epoch  27/30 | train loss 0.0001 acc 1.0000 | val loss 0.2372 acc 0.9570 | lr 2.54e-05 | 1183.9s
Epoch  28/30 | train loss 0.0001 acc 1.0000 | val loss 0.2428 acc 0.9570 | lr 1.19e-05 | 1158.8s
Epoch  29/30 | train loss 0.0001 acc 1.0000 | val loss 0.2426 acc 0.9569 | lr 3.74e-06 | 219.0s
Epoch  30/30 | train loss 0.0001 acc 1.0000 | val loss 0.2416 acc 0.9577 | lr 1.00e-06 | 198.8s
"""

AST_LOG = """
Epoch   1/30 | train loss 3.4431 acc 0.0603 | val loss 3.3367 acc 0.0904 | lr 9.97e-04 | 175.0s
Epoch   2/30 | train loss 3.1865 acc 0.1223 | val loss 2.9575 acc 0.1747 | lr 9.89e-04 | 200.0s
Epoch   3/30 | train loss 2.6878 acc 0.2394 | val loss 2.2638 acc 0.3420 | lr 9.76e-04 | 199.9s
Epoch   4/30 | train loss 2.1923 acc 0.3659 | val loss 1.9266 acc 0.4345 | lr 9.57e-04 | 208.9s
Epoch   5/30 | train loss 1.7621 acc 0.4801 | val loss 1.3322 acc 0.6021 | lr 9.33e-04 | 205.4s
Epoch   6/30 | train loss 1.2706 acc 0.6164 | val loss 0.9375 acc 0.7120 | lr 9.05e-04 | 220.0s
Epoch   7/30 | train loss 0.9894 acc 0.6982 | val loss 0.7605 acc 0.7710 | lr 8.72e-04 | 211.4s
Epoch   8/30 | train loss 0.8265 acc 0.7455 | val loss 0.6659 acc 0.7975 | lr 8.35e-04 | 220.5s
Epoch   9/30 | train loss 0.7319 acc 0.7735 | val loss 0.5916 acc 0.8192 | lr 7.94e-04 | 220.5s
Epoch  10/30 | train loss 0.6488 acc 0.7985 | val loss 0.5491 acc 0.8316 | lr 7.50e-04 | 219.7s
Epoch  11/30 | train loss 0.5792 acc 0.8207 | val loss 0.4749 acc 0.8567 | lr 7.04e-04 | 221.9s
Epoch  12/30 | train loss 0.5294 acc 0.8352 | val loss 0.4539 acc 0.8612 | lr 6.55e-04 | 228.7s
Epoch  13/30 | train loss 0.4821 acc 0.8490 | val loss 0.4410 acc 0.8652 | lr 6.04e-04 | 226.4s
Epoch  14/30 | train loss 0.4401 acc 0.8616 | val loss 0.4296 acc 0.8690 | lr 5.53e-04 | 219.7s
Epoch  15/30 | train loss 0.4048 acc 0.8719 | val loss 0.4338 acc 0.8720 | lr 5.01e-04 | 214.9s
Epoch  16/30 | train loss 0.3741 acc 0.8811 | val loss 0.3875 acc 0.8818 | lr 4.48e-04 | 216.2s
Epoch  17/30 | train loss 0.3428 acc 0.8917 | val loss 0.3916 acc 0.8830 | lr 3.97e-04 | 807.9s
Epoch  18/30 | train loss 0.3158 acc 0.8998 | val loss 0.3959 acc 0.8847 | lr 3.46e-04 | 180.6s
Epoch  19/30 | train loss 0.2893 acc 0.9074 | val loss 0.3680 acc 0.8900 | lr 2.97e-04 | 208.9s
Epoch  20/30 | train loss 0.2632 acc 0.9154 | val loss 0.3681 acc 0.8969 | lr 2.51e-04 | 215.3s
Epoch  21/30 | train loss 0.2422 acc 0.9224 | val loss 0.3622 acc 0.8992 | lr 2.07e-04 | 208.8s
Epoch  22/30 | train loss 0.2218 acc 0.9284 | val loss 0.3712 acc 0.9001 | lr 1.66e-04 | 213.8s
Epoch  23/30 | train loss 0.2029 acc 0.9346 | val loss 0.3640 acc 0.9022 | lr 1.29e-04 | 208.3s
Epoch  24/30 | train loss 0.1865 acc 0.9399 | val loss 0.3827 acc 0.9004 | lr 9.64e-05 | 211.4s
Epoch  25/30 | train loss 0.1724 acc 0.9446 | val loss 0.3718 acc 0.9050 | lr 6.79e-05 | 211.9s
Epoch  26/30 | train loss 0.1624 acc 0.9475 | val loss 0.3753 acc 0.9083 | lr 4.42e-05 | 212.7s
Epoch  27/30 | train loss 0.1538 acc 0.9500 | val loss 0.3718 acc 0.9058 | lr 2.54e-05 | 212.6s
Epoch  28/30 | train loss 0.1474 acc 0.9528 | val loss 0.3792 acc 0.9071 | lr 1.19e-05 | 209.9s
Epoch  29/30 | train loss 0.1422 acc 0.9546 | val loss 0.3818 acc 0.9074 | lr 3.74e-06 | 209.9s
Epoch  30/30 | train loss 0.1409 acc 0.9550 | val loss 0.3807 acc 0.9075 | lr 1.00e-06 | 210.7s
"""

pat = re.compile(
    r"Epoch\s+(\d+)/30 \| train loss ([\d.]+) acc ([\d.]+) \| val loss ([\d.]+) acc ([\d.]+)"
)

def parse(log):
    epochs, tl, ta, vl, va = [], [], [], [], []
    for m in pat.finditer(log):
        epochs.append(int(m.group(1)))
        tl.append(float(m.group(2)))
        ta.append(float(m.group(3)))
        vl.append(float(m.group(4)))
        va.append(float(m.group(5)))
    return epochs, tl, ta, vl, va

cnn  = parse(CNN_LOG)
ast  = parse(AST_LOG)
x    = cnn[0]

# --- Plot ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Colours
C_CNN  = "#2563eb"   # blue
C_AST  = "#dc2626"   # red

# Loss
ax1.plot(x, cnn[1], color=C_CNN, lw=1.5, linestyle="--",  label="CNN train")
ax1.plot(x, cnn[3], color=C_CNN, lw=2,                    label="CNN val")
ax1.plot(x, ast[1], color=C_AST, lw=1.5, linestyle="--",  label="AST train")
ax1.plot(x, ast[3], color=C_AST, lw=2,                    label="AST val")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Cross-Entropy Loss")
ax1.set_title("Training & Validation Loss")
ax1.legend(fontsize=8)
ax1.set_xlim(1, 30)
ax1.grid(True, alpha=0.3)

# Accuracy
ax2.plot(x, [v*100 for v in cnn[2]], color=C_CNN, lw=1.5, linestyle="--", label="CNN train")
ax2.plot(x, [v*100 for v in cnn[4]], color=C_CNN, lw=2,                   label="CNN val")
ax2.plot(x, [v*100 for v in ast[2]], color=C_AST, lw=1.5, linestyle="--", label="AST train")
ax2.plot(x, [v*100 for v in ast[4]], color=C_AST, lw=2,                   label="AST val")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.set_title("Training & Validation Accuracy")
ax2.legend(fontsize=8)
ax2.set_xlim(1, 30)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/training_curves.png", dpi=150, bbox_inches="tight")
print("Saved results/training_curves.png")
