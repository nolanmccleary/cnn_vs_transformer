import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from sklearn.metrics import confusion_matrix

from config import device, get_config
from dataset import CLASSES, get_dataloaders
from train import build_model


@torch.no_grad()
def evaluate_model(model, loader, dev):
    """Returns (accuracy, preds_list, labels_list)."""
    model.eval()
    all_preds = []
    all_labels = []
    correct = 0
    total = 0

    for specs, labels in loader:
        specs = specs.to(dev)
        logits = model(specs)
        preds = logits.argmax(1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())
        correct += sum(p == l for p, l in zip(preds, labels.tolist()))
        total += labels.size(0)

    return correct / total, all_preds, all_labels


def load_model(model_name, cfg):
    ckpt_path = cfg.checkpoint_path
    if not ckpt_path.exists():
        print(f"ERROR: No checkpoint found at {ckpt_path}")
        print(f"Run: python train.py --model {model_name}")
        sys.exit(1)

    model = build_model(model_name, cfg.num_classes).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded {model_name} checkpoint from epoch {ckpt['epoch']+1} (val_acc={ckpt['val_acc']:.4f})")
    return model


def save_confusion_matrices(results: dict, results_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(28, 12))
    for ax, (name, data) in zip(axes, results.items()):
        cm = confusion_matrix(data["labels"], data["preds"], normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{name.upper()} — Test Acc: {data['test_acc']:.4f}", fontsize=14)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=90, fontsize=5)
        ax.set_yticklabels(CLASSES, fontsize=5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out = Path(results_dir) / "confusion_matrices.png"
    plt.savefig(out, dpi=150)
    print(f"Saved confusion matrices → {out}")
    return out


def main():
    cfg_cnn = get_config("cnn")
    cfg_ast = get_config("transformer")

    _, _, test_loader = get_dataloaders(cfg_cnn)

    cnn_model = load_model("cnn", cfg_cnn)
    ast_model = load_model("transformer", cfg_ast)

    print("\nEvaluating on test set...")
    results = {}
    for name, model, cfg in [
        ("cnn", cnn_model, cfg_cnn),
        ("transformer", ast_model, cfg_ast),
    ]:
        test_acc, preds, labels = evaluate_model(model, test_loader, device)
        param_count = sum(p.numel() for p in model.parameters())
        results[name] = {
            "test_acc": test_acc,
            "param_count": param_count,
            "preds": preds,
            "labels": labels,
        }
        print(f"  {name:12s}: test_acc={test_acc:.4f}  params={param_count:,}")

    # Print comparison table
    print("\n" + "=" * 55)
    print(f"{'Model':<14} {'Test Acc':>10} {'Params':>12}")
    print("-" * 55)
    for name, data in results.items():
        print(f"{name:<14} {data['test_acc']:>10.4f} {data['param_count']:>12,}")
    print("=" * 55)

    # Save local confusion matrix plot
    cm_path = save_confusion_matrices(results, cfg_cnn.results_dir)

    # Log to wandb
    wandb.init(project="speech-commands", name="evaluation", job_type="eval")
    for name, data in results.items():
        wandb.summary[f"{name}_test_acc"] = data["test_acc"]
        wandb.summary[f"{name}_param_count"] = data["param_count"]
        wandb.log({
            f"{name}_confusion_matrix": wandb.plot.confusion_matrix(
                probs=None,
                y_true=data["labels"],
                preds=data["preds"],
                class_names=CLASSES,
            )
        })
    wandb.log({"confusion_matrices_figure": wandb.Image(str(cm_path))})
    wandb.finish()


if __name__ == "__main__":
    main()
