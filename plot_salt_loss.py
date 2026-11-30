"""Plot measured SALT losses, distinguishing training from best-adapter re-evaluation."""

import argparse
import ast
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def read_losses(path):
    training, validation = {}, {}
    training_finished = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        try:
            record = ast.literal_eval(line)
        except (SyntaxError, ValueError):
            # A running process may be partway through writing its next line.
            continue
        if not isinstance(record, dict):
            continue
        if "train_runtime" in record:
            training_finished = True
        for key, series in (("loss", training), ("eval_loss", validation)):
            # After Trainer finishes, train_salt.py reloads and evaluates the best
            # adapter. That result is not the final step's training checkpoint.
            if key == "eval_loss" and training_finished:
                continue
            if key in record:
                epoch = float(record.get("epoch", 0.0))
                loss = float(record[key])
                if math.isfinite(epoch) and math.isfinite(loss):
                    series[epoch] = loss
    return sorted(training.items()), sorted(validation.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=ROOT / "outputs/salt-luganda-full.log")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/salt-luganda-loss.png")
    args = parser.parse_args()
    summary_path = args.log.with_suffix("") / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    training, validation = read_losses(args.log)
    if not training or not validation:
        raise SystemExit("Need at least one training loss and one validation loss in the log.")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor="white")
    ax.plot(*zip(*training), color="#2563eb", linewidth=1.8, alpha=0.85,
            label="Training loss (logged batch averages)")
    ax.plot(*zip(*validation), color="#dc6b20", linewidth=2.3, marker="o", markersize=6,
            label="Validation loss (all 496 development examples)")

    first_epoch, first_loss = validation[0]
    last_epoch, last_loss = validation[-1]
    ax.annotate(f"Base: {first_loss:.3f}", (first_epoch, first_loss),
                xytext=(12, 12), textcoords="offset points", color="#934513")
    if summary:
        best_epoch, best_loss = min(validation, key=lambda point: point[1])
        checkpoint = Path(summary["best_checkpoint"]).name
        ax.scatter([best_epoch], [best_loss], marker="*", s=160, color="#087f5b",
                   edgecolors="white", linewidths=0.6, zorder=5,
                   label=f"Best checkpoint ({checkpoint.removeprefix('checkpoint-')})")
        ax.annotate(f"Best: {best_loss:.3f} at epoch {best_epoch:.3f}",
                    (best_epoch, best_loss), xytext=(-12, -42),
                    textcoords="offset points", ha="right", color="#087f5b")
    elif len(validation) > 1:
        ax.annotate(f"Latest validation: {last_loss:.3f}", (last_epoch, last_loss),
                    xytext=(-10, -28), textcoords="offset points", ha="right", color="#934513")

    latest_epoch = max(training[-1][0], validation[-1][0])
    ax.set_title("SALT English → Luganda: training and validation loss", loc="left",
                 fontsize=16, weight="bold", pad=28)
    status = (f"Training completed at epoch {summary['epochs_completed']:.3f} · early stopping · {summary['optimizer_steps']:,} updates"
              if summary else f"Recorded through epoch {latest_epoch:.3f} · lower loss is better")
    ax.text(0, 1.025, status,
            transform=ax.transAxes, color="#555555", fontsize=10)
    ax.set_xlabel("Epoch (1 epoch = one complete pass through 23,915 training examples)", labelpad=12)
    ax.set_ylabel("Mean per-example target-token cross-entropy", labelpad=10)
    ax.set_xlim(left=-0.003 * max(latest_epoch, 0.01))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(y=0.18, x=0.04)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(0.09, 0.035,
             "Validation at epoch 0 is the untrained base. Lines connect recorded values; no smoothing or forecasts.",
             fontsize=9, color="#555555")
    if summary:
        fig.text(0.09, 0.065,
                 f"Last training validation: {last_loss:.4f}. Best adapter re-evaluated after stopping: {summary['selected_dev_loss']:.4f}.",
                 fontsize=9, color="#555555")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84,
                        bottom=0.21 if summary else 0.17)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white")
    fig.savefig(args.output.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["series", "epoch", "loss"])
        for name, series in (("training", training), ("validation", validation)):
            writer.writerows((name, epoch, loss) for epoch, loss in series)

    print(f"Saved graph: {args.output}")
    print(f"Training points: {len(training)}; validation points: {len(validation)}")
    print(f"Latest training loss: {training[-1][1]:.4f} at epoch {training[-1][0]:.4f}")
    print(f"Validation loss: {first_loss:.4f} → {last_loss:.4f}")


if __name__ == "__main__":
    main()
