
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import json

ROOT = Path(
    "/kaggle/working/HERA_Final_Test_Results"
)

data = torch.load(
    ROOT / "test_outputs.pt",
    map_location="cpu",
    weights_only=True
)

labels = data["labels"].numpy()

original = data["original_probabilities"].numpy()
calibrated = data["calibrated_probabilities"].numpy()

temperature = data["temperature"]

assert len(labels) == 366
assert original.shape == (366, 5)
assert calibrated.shape == (366, 5)

assert np.isfinite(temperature) and temperature > 0

assert np.isfinite(original).all()
assert np.isfinite(calibrated).all()

assert np.allclose(original.sum(axis=1), 1)
assert np.allclose(calibrated.sum(axis=1), 1)

assert np.array_equal(
    original.argmax(axis=1),
    calibrated.argmax(axis=1)
)

# Calculate calibration metrics

def evaluate_calibration(probs, labels):

    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = predictions == labels

    nll = -np.mean(
        np.log(
            np.clip(
                probs[np.arange(len(labels)), labels],
                1e-12,
                1.0
            )
        )
    )

    one_hot = np.eye(5)[labels]

    brier = np.mean(
        np.sum((probs - one_hot) ** 2, axis=1)
    )

    edges = np.linspace(0, 1, 11)

    ece = 0.0
    mce = 0.0
    records = []

    for i in range(10):

        lower = edges[i]
        upper = edges[i + 1]

        if i == 0:
            mask = (
                (confidence >= lower)
                & (confidence <= upper)
            )
        else:
            mask = (
                (confidence > lower)
                & (confidence <= upper)
            )

        count = int(mask.sum())

        if count > 0:

            accuracy = correct[mask].mean()
            avg_confidence = confidence[mask].mean()

            gap = abs(accuracy - avg_confidence)

            ece += count / len(labels) * gap
            mce = max(mce, gap)

        else:

            accuracy = np.nan
            avg_confidence = np.nan
            gap = np.nan

        records.append({
            "bin_lower": lower,
            "bin_upper": upper,
            "count": count,
            "accuracy": accuracy,
            "mean_confidence": avg_confidence,
            "calibration_gap": gap
        })

    metrics = {
        "accuracy": correct.mean(),
        "mean_confidence": confidence.mean(),
        "negative_log_likelihood": nll,
        "brier_score": brier,
        "ece": ece,
        "mce": mce
    }

    return metrics, pd.DataFrame(records)


before, before_bins = evaluate_calibration(
    original, labels
)

after, after_bins = evaluate_calibration(
    calibrated, labels
)

assert before_bins["count"].sum() == 366
assert after_bins["count"].sum() == 366

comparison = pd.DataFrame([
    {
        "metric": metric,
        "before_calibration": before[metric],
        "after_calibration": after[metric],
        "difference": after[metric] - before[metric]
    }
    for metric in before
])

comparison.to_csv(
    ROOT / "test_calibration_metrics.csv",
    index=False
)

before_bins.to_csv(
    ROOT / "test_before_calibration_bins.csv",
    index=False
)

after_bins.to_csv(
    ROOT / "test_after_calibration_bins.csv",
    index=False
)

print("=" * 65)
print("HERA HELD-OUT TEST CALIBRATION")
print("=" * 65)

print("Test samples:", len(labels))
print("Frozen temperature:", temperature)

print("\nCALIBRATION METRICS")
print(comparison.round(6).to_string(index=False))

print("\nBEFORE CALIBRATION")
print(before_bins.round(6).to_string(index=False))

print("\nAFTER CALIBRATION")
print(after_bins.round(6).to_string(index=False))

ece_change = (
    (before["ece"] - after["ece"])
    / before["ece"] * 100
    if before["ece"] > 0 else np.nan
)

print("\nRelative ECE reduction:",
      round(ece_change, 2), "%")

# Generate reliability diagrams

fig, axes = plt.subplots(
    1, 2, figsize=(12, 5)
)

for ax, bins, metrics, title in [
    (
        axes[0],
        before_bins,
        before,
        "Before Temperature Scaling"
    ),
    (
        axes[1],
        after_bins,
        after,
        "After Temperature Scaling"
    )
]:

    valid = bins[bins["count"] > 0]

    ax.plot(
        [0, 1], [0, 1],
        "--",
        color="black",
        label="Perfect calibration"
    )

    ax.plot(
        valid["mean_confidence"],
        valid["accuracy"],
        marker="o",
        linewidth=2,
        color="#2166ac",
        label="HERA"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_aspect("equal")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Observed Accuracy")

    ax.set_title(
        f"{title}\n"
        f"ECE = {metrics['ece']:.4f}"
    )

    ax.legend(loc="upper left")
    ax.grid(alpha=0.2)

fig.suptitle(
    "HERA Held-Out Test Reliability Diagrams",
    fontsize=15
)

plt.tight_layout()

fig.savefig(
    ROOT / "test_reliability_diagram.png",
    dpi=300,
    bbox_inches="tight"
)

fig.savefig(
    ROOT / "test_reliability_diagram.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("\nTemperature refitted: False")
print("Model predictions changed: False")
print("PHASE 39E: COMPLETE")

