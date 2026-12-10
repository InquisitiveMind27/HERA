
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    roc_auc_score
)

ROOT = Path(
    "/kaggle/working/HERA_Final_Test_Results"
)

N_BOOTSTRAP = 10000
SEED = 2026
# Confidence threshold is loaded from saved experimental outputs.

rng = np.random.default_rng(SEED)

data = torch.load(
    ROOT / "test_outputs.pt",
    map_location="cpu",
    weights_only=True
)

labels = data["labels"].numpy()

original = data[
    "original_probabilities"
].numpy().astype(np.float64)

calibrated = data[
    "calibrated_probabilities"
].numpy().astype(np.float64)

assert len(labels) == 366
assert original.shape == (366, 5)
assert calibrated.shape == (366, 5)

THRESHOLD = float(data["confidence_threshold"])
assert float(data["temperature"]) > 0

assert np.array_equal(
    original.argmax(axis=1),
    calibrated.argmax(axis=1)
)

CLASSES = np.arange(5)

# Calibration metrics

def calibration_metrics(probs, y):

    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y

    nll = -np.mean(
        np.log(
            np.clip(
                probs[np.arange(len(y)), y],
                1e-12,
                1.0
            )
        )
    )

    brier = np.mean(
        np.sum(
            (probs - np.eye(5)[y]) ** 2,
            axis=1
        )
    )

    edges = np.linspace(0, 1, 11)
    ece = 0.0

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

        if mask.any():

            gap = abs(
                correct[mask].mean()
                - confidence[mask].mean()
            )

            ece += mask.mean() * gap

    return ece, nll, brier


# Calculate all metrics for a sample

def calculate_metrics(indices):

    y = labels[indices]

    raw = original[indices]
    cal = calibrated[indices]

    pred = raw.argmax(axis=1)
    confidence = raw.max(axis=1)

    correct = pred == y
    errors = np.abs(pred - y)
    severe = errors >= 2

    retained = confidence >= THRESHOLD
    deferred = ~retained

    accuracy = correct.mean()

    metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy_score(
            y, pred
        ),
        "macro_f1": f1_score(
            y, pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),
        "quadratic_weighted_kappa": cohen_kappa_score(
            y, pred,
            weights="quadratic"
        ),
        "within_one_class_accuracy": (
            errors <= 1
        ).mean(),
        "mean_absolute_class_error": errors.mean(),
        "severe_error_rate": severe.mean(),
        "coverage": retained.mean()
    }

    # Selective classification

    if retained.any():

        selective_accuracy = correct[retained].mean()

        selective_severe_rate = severe[retained].mean()

        metrics.update({
            "selective_accuracy": selective_accuracy,
            "selective_macro_f1": f1_score(
                y[retained],
                pred[retained],
                labels=CLASSES,
                average="macro",
                zero_division=0
            ),
            "selective_severe_error_rate":
                selective_severe_rate,
            "selective_mean_absolute_class_error":
                errors[retained].mean(),
            "selective_within_one_class_accuracy":
                (errors[retained] <= 1).mean(),
            "accuracy_gain":
                selective_accuracy - accuracy,
            "severe_error_rate_reduction":
                severe.mean() - selective_severe_rate,
            "relative_error_reduction": (
                (selective_accuracy - accuracy)
                / (1 - accuracy)
                if accuracy < 1 else np.nan
            )
        })

    else:

        for key in [
            "selective_accuracy",
            "selective_macro_f1",
            "selective_severe_error_rate",
            "selective_mean_absolute_class_error",
            "selective_within_one_class_accuracy",
            "accuracy_gain",
            "severe_error_rate_reduction",
            "relative_error_reduction"
        ]:
            metrics[key] = np.nan

    metrics["severe_error_capture_rate"] = (
        (severe & deferred).sum() / severe.sum()
        if severe.any() else np.nan
    )

    # Uncertainty detection

    metrics["error_detection_auroc"] = (
        roc_auc_score(~correct, 1 - confidence)
        if len(np.unique(correct)) == 2
        else np.nan
    )

    order = np.argsort(
        -confidence,
        kind="stable"
    )

    risk = np.cumsum(
        (~correct)[order]
    ) / np.arange(1, len(y) + 1)

    metrics["aurc"] = risk.mean()

    # Calibration

    ece_before, nll_before, brier_before = (
        calibration_metrics(raw, y)
    )

    ece_after, nll_after, brier_after = (
        calibration_metrics(cal, y)
    )

    metrics.update({
        "ece_before": ece_before,
        "ece_after": ece_after,
        "ece_reduction": ece_before - ece_after,

        "nll_before": nll_before,
        "nll_after": nll_after,
        "nll_reduction": nll_before - nll_after,

        "brier_before": brier_before,
        "brier_after": brier_after,
        "brier_reduction": brier_before - brier_after
    })

    return metrics


# Original test estimates

point_estimates = calculate_metrics(
    np.arange(len(labels))
)

print("=" * 65)
print("HERA BOOTSTRAP CONFIDENCE INTERVALS")
print("=" * 65)

print("Test images:", len(labels))
print("Bootstrap resamples:", N_BOOTSTRAP)
print("Random seed:", SEED)
print("Confidence level: 95%")
print("Resampling unit: Image")
print("Frozen threshold:", THRESHOLD)

# Paired bootstrap resampling

bootstrap_records = []

for _ in tqdm(
    range(N_BOOTSTRAP),
    desc="Bootstrap resampling"
):

    indices = rng.integers(
        0,
        len(labels),
        size=len(labels)
    )

    bootstrap_records.append(
        calculate_metrics(indices)
    )

bootstrap_df = pd.DataFrame(
    bootstrap_records
)

bootstrap_df.to_csv(
    ROOT / "test_bootstrap_samples.csv",
    index=False
)

# Percentile confidence intervals

records = []

for metric, estimate in point_estimates.items():

    values = bootstrap_df[metric].dropna()

    lower = np.percentile(values, 2.5)
    upper = np.percentile(values, 97.5)

    records.append({
        "metric": metric,
        "point_estimate": estimate,
        "bootstrap_mean": values.mean(),
        "bootstrap_std": values.std(ddof=1),
        "ci_lower_95": lower,
        "ci_upper_95": upper,
        "valid_resamples": len(values)
    })

results = pd.DataFrame(records)

results.to_csv(
    ROOT / "test_bootstrap_confidence_intervals.csv",
    index=False
)

print("\n95% BOOTSTRAP CONFIDENCE INTERVALS")

print(
    results[
        [
            "metric",
            "point_estimate",
            "ci_lower_95",
            "ci_upper_95",
            "valid_resamples"
        ]
    ].round(6).to_string(index=False)
)

# Figure 1: Main performance confidence intervals

selected_metrics = {
    "accuracy": "Overall accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "macro_f1": "Macro F1",
    "quadratic_weighted_kappa": "Quadratic weighted kappa",
    "within_one_class_accuracy": "Within-one-class accuracy",
    "selective_accuracy": "Selective accuracy",
    "selective_macro_f1": "Selective macro F1",
    "coverage": "Coverage",
    "severe_error_capture_rate": "Severe error capture",
    "error_detection_auroc": "Error detection AUROC"
}

plot_df = (
    results.set_index("metric")
    .loc[list(selected_metrics.keys())]
)

fig, ax = plt.subplots(figsize=(10, 7))

positions = np.arange(len(plot_df))

ax.hlines(
    positions,
    plot_df["ci_lower_95"],
    plot_df["ci_upper_95"],
    color="#2166ac",
    linewidth=2
)

ax.scatter(
    plot_df["point_estimate"],
    positions,
    color="#2166ac",
    s=50,
    zorder=3
)

ax.set_yticks(positions)
ax.set_yticklabels(selected_metrics.values())

ax.invert_yaxis()
ax.set_xlim(0, 1.05)

ax.set_xlabel("Metric value")
ax.set_title(
    "HERA Held-Out Test Performance\n"
    "95% Image-Level Bootstrap Confidence Intervals"
)

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

for extension in ["png", "pdf"]:
    fig.savefig(
        ROOT / f"test_bootstrap_performance.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# Figure 2: Paired improvements

improvement_metrics = {
    "accuracy_gain": "Selective accuracy gain",
    "severe_error_rate_reduction": "Severe error rate reduction",
    "ece_reduction": "ECE reduction",
    "nll_reduction": "NLL reduction",
    "brier_reduction": "Brier score reduction"
}

fig, axes = plt.subplots(
    len(improvement_metrics),
    1,
    figsize=(9, 10)
)

for ax, (metric, title) in zip(
    axes, improvement_metrics.items()
):

    row = results[
        results["metric"] == metric
    ].iloc[0]

    values = bootstrap_df[metric].dropna()

    ax.hist(
        values,
        bins=45,
        color="#92b9d8",
        edgecolor="white"
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        label="No improvement"
    )

    ax.axvline(
        row["point_estimate"],
        color="#2166ac",
        linewidth=2,
        label="Observed improvement"
    )

    ax.axvline(
        row["ci_lower_95"],
        color="#b2182b",
        linestyle=":"
    )

    ax.axvline(
        row["ci_upper_95"],
        color="#b2182b",
        linestyle=":",
        label="95% confidence interval"
    )

    ax.set_title(title)
    ax.set_ylabel("Frequency")

axes[0].legend(fontsize=8)

fig.suptitle(
    "HERA Paired Bootstrap Improvement Analysis",
    fontsize=15
)

plt.tight_layout()

for extension in ["png", "pdf"]:
    fig.savefig(
        ROOT / f"test_bootstrap_improvements.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nBootstrap tables saved.")
print("Four research figure files saved.")
print("Patient-level independence verified: False")
print("Model retraining performed: False")
print("Threshold refitted: False")
print("PHASE 39G: COMPLETE")

