"""Export the measurements used by the performance guide."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/evidence"
POLICIES = {"eager": "synchronous", "prefetch": "prefetch", "auto": "adaptive"}
CASES = {
    "reddit-batch-operators": ["reservoir_update", "reservoir_train", "materialize_k256"],
    "reddit-long-membership": ["shared_k1024"],
    "tgbl-comment-batch-operators": [
        "materialize_k128", "window_mamba_train_k128", "materialize_k256", "window_mamba_train_k256",
    ],
    "tgbl-comment-temporal-ops": ["window_aggregate_triton_vs_native", "window_uniform_k256"],
}


def records(name):
    return json.loads((ROOT / "benchmarks/results" / f"{name}-4080.json").read_text())


def paired_rows():
    yield ("experiment", "operation", "trial", "warmup", "steps", "before_ms", "after_ms",
           "before_peak_mib", "after_peak_mib")
    for experiment, operations in CASES.items():
        data = records(experiment)
        for op in operations:
            for trial, pair in enumerate(data["results"][op]["paired"], start=1):
                before, after = pair["before"], pair["after"]
                yield (experiment, op, trial, data["warmup"], data["steps"], float(before["ms"]),
                       float(after["ms"]), float(before["peak_mib"]), float(after["peak_mib"]))


def schedule_rows():
    yield ("K", "policy", "prefetch_used", "trial", "steps", "ms_per_step", "validation_ap", "peak_allocated_mib")
    for row in records("tgbl-comment-adaptive-prefetch")["timings"]:
        policy = POLICIES[row["mode"]]
        steady = row["steady"]
        prefetched = steady["schedule"]["selected_prefetch"] if policy == "adaptive" else policy == "prefetch"
        yield (int(row["k"]), policy, int(prefetched), int(row["rep"]) + 1, int(steady["batches"]),
               1000 * steady["elapsed_s"] / steady["batches"], float(row["val_ap"]),
               steady["peak_allocated_bytes"] / 2**20)


def placement_rows():
    yield ("K", "placement", "policy", "trial", "steps", "ms_per_step", "peak_allocated_mib",
           "peak_reserved_mib", "validation_ap")
    for row in records("tgbl-comment-resident-int8")["placement_comparison"]:
        placement = {"cuda": "device", "host": "host"}[row["placement"]]
        steps = int(row["timed_updates"])
        yield (int(row["k"]), placement, POLICIES[row["mode"]], int(row["rep"]) + 1, steps,
               1000 * row["elapsed_s"] / steps, row["peak_allocated_bytes"] / 2**20,
               row["peak_reserved_bytes"] / 2**20, float(row["val_ap"]))


def trace_rows():
    yield ("K", "policy", "steps", "wall_ms", "device_active_pct", "model_kernel_pct")
    for row in records("tgbl-comment-adaptive-prefetch")["profiles"]:
        _, k, mode = row["window"].split("_")
        policy = POLICIES[mode]
        yield (int(k), policy, int(row["steps"]), float(row["wall_ms"]),
               float(row["device_active_pct"]), float(row["model_kernel_pct"]))


def epoch_rows():
    yield ("model", "implementation", "epoch", "train_s", "val_ap", "test_ap")
    with (ROOT / "benchmarks/results/wikipedia-pair-training-4080.csv").open() as source:
        for row in csv.DictReader(source):
            if row["model"] in ("dygformer", "freedyg") and row["implementation"] in ("ref", "opt"):
                yield (row["model"], row["implementation"], int(row["epoch"]), float(row["train_s"]),
                       float(row["val_ap"]), float(row["test_ap"]) if row["test_ap"] else "")


def plot_windows():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    results = records("tgbl-comment-batch-operators")["results"]
    fig, ax = plt.subplots(figsize=(7.5, 2.6), layout="constrained")
    for offset, prefix, label, color in [
        (-0.17, "materialize", "Gather sampled rows", "#45419a"),
        (0.17, "window_mamba_train", "DyGMamba training step", "#218070"),
    ]:
        values = []
        for k in (128, 256):
            pairs = results[f"{prefix}_k{k}"]["paired"]
            values.append(median(p["before"]["ms"] for p in pairs) / median(p["after"]["ms"] for p in pairs))
        bars = ax.barh([y + offset for y in (0, 1)], values, 0.29, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.3f}×" if 1 < v < 1.01 else f"{v:.2f}×" for v in values], padding=4)
    ax.axvline(1, color="#666", linewidth=1, linestyle="--")
    ax.set(yticks=[0, 1], yticklabels=["K = 128", "K = 256"], xlim=(0, 4), xticks=range(5),
           xlabel="Speedup over separate gathers (1× = equal time)")
    ax.invert_yaxis()
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.savefig(OUTPUT / "window-speedup.png", dpi=170, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the checked-in CSV files to the measurements")
    parser.add_argument("--plot", action="store_true", help="Rebuild the figure (requires Matplotlib)")
    args = parser.parse_args()
    for filename, rows in [("paired.csv", paired_rows()), ("schedule.csv", schedule_rows()), ("activity.csv", trace_rows()),
                           ("epochs.csv", epoch_rows()), ("placement.csv", placement_rows())]:
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="\n").writerows(rows)
        path = OUTPUT / filename
        if args.check:
            if path.read_text() != buffer.getvalue():
                raise SystemExit(f"Regenerate {filename} with {Path(__file__).name}")
        else:
            path.write_text(buffer.getvalue())
    if args.plot:
        plot_windows()
