import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42})

COLORS = {"diart": "#1f6fd6", "Tuned diart": "#d4640f", "Step 2 scorer": "#8550e0", "Graph noturn": "#1b7f4f"}
RUNS = {"diart": "variant1b/diart_replay", "Tuned diart": "variant1b/v1b_c0.0_d0.975",
        "Step 2 scorer": "variant2b/v2_round2_o1.0", "Graph noturn": "variant2_graph/g_noturn_round3_o1.0",
        "Expert": "variant2_graph/g_oracle"}
COMPARISONS = {"diart": "graph noturn vs diart", "Tuned diart": "graph noturn vs tuned diart",
               "Step 2 scorer": "graph noturn vs step 2 scorer"}
DATASETS = ["ami", "icsi", "notsofar", "voxconverse"]
LABELS = ["AMI", "ICSI", "NOTSOFAR-1", "VoxConv.", "All"]
LATENCIES = {"5": "variant2_graph/bootstrap_test.csv", "1": "latency/bootstrap_test_l1.csv",
             "0.5": "latency/bootstrap_test_l0.5.csv"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw the result figures of the report from the stored results.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/report/figures"))
    return parser.parse_args()


def dataset_der(results: Path, run: str) -> list[float]:
    return [json.loads((results / run / "test" / name / "scores.json").read_text())["der"] for name in DATASETS]


def pooled_der(table: pd.DataFrame) -> dict:
    rows = table[table["dataset"] == "all"].set_index("comparison")
    pooled = {name: rows.loc[comparison, "der_reference"] for name, comparison in COMPARISONS.items()}
    pooled["Graph noturn"] = rows.loc[COMPARISONS["diart"], "der_candidate"]
    return pooled


def expert_der(results: Path) -> float:
    table = pd.read_csv(results / "variant2_graph_true/bootstrap_true_vs_predicted.csv")
    row = table[(table["dataset"] == "all") & (table["comparison"] == "true turn vs expert")]
    return float(row["der_reference"].iloc[0])


def der_figure(results: Path, out: Path) -> None:
    pooled = pooled_der(pd.read_csv(results / LATENCIES["5"]))
    pooled["Expert"] = expert_der(results)
    values = {name: dataset_der(results, run) + [pooled[name]] for name, run in RUNS.items()}
    figure, axis = plt.subplots(figsize=(6.8, 2.1))
    width = 0.19
    for index, name in enumerate(COLORS):
        positions = [x + (index - 1.5) * width for x in range(len(LABELS))]
        axis.bar(positions, values[name], width, color=COLORS[name], label=name)
        axis.text(positions[-1], values[name][-1] + 0.8, f"{values[name][-1]:.1f}", ha="center", fontsize=6.5)
    for x, value in enumerate(values["Expert"]):
        axis.plot([x - 2 * width, x + 2 * width], [value, value], "--", color="#555555", linewidth=1.0,
                  label="Expert (upper bound)" if x == 0 else None)
    axis.set_xticks(range(len(LABELS)), LABELS)
    axis.set_ylabel("DER (%)")
    axis.set_ylim(0, 55)
    axis.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "der.pdf", bbox_inches="tight")


def latency_figure(results: Path, out: Path) -> None:
    series = [pooled_der(pd.read_csv(results / path)) for path in LATENCIES.values()]
    figure, axis = plt.subplots(figsize=(3.3, 1.9))
    for name, color in COLORS.items():
        values = [point[name] for point in series]
        axis.plot(range(len(values)), values, "-o", color=color, markersize=3.5, linewidth=1.4)
        axis.text(len(values) - 0.92, values[-1], name, color=color, va="center", fontsize=6.5)
    axis.set_xticks(range(len(LATENCIES)), list(LATENCIES))
    axis.set_xlim(-0.2, 2.9)
    axis.set_xlabel("latency (s)")
    axis.set_ylabel("test DER (%)")
    figure.tight_layout()
    figure.savefig(out / "latency.pdf", bbox_inches="tight")


def tuning_figure(results: Path, out: Path) -> None:
    beta = pd.read_csv(results / "variant1/beta_tuning.csv")
    graph = pd.read_csv(results / "variant1b/graph.csv")
    zero = graph.loc[graph["graph"] == 0, "der"].iloc[0]
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 1.9))
    styles = {"full": ("#1f6fd6", "o", "prior trained with graph"),
              "none": ("#d4640f", "s", "prior trained without graph")}
    for model, (color, marker, label) in styles.items():
        part = beta[beta["model"] == model]
        axes[0].plot(part["beta"], part["der"], marker=marker, color=color, markersize=3.5, linewidth=1.4,
                     label=label)
        part = graph[graph["model"] == model].sort_values("graph")
        axes[1].plot([0.0, *part["graph"]], [zero, *part["der"]], marker=marker, color=color, markersize=3.5,
                     linewidth=1.4)
    axes[0].axhline(beta.loc[beta["beta"] == 0, "der"].iloc[0], linestyle="--", color="#555555", linewidth=0.9)
    axes[1].axhline(zero, linestyle="--", color="#555555", linewidth=0.9)
    axes[0].set(xlabel=r"turn-taking weight $\beta$", ylabel="dev DER (%)",
                title="(a) Variant 1: global turn-taking prior")
    axes[1].set(xlabel="graph weight", ylabel="dev DER (%)", title="(b) Variant 1B: per-pair graph term")
    for axis in axes:
        axis.title.set_fontsize(8)
    figure.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08),
                  fontsize=7)
    figure.tight_layout()
    figure.savefig(out / "negative.pdf", bbox_inches="tight")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    der_figure(args.results, args.out)
    latency_figure(args.results, args.out)
    tuning_figure(args.results, args.out)


if __name__ == "__main__":
    main()
