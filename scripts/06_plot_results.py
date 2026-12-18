"""Generate the five Bab 6 summary figures from evaluated run results."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents.common.prompts import prune_schema  # noqa: E402
from config import (  # noqa: E402
    DATA_ROOT,
    PROJECT_ROOT,
    RESULTS_ROOT,
    SCHEMA_CACHE_ROOT,
    SCHEMA_METADATA_PATH,
)

DOCS_MEDIA_DIR = PROJECT_ROOT / "docs" / "skripsi" / "media"
SCENARIOS = list("ABCDEFGHIJKL")
ARCH_PAIRS = [
    ("A", "B", "Qwen (+ev)"),
    ("G", "H", "Qwen (-ev)"),
    ("C", "D", "Llama (+ev)"),
    ("I", "J", "Llama (-ev)"),
    ("E", "F", "Mistral (+ev)"),
    ("K", "L", "Mistral (-ev)"),
]
MULTI_SCENARIOS = ["B", "H", "D", "J", "F", "L"]
MULTI_LABELS = [
    "B\n(Qwen +ev)",
    "H\n(Qwen -ev)",
    "D\n(Llama +ev)",
    "J\n(Llama -ev)",
    "F\n(Mistral +ev)",
    "L\n(Mistral -ev)",
]


def id_num(value: float, decimals: int = 1) -> str:
    """Format a number with Indonesian decimal commas."""
    return f"{value:.{decimals}f}".replace(".", ",")


def resolve_run_id(run_id: str | None) -> str:
    """Resolve the target run_id from CLI input or results/latest_run.json."""
    if run_id:
        return run_id
    latest_path = RESULTS_ROOT / "latest_run.json"
    if not latest_path.is_file():
        raise FileNotFoundError("results/latest_run.json not found; pass --run-id explicitly.")
    return json.loads(latest_path.read_text(encoding="utf-8"))["run_id"]


def load_run_data(run_root: Path) -> dict[str, Any]:
    """Load analysis summary, benchmark metadata, catalogs, records, and evaluations."""
    summary_path = run_root / "analysis" / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}. Run scripts/05_analyze.py first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cases = json.loads((DATA_ROOT / "mini_dev_postgresql.json").read_text(encoding="utf-8"))
    meta = {
        item["db_id"]: item
        for item in json.loads(SCHEMA_METADATA_PATH.read_text(encoding="utf-8"))
    }
    catalogs = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in SCHEMA_CACHE_ROOT.glob("*.json")
    }
    records: dict[tuple[str, int], dict[str, Any]] = {}
    evaluations: dict[tuple[str, int], dict[str, Any]] = {}
    for scenario in SCENARIOS:
        for case in cases:
            qid = case["question_id"]
            records[(scenario, qid)] = json.loads(
                (run_root / "records" / scenario / f"{qid}.json").read_text(encoding="utf-8")
            )
            evaluations[(scenario, qid)] = json.loads(
                (run_root / "evaluations" / scenario / f"{qid}.json").read_text(encoding="utf-8")
            )
    return {
        "summary": summary,
        "cases": cases,
        "meta": meta,
        "catalogs": catalogs,
        "records": records,
        "evaluations": evaluations,
    }


def plot_ex_scenarios(summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot Gambar 6.1: Execution Accuracy across the 12 scenarios."""
    models = ["Qwen2.5-Coder 7B", "Llama 3.1 8B", "Mistral 7B"]
    panels = [
        ("Dengan Evidence (A–F)", [("A", "B"), ("C", "D"), ("E", "F")]),
        ("Tanpa Evidence (G–L)", [("G", "H"), ("I", "J"), ("K", "L")]),
    ]
    x = np.arange(len(models))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (title, pairs) in zip(axes, panels):
        s_vals = [summary["scenarios"][left]["ex"]["mean"] * 100.0 for left, _ in pairs]
        m_vals = [summary["scenarios"][right]["ex"]["mean"] * 100.0 for _, right in pairs]
        bars1 = ax.bar(x - width / 2, s_vals, width=width, color="C0", label="Single-agent")
        bars2 = ax.bar(x + width / 2, m_vals, width=width, color="C1", label="Multi-agent")
        ax.bar_label(
            bars1,
            labels=[f"{left}: {id_num(val)}%" for (left, _), val in zip(pairs, s_vals)],
            padding=3,
            fontsize=8,
        )
        ax.bar_label(
            bars2,
            labels=[f"{right}: {id_num(val)}%" for (_, right), val in zip(pairs, m_vals)],
            padding=3,
            fontsize=8,
        )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 52)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Execution Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    out_path = out_dir / "bab6_ex_scenarios.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_latency_and_stops(summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot Gambar 6.2: Latency median/p95 and stop-reason composition."""
    x = np.arange(len(SCENARIOS))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    meds = [summary["scenarios"][s]["latency_seconds"]["median"] for s in SCENARIOS]
    p95s = [summary["scenarios"][s]["latency_seconds"]["p95"] for s in SCENARIOS]
    bar_colors = [
        "C1" if summary["scenario_design"][s]["architecture"] == "multi" else "C0"
        for s in SCENARIOS
    ]

    ax1.bar(x, meds, width=0.58, color=bar_colors)
    for i, (med, p95) in enumerate(zip(meds, p95s)):
        ax1.plot([i, i], [med, p95], color="black", linewidth=1.0, zorder=3)
        ax1.scatter([i], [p95], color="C3", marker="o", s=24, zorder=4)
        ax1.text(i, p95 + 0.5, id_num(p95, 1), ha="center", va="bottom", fontsize=7.5)
        if med >= 2.2:
            ax1.text(i, med / 2, id_num(med, 1), ha="center", va="center", fontsize=7.2, color="white")
        else:
            ax1.text(i + 0.16, med + 0.2, id_num(med, 1), ha="left", va="bottom", fontsize=7.0)

    ax1.axvline(5.5, color="gray", linestyle="--", linewidth=1.0)
    ax1.text(2.5, 29.5, "Dengan Evidence", ha="center", va="top", fontsize=8.5)
    ax1.text(8.5, 29.5, "Tanpa Evidence", ha="center", va="top", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(SCENARIOS)
    ax1.set_ylim(0, 31)
    ax1.set_ylabel("Latency (detik)")
    ax1.set_xlabel("Skenario Eksperimen")
    ax1.set_title("Distribusi Latency (Median dan Persentil ke-95)", pad=36)
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_axisbelow(True)

    handles1 = [
        Line2D([0], [0], color="C0", linewidth=8, label="Median Single-agent"),
        Line2D([0], [0], color="C1", linewidth=8, label="Median Multi-agent"),
        Line2D([0], [0], marker="o", color="black", markerfacecolor="C3", markeredgecolor="C3", markersize=5, label="Persentil ke-95"),
    ]
    ax1.legend(handles=handles1, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=8)

    stop_order = [
        ("execution_passed", "C0"),
        ("duplicate_revision", "C1"),
        ("retry_limit", "C2"),
        ("invalid_model_output", "C3"),
    ]
    bottom = np.zeros(len(SCENARIOS))
    for key, color in stop_order:
        vals = np.array([
            summary["scenarios"][s]["stop_reasons"].get(key, 0) / 500.0 * 100.0
            for s in SCENARIOS
        ])
        ax2.bar(x, vals, bottom=bottom, width=0.6, color=color, label=key)
        for i, (val, base) in enumerate(zip(vals, bottom)):
            if val >= 8.0:
                ax2.text(i, base + val / 2, f"{id_num(val, 1)}%", ha="center", va="center", fontsize=7.0, color="white")
        bottom += vals

    ax2.axvline(5.5, color="black", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(SCENARIOS)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Proporsi Lintasan (%)")
    ax2.set_xlabel("Skenario Eksperimen")
    ax2.set_title("Komposisi Alasan Penghentian Lintasan (n = 500)", pad=36)
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "bab6_latency_tokens_stops.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_arch_deltas(
    summary: dict[str, Any],
    cases: list[dict[str, Any]],
    records: dict[tuple[str, int], dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Plot Gambar 6.3: Paired architecture deltas on EX, VSR, and Token Consumption."""
    labels = [f"{left}-{right}\n{note}" for left, right, note in ARCH_PAIRS]
    y = np.arange(len(ARCH_PAIRS))[::-1]
    height = 0.35

    dex = [summary["pairs"][f"{left}-{right}"]["ex"]["mean"] * 100.0 for left, right, _ in ARCH_PAIRS]
    dvsr = [summary["pairs"][f"{left}-{right}"]["valid_sql"]["mean"] * 100.0 for left, right, _ in ARCH_PAIRS]
    dtok_all = [summary["pairs"][f"{left}-{right}"]["total_tokens"]["mean"] / 1000.0 for left, right, _ in ARCH_PAIRS]
    dtok_sens = []
    sens_n = []
    for left, right, _ in ARCH_PAIRS:
        diffs = [
            records[(right, case["question_id"])]["total_tokens"]
            - records[(left, case["question_id"])]["total_tokens"]
            for case in cases
            if records[(right, case["question_id"])].get("final_sql")
        ]
        dtok_sens.append(statistics.mean(diffs) / 1000.0)
        sens_n.append(len(diffs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), sharey=True)

    b1 = ax1.barh(y + height / 2, dex, height=height, color="C0", label="Delta EX (pp)")
    b2 = ax1.barh(y - height / 2, dvsr, height=height, color="C1", label="Delta Valid SQL Rate (pp)")
    ax1.axvline(0, color="black", linewidth=0.9)
    ax1.bar_label(b1, labels=[f"{'+' if v > 0 else ''}{id_num(v, 1)} pp" for v in dex], padding=3, fontsize=8)
    ax1.bar_label(b2, labels=[f"{'+' if v > 0 else ''}{id_num(v, 1)} pp" for v in dvsr], padding=3, fontsize=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(-23.5, 10.5)
    ax1.set_xlabel("Selisih (poin persentase, Multi minus Single)")
    ax1.set_title("Pengaruh Arsitektur terhadap EX dan Valid SQL Rate", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8.5)
    ax1.grid(axis="x", alpha=0.3)
    ax1.set_axisbelow(True)

    b3 = ax2.barh(y + height / 2, dtok_all, height=height, color="C0", label="Semua lintasan (n = 500)")
    b4 = ax2.barh(y - height / 2, dtok_sens, height=height, color="C2", label="Tanpa invalid_model_output")
    ax2.axvline(0, color="black", linewidth=0.9)
    ax2.bar_label(b3, labels=[f"{'+' if v > 0 else ''}{id_num(v, 2)}k" for v in dtok_all], padding=3, fontsize=8)
    ax2.bar_label(
        b4,
        labels=[f"{'+' if v > 0 else ''}{id_num(v, 2)}k (n={n})" for v, n in zip(dtok_sens, sens_n)],
        padding=3,
        fontsize=8,
    )
    ax2.set_xlim(-1.3, 3.8)
    ax2.set_xlabel("Selisih Token Consumption (ribu token, Multi minus Single)")
    ax2.set_title("Selisih Token: Keseluruhan vs Uji Sensitivitas", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8.5)
    ax2.grid(axis="x", alpha=0.3)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    out_path = out_dir / "bab6_arch_deltas.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def gold_tables_and_columns(
    meta: dict[str, dict[str, Any]], db_id: str, gold_sql: str
) -> tuple[set[str], dict[str, set[str]]]:
    """Extract referenced tables and columns from gold SQL using BIRD metadata."""
    group = meta[db_id]
    table_names = [name.lower() for name in group["table_names_original"]]
    sql_low = gold_sql.lower()
    gold_tables = {
        tbl for tbl in table_names
        if re.search(rf"(?<![a-z0-9_]){re.escape(tbl)}(?![a-z0-9_])", sql_low)
    }
    gold_cols: dict[str, set[str]] = defaultdict(set)
    for table_idx, col_name in group["column_names_original"]:
        if table_idx < 0:
            continue
        tbl = table_names[table_idx]
        col = col_name.lower()
        if tbl in gold_tables and re.search(rf"(?<![a-z0-9_]){re.escape(col)}(?![a-z0-9_])", sql_low):
            gold_cols[tbl].add(col)
    return gold_tables, gold_cols


def plot_selector_diagnostics(
    cases: list[dict[str, Any]],
    meta: dict[str, dict[str, Any]],
    catalogs: dict[str, dict[str, Any]],
    records: dict[tuple[str, int], dict[str, Any]],
    evaluations: dict[tuple[str, int], dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Plot Gambar 6.4: Pruned schema completeness and conditional EX."""
    stats_by_sc: dict[str, dict[str, list[int]]] = {}
    for scenario in MULTI_SCENARIOS:
        buckets = {"all": [0, 0], "col_miss": [0, 0], "tbl_miss": [0, 0]}
        for case in cases:
            qid = case["question_id"]
            focus = records[(scenario, qid)].get("schema_focus")
            if not isinstance(focus, dict) or focus.get("tables") is None:
                continue
            pruned = prune_schema(catalogs[case["db_id"]], focus)
            pruned_tables = {tbl["name"].lower() for tbl in (pruned.get("tables") or [])}
            pruned_cols = {
                tbl["name"].lower(): {col["name"].lower() for col in (tbl.get("columns") or [])}
                for tbl in (pruned.get("tables") or [])
            }
            gold_tables, gold_cols = gold_tables_and_columns(meta, case["db_id"], case["SQL"])
            if gold_tables - pruned_tables:
                bucket = "tbl_miss"
            elif any(bool(cols - pruned_cols.get(tbl, set())) for tbl, cols in gold_cols.items()):
                bucket = "col_miss"
            else:
                bucket = "all"
            buckets[bucket][0] += 1
            buckets[bucket][1] += evaluations[(scenario, qid)]["ex"]
        stats_by_sc[scenario] = buckets

    categories = [
        ("all", "Tabel & Kolom Acuan Lengkap", "C2"),
        ("col_miss", "Tabel Terjaga, Kolom Terlewat", "C1"),
        ("tbl_miss", "Tabel Acuan Terlewat", "C3"),
    ]
    x = np.arange(len(MULTI_SCENARIOS))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0))

    bottom = np.zeros(len(MULTI_SCENARIOS))
    for key, label, color in categories:
        pcts = np.array([
            stats_by_sc[s][key][0] / sum(stats_by_sc[s][k][0] for k, _, _ in categories) * 100.0
            for s in MULTI_SCENARIOS
        ])
        ax1.bar(x, pcts, bottom=bottom, width=0.56, color=color, label=label)
        for i, (val, base) in enumerate(zip(pcts, bottom)):
            if val >= 5.0:
                ax1.text(i, base + val / 2, f"{id_num(val, 1)}%", ha="center", va="center", fontsize=8, color="white")
        bottom += pcts

    ax1.set_xticks(x)
    ax1.set_xticklabels(MULTI_LABELS, fontsize=8.8)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Proporsi Lintasan Lolos Selector (%)")
    ax1.set_title("Kelengkapan Skema Pascapemangkasan (prune_schema)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_axisbelow(True)

    width = 0.27
    for offset, (key, label, color) in zip([-0.28, 0.0, 0.28], categories):
        ex_vals = [
            (stats_by_sc[s][key][1] / stats_by_sc[s][key][0] * 100.0) if stats_by_sc[s][key][0] else 0.0
            for s in MULTI_SCENARIOS
        ]
        bars = ax2.bar(x + offset, ex_vals, width=width, color=color, label=label)
        for idx, (bar, val) in enumerate(zip(bars, ex_vals)):
            dy = 2.6 if (key == "col_miss" and idx == 3) else 0.8
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + dy,
                f"{id_num(val, 1)}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(MULTI_LABELS, fontsize=8.8)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Execution Accuracy Bersyarat (%)")
    ax2.set_title("Dampak Kelengkapan Skema terhadap EX Multi-agent")
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    out_path = out_dir / "bab6_selector_diagnostics.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_tradeoff_pareto(summary: dict[str, Any], out_dir: Path) -> Path:
    """Plot Gambar 6.5: Pareto trade-off between EX and Latency / Token Consumption."""
    model_colors = {
        "qwen2.5-coder:7b": "C0",
        "llama3.1:8b": "C2",
        "mistral:7b": "C3",
    }
    arch_markers = {"single": "o", "multi": "^"}
    offsets_lat = {
        "A": (-14, 8), "B": (6, 4), "C": (6, 4), "D": (6, 4),
        "E": (6, 4), "F": (6, 4), "G": (-44, 5), "H": (6, -9),
        "I": (6, -7), "J": (-46, -3), "K": (6, 4), "L": (6, -8),
    }
    offsets_tok = {
        "A": (-48, 3), "B": (6, 4), "C": (6, 4), "D": (6, 4),
        "E": (6, 4), "F": (-50, 4), "G": (-12, -12), "H": (-44, 6),
        "I": (6, -6), "J": (6, 4), "K": (6, -4), "L": (6, -7),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), sharey=True)
    specs = [
        (ax1, "latency_seconds", 1.0, "Latency Rata-rata (detik)", offsets_lat, ("A", "B")),
        (ax2, "total_tokens", 1000.0, "Token Consumption Rata-rata (ribu token)", offsets_tok, ("G", "A", "B")),
    ]
    for ax, x_key, scale, xlabel, offsets, frontier in specs:
        for scenario in SCENARIOS:
            design = summary["scenario_design"][scenario]
            color = model_colors[design["model_id"]]
            marker = arch_markers[design["architecture"]]
            xv = summary["scenarios"][scenario][x_key]["mean"] / scale
            yv = summary["scenarios"][scenario]["ex"]["mean"] * 100.0
            face = color if design["evidence"] else "none"
            ax.scatter([xv], [yv], s=70, marker=marker, facecolors=face, edgecolors=color, linewidths=1.5, zorder=4)
            dx, dy = offsets[scenario]
            ax.annotate(
                f"{scenario} ({id_num(yv, 1)}%)",
                (xv, yv),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.8,
                color=color,
            )

        fx = [summary["scenarios"][k][x_key]["mean"] / scale for k in frontier]
        fy = [summary["scenarios"][k]["ex"]["mean"] * 100.0 for k in frontier]
        ax.plot(fx, fy, linestyle="--", color="gray", linewidth=1.1, zorder=2)
        ax.set_xlabel(xlabel)
        ax.set_ylim(3, 49)
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

    ax1.set_xlim(2.0, 15.2)
    ax2.set_xlim(4.9, 13.4)
    ax1.set_ylabel("Execution Accuracy (%)")
    ax1.set_title("Trade-off Execution Accuracy vs Latency")
    ax2.set_title("Trade-off Execution Accuracy vs Token Consumption")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="C0", markersize=7, label="Qwen2.5-Coder 7B"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="C2", markersize=7, label="Llama 3.1 8B"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="C3", markersize=7, label="Mistral 7B"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", markeredgecolor="gray", markersize=7, label="Single-agent (o)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="gray", markeredgecolor="gray", markersize=7, label="Multi-agent (^)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", markeredgecolor="gray", markersize=7, label="Dengan Evidence (penuh)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="gray", markersize=7, label="Tanpa Evidence (kosong)"),
        Line2D([0], [0], linestyle="--", color="gray", linewidth=1.1, label="Batas efisiensi Pareto"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=False, fontsize=8.2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    out_path = out_dir / "bab6_tradeoff_pareto.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main(run_id: str | None = None, output_dir: Path | None = None, sync_docs: bool = False) -> Path:
    """Generate all five Bab 6 figures and optionally synchronize them to docs/skripsi/media."""
    active_run = resolve_run_id(run_id)
    run_root = RESULTS_ROOT / active_run
    out_dir = output_dir if output_dir is not None else run_root / "analysis" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_run_data(run_root)
    outputs = [
        plot_ex_scenarios(data["summary"], out_dir),
        plot_latency_and_stops(data["summary"], out_dir),
        plot_arch_deltas(data["summary"], data["cases"], data["records"], out_dir),
        plot_selector_diagnostics(
            data["cases"],
            data["meta"],
            data["catalogs"],
            data["records"],
            data["evaluations"],
            out_dir,
        ),
        plot_tradeoff_pareto(data["summary"], out_dir),
    ]
    if sync_docs and out_dir.resolve() != DOCS_MEDIA_DIR.resolve():
        DOCS_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        for path in outputs:
            shutil.copy2(path, DOCS_MEDIA_DIR / path.name)
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Bab 6 figures from evaluated run results")
    parser.add_argument("--run-id", default=None, help="Run ID under results/ (defaults to latest_run.json)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for PNG charts")
    parser.add_argument("--sync-docs", action="store_true", help="Copy generated PNGs to docs/skripsi/media/")
    args = parser.parse_args()
    dest = main(run_id=args.run_id, output_dir=args.output_dir, sync_docs=args.sync_docs)
    print(f"Figures: {dest}")
    if args.sync_docs:
        print(f"Synced to: {DOCS_MEDIA_DIR}")
