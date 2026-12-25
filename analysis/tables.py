"""Build manuscript tables from aggregate scores. No dataset or ML runtime required."""

import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations, product
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(43, 48))
PERMS = (101, 202, 303, 404, 505)
LABELS = (
    "Crack",
    "Spallation",
    "Efflorescence",
    "Exposed Bars",
    "Corrosion",
    "Background",
)
METRICS = ("Subset", "mAP", "Micro-F1", "Macro-F1", "Hamming", "NLL", "Brier")
FIELDS = "subset_accuracy classification_map f1_micro f1_macro hamming_loss nll brier".split()
RELATIONS = ("Identity", "Static-only", "LSR", "Dynamic-only", "PriorBridge")
BCE, SUM, AVG = "ResNet50+BCE", "ResNet50+ASL (sum)", "ResNet50+ASL (mean)"
BASELINES = (
    BCE,
    SUM,
    AVG,
    "MSF+BCE",
    "ML-GCN-style+BCE (adapted)",
    "ML-Decoder+BCE (adapted)",
)
NAMES = {
    "ResNet-50+BCE": BCE,
    "ResNet-50+ASL": SUM,
    "ResNet50+ASL": SUM,
    "ML-GCN-style+BCE": BASELINES[4],
    "ML-Decoder+BCE": BASELINES[5],
}
SPLITS = {"Validation": 616, "Test": 632}
PAIRS = ((1, 0), (2, 0), (2, 1), (4, 2), (4, 1))
T_CRITICAL = {4: 3.182446305284263, 5: 2.7764451051977987}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(v, n=3, signed=False):
    if abs(v) < 1e-12:
        v = 0
    return (f"{v:+.{n}f}" if signed and v else f"{v:.{n}f}").replace("-", "−")


def spread(values, n, tex=False, bold=False, signed=False):
    middle = r" $\pm$ " if tex else " ± "
    a = fmt(mean(values), n, signed)
    return ("**" + a + "**" if bold else a) + middle + fmt(stdev(values), n)


def balance(values, lower=False):
    high = sum(x > 1e-12 for x in values)
    low = sum(x < -1e-12 for x in values)
    w, l = (low, high) if lower else (high, low)
    return f"{w}/{len(values) - w - l}/{l}"


def interval(values, n=3):
    center, sd = mean(values), stdev(values)
    half = T_CRITICAL[len(values)] * sd / sqrt(len(values))
    return [
        fmt(center, n, True),
        fmt(sd, n),
        f"[{fmt(center - half, n, True)}, {fmt(center + half, n, True)}]",
    ]


def scale(row):
    return [float(row[key]) * (100 if j < 5 else 1) for j, key in enumerate(FIELDS)]


def by_seed(row):
    return [float(row[f"s{s}"]) for s in SEEDS]


def independent(out, src):
    scores = {}
    for a in read_csv(src / "corrected_test_metrics.csv") + read_csv(
        src / "ivc/run_metrics.csv"
    ):
        model = NAMES.get(a["model"], a["model"])
        key = (a.get("split", "Test"), model, int(a["seed"]))
        require(key not in scores, f"Duplicate model score {key}")
        scores[key] = scale(a)
    expected = {
        (sp, m, s)
        for sp in SPLITS
        for m in RELATIONS + (BASELINES if sp == "Test" else BASELINES[:3])
        for s in SEEDS
    }
    require(
        set(scores) == expected, "Expected exactly 55 test and 40 validation records"
    )
    for (sp, _, _), row in scores.items():
        h = row[0] * SPLITS[sp] / 100
        require(abs(h - round(h)) < 1e-7, "Nonintegral independent exact-match count")

    def columns(split, model):
        return list(zip(*(scores[split, model, s] for s in SEEDS)))

    for k, models in [("2", BASELINES), ("3", RELATIONS)]:
        data = [columns("Test", m) for m in models]
        best = [(max if j < 4 else min)(mean(a[j]) for a in data) for j in range(7)]
        for name, group in zip(models, data):
            out[k].append(
                [name]
                + [
                    spread(v, 2 if j < 5 else 4, True, k == "3" and mean(v) == best[j])
                    for j, v in enumerate(group)
                ]
            )
    for sp in SPLITS:
        for model in RELATIONS:
            for s in SEEDS:
                out["S2.1"].append(
                    [sp, model, str(s)]
                    + [
                        fmt(v, 2 if j < 5 else 4)
                        for j, v in enumerate(scores[sp, model, s])
                    ]
                )
    for i, j in PAIRS:
        a, b = RELATIONS[i], RELATIONS[j]
        for sp in SPLITS:
            delta = [scores[sp, a, s][0] - scores[sp, b, s][0] for s in SEEDS]
            key = [f"{a} − {b}", sp]
            ci = interval(delta)
            if ci[0] == "0.000":
                ci[0] = "+0.000"
            out["4"].append(key + ci + [balance(delta)])
            out["S2.2"].append(
                key
                + [fmt(x, 3, True) for x in delta]
                + [spread(delta, 3, signed=True), balance(delta)]
            )
    for m in (SUM, AVG, BCE):
        out["S7.3"].append([m] + [spread(v, 4) for v in columns("Validation", m)])
    for j, metric in enumerate(METRICS):
        for model in (SUM, BCE):
            delta = [
                scores["Test", AVG, s][j] - scores["Test", model, s][j] for s in SEEDS
            ]
            n = 3 if j < 5 else 4
            out["S7.4"].append(
                [model, metric + (" (pp)" if j < 5 else "")]
                + [fmt(x, n, True) for x in delta]
                + [spread(delta, n, signed=True), balance(delta, j >= 4)]
            )
    return scores


def interventions(out, src):
    conditions = {}
    for sp in SPLITS:
        rows = read_csv(
            src
            / (
                "validation_conditions.csv"
                if sp == "Validation"
                else "test_per_seed_metrics.csv"
            )
        )
        for a in rows:
            key = sp, a["condition"], int(a["seed"])
            require(key not in conditions, f"Duplicate {key}")
            conditions[key] = (
                scale(a)
                if sp == "Test"
                else [
                    float(a[x])
                    for x in (
                        "subset_pct",
                        "map_pct",
                        "micro_pct",
                        "macro_pct",
                        "hamming_pct",
                        "nll",
                        "brier",
                    )
                ]
            )
        for s in SEEDS:
            for name in ("A", "B", "C", "D"):
                rec = conditions[sp, name, s]
                if name == "C":
                    for j, value in enumerate(rec):
                        avg = mean(conditions[sp, f"C_{u}", s][j] for u in PERMS)
                        require(
                            abs(avg - value) < 1.1e-6,
                            f"C score averaging failed {sp}, seed {s}",
                        )
                # Recover the integral hit numerator from the validation archive's displayed precision.
                denominator = SPLITS[sp] * (5 if name == "C" else 1)
                hit = rec[0] * denominator / 100
                require(
                    abs(hit - round(hit)) < 0.0001,
                    "Unexpected intervention denominator",
                )
                rec[0] = 100 * round(hit) / denominator
        for name in ("A Matched", "B LOO mean", "C Mismatched", "D Zero"):
            values = [conditions[sp, name[0], s] for s in SEEDS]
            out["5"].append(
                [sp, name]
                + [spread(v, 2 if j < 5 else 4) for j, v in enumerate(zip(*values))]
            )
            if sp == "Test":
                for s, v in zip(SEEDS, values):
                    out["S3.4"].append(
                        [name[0], str(s)]
                        + [fmt(x, 3 if j < 5 else 5) for j, x in enumerate(v)]
                    )
    require(len(conditions) == 90, "Expected two splits × five seeds × nine rows")

    def differences(sp, a, b, j):
        return [conditions[sp, a, s][j] - conditions[sp, b, s][j] for s in SEEDS]

    for a, b in combinations("ABCD", 2):
        name = a + " − " + b
        row = [name]
        for j in range(7):
            d = differences("Validation", a, b, j)
            if j == 0:
                out["S3.3"].append(
                    [name] + [fmt(x, 3, True) for x in d] + interval(d) + [balance(d)]
                )
            row.append(
                spread(d, 3 if j == 0 else 2 if j < 5 else 4, signed=True)
                + " ["
                + balance(d, j >= 4).split("/")[0]
                + "/5]"
            )
        out["S3.1"].append(row)
    for j, label in enumerate(METRICS):
        for a, b in combinations("ABCD", 2):
            d = differences("Test", a, b, j)
            n = 3 if j < 5 else 5
            out["S3.6"].append(
                [label, a + " − " + b]
                + [fmt(x, n, True) for x in d]
                + interval(d, n)
                + [balance(d, j >= 4)]
            )
    primary = differences("Test", "A", "C", 0)
    for i, seed in enumerate(SEEDS):
        out["S3.8"].append([str(seed)] + interval(primary[:i] + primary[i + 1 :]))
    overlap = {
        int(z["permutation_seed"]): int(z["same_source"])
        for z in read_csv(src / "test_mismatch_source_overlap.csv")
    }
    all_hits = []
    for u in PERMS:
        raw = [conditions["Test", f"C_{u}", s][0] for s in SEEDS]
        hits = [
            round((conditions["Test", "A", s][0] - x) * 632 / 100)
            for x, s in zip(raw, SEEDS)
        ]
        all_hits.append(hits)
        out["S3.5"].append(
            [str(u), f"{overlap[u]}/632", fmt(100 * overlap[u] / 632, 2) + "%"]
            + [fmt(x) for x in raw]
        )
        out["S3.5_hits"].append(
            [str(u)]
            + [fmt(v, 0, True) for v in hits]
            + [fmt(100 * mean(hits) / 632, 3, True)]
        )
    require(
        [sum(x) for x in zip(*all_hits)] == [round(v * 31.6) for v in primary],
        "Test C permutation totals disagree",
    )
    return conditions


def labels(out, src, scores):
    data = read_csv(src / "label_scores.csv")
    for metric, k in [("f1", "S4.1"), ("ap", "S4.2")]:
        for name in LABELS:
            group = {
                a["model"]: a
                for a in data
                if a["label"] == name and a["metric"] == metric
            }
            support = group["Identity"]["positives"]
            out[k].append(
                [f"{name} ({support})"]
                + [spread(by_seed(group[m]), 2) for m in RELATIONS]
            )
    strata = read_csv(src / "transitions.csv")
    for code, desc in [
        ("zero_labels", "Zero (0)"),
        ("one_label", "Single-label (1)"),
        ("multiple_labels", r"Multi-label ($\ge 2$)"),
        ("all", "All"),
    ]:
        subset = [a for a in strata if code == "all" or a["stratum"] == code]
        n, both, pb, lsr, neither = [
            sum(int(a[z]) for a in subset)
            for z in ("patches", "shared_hits", "pb_only", "lsr_only", "neither")
        ]
        require(n == both + pb + lsr + neither, "Transition counts inconsistent")
        delta = pb - lsr
        row = [
            desc,
            str(n // 5),
            fmt(100 * (both + lsr) / n, 2),
            fmt(100 * (both + pb) / n, 2),
            fmt(pb / 5, 1),
            fmt(lsr / 5, 1),
            "$" + fmt(100 * delta / n, 3, True) + "$",
            "$" + fmt(100 * delta / (632 * 5), 3, True) + "$",
        ]
        out["S8"].append(["**" + v + "**" for v in row] if code == "all" else row)
    for s in SEEDS:
        subset = [a for a in strata if a["seed"] == str(s)]
        require(
            len(subset) == 3 and sum(int(a["patches"]) for a in subset) == 632,
            "Missing stratum",
        )
        for name, col in [("PriorBridge", "pb_only"), ("LSR", "lsr_only")]:
            correct = sum(int(a["shared_hits"]) + int(a[col]) for a in subset)
            require(
                isclose(correct * 100 / 632, scores["Test", name, s][0]),
                "Stratum counts disagree with scores",
            )


def inventories(out, src):
    for a in read_csv(src / "ivc/architectures.csv"):
        out["1"].append(list(a.values()))
    for a in read_csv(src / "ivc/split_summary.csv"):
        require(
            sum(int(a[x]) for x in ("zero", "single", "multiple")) == int(a["patches"]),
            "Split totals",
        )
        out["S1.1"].append([f"{int(v):,}" if v.isdigit() else v for v in a.values()])
    for a in read_csv(src / "ivc/validation_residuals.csv"):
        # Round the stored decimal summaries at manuscript precision.
        values = [
            str(Decimal(v).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
            for v in list(a.values())[1:]
        ]
        values[:2] = [f"{Decimal(v):+f}" for v in values[:2]]
        out["S3.2"].append(
            [a["seed"]] + ["$" + v + "$" if i < 3 else v for i, v in enumerate(values)]
        )
    for k, file in [
        ("S1.2", "task_a_prior_P_off"),
        ("S1.3", "task_a_static_adjacency"),
    ]:
        for label, a in zip(LABELS, read_csv(src / (file + ".csv")), strict=True):
            require(
                a["row_i_condition_label"] == label.replace(" ", ""),
                "Unexpected prior row",
            )
            out[k].append(
                [label]
                + [
                    fmt(
                        float(a[x.replace(" ", "")]) + int(k == "S1.2" and x == label),
                        4,
                    )
                    for x in LABELS
                ]
            )
    edges = {
        (a["row_i_target_node"], a["col_j_source_node"]): a
        for a in read_csv(src / "phase2a_all_edges_5seed_summary.csv")
    }
    for label in LABELS:
        row = [edges[label.replace(" ", ""), x.replace(" ", "")] for x in LABELS]
        out["S3.2_active"].append(
            [label]
            + [
                "—"
                if a["is_diagonal"] == "1"
                else f"{round(float(a['U_pos_frac_5seed']) * len(SEEDS) * SPLITS['Validation']):,}"
                for a in row
            ]
        )
        out["S3.2_adjacency"].append(
            [label] + [fmt(float(a["A_mean_5seed"]), 6) for a in row]
        )
    eff = {
        (NAMES.get(a["model"], a["model"]), int(a["batch_size"])): a
        for a in read_csv(src / "phase2b_efficiency_summary.csv")
    }
    for model in (
        BCE,
        SUM,
        BASELINES[4],
        BASELINES[5],
        BASELINES[3],
        "Static-only",
        "PriorBridge",
    ):
        a = eff[model, 1]
        out["S9"].append(
            [
                model + ("*" if model == BASELINES[5] else ""),
                fmt(int(a["total_params"]) / 1e6, 3),
                a["pytorch_gflops_b1"],
                a["fvcore_gmacs_b1"],
                f"{float(a['cuda_batch_ms_p50']):.2f} [{float(a['cuda_batch_ms_iqr']):.2f}]",
                *[
                    f"{float(eff[model, b]['throughput_img_s_from_p50']):,.0f}"
                    for b in (16, 64)
                ],
                fmt(float(eff[model, 16]["peak_vram_alloc_mib"]), 1),
            ]
        )


def diagnostics(out, src, scores):
    ece = {(a["model"], a["metric"]): by_seed(a) for a in read_csv(src / "ece.csv")}
    quality = {}
    digits = (4, 4, 2, 2)
    for model in RELATIONS:
        group = [
            scores["Test", model, s][5:]
            + [
                100 * ece[model, key][i]
                for key in ("positive_label_ece", "confidence_ece")
            ]
            for i, s in enumerate(SEEDS)
        ]
        quality[model] = list(zip(*group))
        for s, a in zip(SEEDS, group):
            out["S5.2"].append([model, str(s)] + [fmt(v, n) for v, n in zip(a, digits)])
    for model, group in quality.items():
        out["S5.1"].append(
            [model]
            + [
                spread(
                    v,
                    digits[j],
                    True,
                    mean(v) == min(mean(z[j]) for z in quality.values()),
                )
                for j, v in enumerate(group)
            ]
        )

    def magnitude(v):
        if v >= 0.001 or v == 0:
            return f"${v:.4f}$"
        a, exponent = f"{v:.2e}".split("e")
        return "$" + a + r"\times 10^{" + str(int(exponent)) + "}$"

    for rec in read_csv(src / "lsr_diagnostics.csv"):
        seed = int(rec["seed"])
        d = {k: float(v) for k, v in rec.items()}
        pair = [rec["seed"], rec["epoch_one_based"]]
        alpha = d["alpha"]
        deltas = [
            scores[sp, "LSR", seed][0] - scores[sp, "Static-only", seed][0]
            for sp in SPLITS
        ]
        out["S6.1"].append(
            pair
            + [
                f"${d['a']:+.6f}$",
                f"${alpha:+.6f}$",
                fmt(d["distance_from_start"], 4),
                magnitude(d["max_shift"]),
                f"${d['final_alpha']:+.4f}$",
                magnitude(1e-4 * alpha**2),
            ]
            + [f"${x:+.3f}$" for x in deltas]
        )
        a = scores["Test", "LSR", seed]
        out["S6.2"].append(
            pair
            + [f"${alpha:+.4f}$"]
            + [
                magnitude(d[x])
                for x in ("residual_norm", "relation_norm", "peak_shift")
            ]
            + [fmt(a[0], 2), fmt(a[5], 4), fmt(a[6], 4)]
        )


def errors(out, src, scores):
    counts = read_csv(src / "error_counts.csv")
    models = (SUM, AVG, BCE)

    def totals(model, label=None):
        group = [
            a
            for a in counts
            if a["model"] == model and (not label or a["label"] == label)
        ]
        require(
            len(group) == len(SEEDS) * (1 if label else len(LABELS)),
            "Missing label counts",
        )
        return [
            sum(int(z[k]) for z in group) / len(SEEDS) for k in ("tp", "fp", "fn", "tn")
        ]

    for model in models:
        tp, fp, fn, tn = totals(model)
        require((tp + fn, tn + fp) == (899, 2893), "Ground-truth count mismatch")
        out["S7.1"].append(
            [model]
            + [
                spread(
                    [scores["Validation", model, s][j] for s in SEEDS],
                    4 if j == 5 else 2,
                    True,
                )
                for j in (0, 1, 5)
            ]
            + [
                fmt(fp, 1),
                fmt(fn, 1),
                fmt(100 * fp / (tn + fp), 2),
                fmt(100 * fn / (tp + fn), 2),
                fmt((tp + fp) / 632, 3),
            ]
        )
    for label in LABELS:
        tp, fp, fn, tn = totals(SUM, label)
        out["S7.2"].append(
            [f"{label} ({tp + fn:.0f} / {tn + fp:.0f})"]
            + [
                f"{fp:.1f} / {fn:.1f}"
                for _, fp, fn, _ in [totals(model, label) for model in (AVG, SUM, BCE)]
            ]
        )


def get_tables(root=None):
    """Return ordered tables as lists of rows, including their header rows."""
    return build(root)[0]


def build(root=None):
    src = (Path(root) if root is not None else ROOT) / "results"
    headers = json.loads(
        Path(__file__).with_name("table_headers.json").read_text(encoding="utf8")
    )
    out = {k: [v] for k, v in headers.items()}
    scores = independent(out, src)
    conditions = interventions(out, src / "ivc")
    labels(out, src / "ivc", scores)
    inventories(out, src)
    diagnostics(out, src / "ivc", scores)
    errors(out, src / "ivc", scores)
    return out, sensitivity(conditions)


def sensitivity(conditions):
    """Reconstruct the retrospective S3.8 sign check from integer hit counts."""
    totals = []
    for s in SEEDS:

        def hits(label):
            return round(conditions["Test", label, s][0] * SPLITS["Test"] / 100)

        totals.append(sum(hits("A") - hits(f"C_{u}") for u in PERMS))
    patterns = list(product((-1, 1), repeat=len(totals)))
    extreme = sum(
        abs(sum(x * y for x, y in zip(totals, p))) >= abs(sum(totals)) for p in patterns
    )
    return {
        "contrast": "Test A minus C",
        "hits_sum_over_derangements": totals,
        "seed_order": list(SEEDS),
        "patterns": len(patterns),
        "extreme": extreme,
        "retrospective_two_sided_p": extreme / len(patterns),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    dest = parser.parse_args().output_dir
    tables, check = build()
    dest.mkdir(parents=True, exist_ok=True)
    sections = []
    for k, rows in tables.items():
        with (dest / f"Table_{k}.csv").open("w", encoding="utf8", newline="") as f:
            csv.writer(f).writerows(rows)
        sections.append("## Table " + k + "\n")
        for row in [rows[0], ["---"] * len(rows[0]), *rows[1:]]:
            sections.append("| " + " | ".join(row) + " |")
        sections.append("")
    (dest / "Tables.md").write_text("\n".join(sections), encoding="utf8")
    (dest / "S3.8.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf8")
    print(f"Reconstructed {len(tables)} table blocks in {dest}")


if __name__ == "__main__":
    main()
