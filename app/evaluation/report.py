"""Tables, plots and failure cases from evaluation records."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

METRICS = [
    ("correct", "Answer accuracy"),
    ("fact_recall", "Fact recall"),
    ("faithfulness", "Faithfulness"),
    ("citation_correctness", "Citation correctness"),
    ("citation_precision", "Citation precision"),
    ("numerical_fidelity", "Numerical fidelity"),
    ("recall_at_k", "Recall@K"),
    ("mrr", "MRR"),
    ("ndcg_at_k", "nDCG@K"),
    ("abstention_correct", "Correct abstention"),
    ("false_abstention", "False abstention"),
]
CONFIG_ORDER = ["general", "patient", "dual"]
CONFIG_LABEL = {"general": "A: General", "patient": "B: Patient", "dual": "C: Dual"}
LANG_ORDER = ["en", "hi", "hinglish"]
CAT_ORDER = ["general_knowledge", "patient_history", "both_sources", "unanswerable"]


def frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for col, _ in METRICS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    cols = [c for c, _ in METRICS]
    table = df.groupby(by, sort=False)[cols].mean()
    table["n"] = df.groupby(by, sort=False).size()
    return table.reset_index()


def _order(table: pd.DataFrame) -> pd.DataFrame:
    keys = {"configuration": CONFIG_ORDER, "language": LANG_ORDER, "category": CAT_ORDER}
    for col, order in keys.items():
        if col in table:
            table[col] = pd.Categorical(table[col], order, ordered=True)
    sort_cols = [c for c in ("configuration", "language", "category") if c in table]
    return table.sort_values(sort_cols).reset_index(drop=True)


def to_markdown(table: pd.DataFrame) -> str:
    table = table.copy()
    headers = list(table.columns)
    rows = []
    for _, row in table.iterrows():
        cells = []
        for col in headers:
            value = row[col]
            if col == "configuration":
                value = CONFIG_LABEL.get(str(value), value)
            if isinstance(value, float):
                cells.append("–" if pd.isna(value) else f"{value:.3f}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    pretty = [dict(METRICS).get(h, h) for h in headers]
    return "\n".join(
        ["| " + " | ".join(pretty) + " |", "|" + "|".join("---" for _ in headers) + "|", *rows]
    )


def failures(df: pd.DataFrame, limit: int = 25) -> list[dict]:
    """Wrong answers, most informative first: forbidden numbers, wrong abstention,
    unsupported numbers, then missing facts."""
    wrong = df[df["correct"] < 1].copy()

    def kind(row) -> str:
        if row["forbidden_number_used"]:
            return "used a value that must not be used"
        if row["expect_abstain"] and not row["abstained"]:
            return "answered an unanswerable question"
        if not row["expect_abstain"] and row["abstained"]:
            return f"abstained on an answerable question ({row['abstention_reason']})"
        if row["numerical_fidelity"] is not None and row["numerical_fidelity"] < 1:
            return "number not found in cited evidence"
        return "required fact missing"

    order = {"used a value that must not be used": 0, "answered an unanswerable question": 1}
    wrong["failure"] = wrong.apply(kind, axis=1)
    wrong["_o"] = wrong["failure"].map(lambda f: order.get(f, 2))
    wrong = wrong.sort_values(["_o", "configuration", "question_id"])
    cols = [
        "question_id",
        "configuration",
        "language",
        "category",
        "failure",
        "question",
        "answer",
        "abstention_reason",
        "warnings",
    ]
    return wrong[cols].head(limit).to_dict("records")


def plot(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    colors = {"general": "#4C78A8", "patient": "#F58518", "dual": "#54A24B"}

    # 1. Main metrics by configuration.
    main = [
        "correct",
        "fact_recall",
        "faithfulness",
        "citation_correctness",
        "numerical_fidelity",
        "abstention_correct",
    ]
    by_config = df.groupby("configuration")[main].mean().reindex(CONFIG_ORDER)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.26
    x = range(len(main))
    for i, config in enumerate(CONFIG_ORDER):
        values = by_config.loc[config].fillna(0).tolist()
        ax.bar(
            [p + (i - 1) * width for p in x],
            values,
            width,
            label=CONFIG_LABEL[config],
            color=colors[config],
        )
    ax.set_xticks(list(x), [dict(METRICS)[m] for m in main], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (0-1)")
    ax.set_title("Answer metrics by RAG configuration")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(out_dir / "metrics_by_configuration.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 2. Answer accuracy by language and configuration.
    pivot = df.pivot_table(
        index="language", columns="configuration", values="correct", aggfunc="mean"
    ).reindex(index=LANG_ORDER, columns=CONFIG_ORDER)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, config in enumerate(CONFIG_ORDER):
        ax.bar(
            [p + (i - 1) * width for p in range(3)],
            pivot[config].fillna(0),
            width,
            label=CONFIG_LABEL[config],
            color=colors[config],
        )
    ax.set_xticks(range(3), ["English", "Hindi", "Hinglish"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Answer accuracy")
    ax.set_title("Answer accuracy by language")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    paths.append(out_dir / "accuracy_by_language.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)

    # 3. Accuracy heatmap: question category x configuration.
    heat = df.pivot_table(
        index="category", columns="configuration", values="correct", aggfunc="mean"
    ).reindex(index=CAT_ORDER, columns=CONFIG_ORDER)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    image = ax.imshow(heat.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3), [CONFIG_LABEL[c] for c in CONFIG_ORDER])
    ax.set_yticks(range(len(CAT_ORDER)), [c.replace("_", " ") for c in CAT_ORDER])
    for (r, c), value in pd.DataFrame(heat.to_numpy()).stack().items():
        ax.text(
            c,
            r,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if value > 0.6 else "black",
        )
    ax.set_title("Answer accuracy by question category")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    paths.append(out_dir / "accuracy_by_category.png")
    fig.savefig(paths[-1], dpi=160)
    plt.close(fig)
    return paths


def write_report(records: list[dict], out_dir: Path, run_info: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = frame(records)
    with (out_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    tables = {
        "by_configuration": _order(summarise(df, ["configuration"])),
        "by_configuration_language": _order(summarise(df, ["configuration", "language"])),
        "by_configuration_category": _order(summarise(df, ["configuration", "category"])),
    }
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    figure_paths = plot(df, out_dir)
    fails = failures(df)
    (out_dir / "failures.json").write_text(
        json.dumps(fails, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=1), encoding="utf-8")

    lines = [f"# RAG evaluation - {run_info.get('run_name', '')}", ""]
    if run_info.get("standin"):
        lines += [
            "> **Pipeline check only - NOT research results.** This run used the offline "
            "stand-ins (extractive answer writer and/or hashing embeddings). Re-run with "
            "`--backend ollama --embedder sentence-transformers` for the reported results.",
            "",
        ]
    lines += [f"- {k}: `{v}`" for k, v in run_info.items() if k != "standin"]
    lines += [
        "",
        "## By configuration",
        "",
        to_markdown(tables["by_configuration"]),
        "",
        "## By configuration and language",
        "",
        to_markdown(tables["by_configuration_language"]),
        "",
        "## By configuration and question category",
        "",
        to_markdown(tables["by_configuration_category"]),
        "",
        "## Figures",
        "",
    ]
    lines += [f"![{p.stem}]({p.name})" for p in figure_paths]
    lines += ["", f"## Failure cases ({len(fails)} shown)", ""]
    for f in fails:
        lines += [
            f"**{f['question_id']} / {CONFIG_LABEL[f['configuration']]}** - {f['failure']}",
            f"- Q: {f['question']}",
            f"- A: {f['answer'].replace(chr(10), ' ')}",
            "",
        ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return {name: t.to_dict("records") for name, t in tables.items()}
