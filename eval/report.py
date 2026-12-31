"""Scoring sheet, tables and charts of the evaluation.

Usage (from the project root):
    python eval/report.py --sheet    create or extend eval/results/scores.csv, to fill in
    python eval/report.py            check the scores, write summary.md and the charts
"""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")  # draws files, no window
import matplotlib.pyplot as plt

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

CRITERIA = ["correctness", "relevance", "hallucination"]  # 0 to 2, higher is better
TO_FILL = [*CRITERIA, "comment"]
COLUMNS = ["config", "id", "category", "complex", "question", "expected", "answer", *TO_FILL]

NAMES = {"classic": "Classic RAG", "documents": "Agent, documents only", "full": "Full agent"}
COLORS = {"classic": "#257de0", "documents": "#f47230", "full": "#00b894"}  # colour-blind safe
COMPARISONS = {"A": ["classic", "documents"], "B": ["classic", "full"]}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


# ---- Data ----

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_answers() -> list[dict]:
    """The answers with the fields of their question, in the order of the questions."""
    questions = {q["id"]: q for q in read_jsonl(QUESTIONS_PATH)}
    answers = [{**questions[row["id"]], **row} for row in read_jsonl(RESULTS_DIR / "answers.jsonl")]
    order = [(i, name) for i in questions for name in NAMES]
    return sorted(answers, key=lambda row: order.index((row["id"], row["config"])))


def comparable(text: str) -> str:
    """The text without what a spreadsheet may change when it saves (spaces, rare characters)."""
    return re.sub(r"[^a-zA-Z0-9€£$%]", "", text)


def read_scores(answers: list[dict]) -> dict:
    """{(config, id): the four filled cells}. Scores given to an older answer are left out."""
    path = RESULTS_DIR / "scores.csv"
    if not path.exists():
        return {}
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")  # saved by Excel as plain "CSV"
    # A spreadsheet may save with commas or semicolons, depending on its language
    separator = ";" if text.startswith("config;") else ","
    current = {(row["config"], row["id"]): comparable(row["answer"]) for row in answers}
    return {(row["config"], row["id"]): {field: row[field].strip() for field in TO_FILL}
            for row in csv.DictReader(io.StringIO(text, newline=""), delimiter=separator)
            if current.get((row["config"], row["id"])) == comparable(row["answer"])}


def write_sheet(answers: list[dict], scores: dict) -> None:
    """One row per answer, with the scores already given."""
    def cell(value) -> str:  # Excel would run a text that starts like a formula
        text = str(value)
        return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text

    with open(RESULTS_DIR / "scores.csv", "w", encoding="utf-8-sig", newline="") as file:
        # Semicolons: a French Excel shows a file with commas in one single column
        writer = csv.DictWriter(file, COLUMNS, delimiter=";")
        writer.writeheader()
        for row in answers:
            filled = scores.get((row["config"], row["id"]), dict.fromkeys(TO_FILL, ""))
            writer.writerow({**{c: cell(row[c]) for c in COLUMNS if c not in TO_FILL}, **filled})


def scored_table(answers: list[dict], scores: dict) -> tuple[pd.DataFrame, list[str]]:
    """The fully scored answers, one per row, and the names of the others.

    Raises ValueError if a score is not 0, 1 or 2.
    """
    rows, missing, invalid = [], [], []
    for row in answers:
        name = f"{row['config']} {row['id']}"
        given = scores.get((row["config"], row["id"]), {})
        values = [given.get(criterion, "") for criterion in CRITERIA]
        invalid += [f"{name}: {criterion} = {value!r}" for criterion, value in zip(CRITERIA, values)
                    if value not in ("", "0", "1", "2")]
        if "" in values:
            missing.append(name)
        elif not invalid:
            marks = dict(zip(CRITERIA, map(int, values)))
            rows.append({**{field: row[field] for field in ("config", "id", "category", "complex",
                                                            "question", "active_s")},
                         **row["usage"], **marks,
                         "success": marks["correctness"] == 2 and marks["hallucination"] == 2})
    if invalid:
        raise ValueError("Scores must be 0, 1 or 2:\n  " + "\n  ".join(invalid))
    return pd.DataFrame(rows), missing


def common(data: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    """The rows of these configurations, on the questions that all of them have."""
    data = data[data["config"].isin(configs)]
    return data[data.groupby("id")["config"].transform("nunique") == len(configs)]


# ---- Tables ----

def markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def rate(success: pd.Series) -> str:
    return f"{success.sum()}/{len(success)} ({success.mean():.0%})" if len(success) else "-"


def metrics(rows: pd.DataFrame) -> dict[str, str]:
    """All the figures of one configuration."""
    return {
        "Questions": str(len(rows)),
        "Correctness (0-2)": f"{rows['correctness'].mean():.2f}",
        "Relevance (0-2)": f"{rows['relevance'].mean():.2f}",
        "Hallucination (0-2, 2 = none)": f"{rows['hallucination'].mean():.2f}",
        "Success, all questions": rate(rows["success"]),
        "Success, complex questions": rate(rows[rows["complex"]]["success"]),
        "Active time, mean (s)": f"{rows['active_s'].mean():.1f}",
        "Active time, median (s)": f"{rows['active_s'].median():.1f}",
        "Rate-limit wait, mean (s)": f"{rows['wait_s'].mean():.1f}",
        "Input tokens, mean": f"{rows['input_tokens'].mean():,.0f}",
        "Output tokens, mean": f"{rows['output_tokens'].mean():,.0f}",
        "LLM calls, mean": f"{rows['llm_calls'].mean():.1f}",
    }


def comparison_table(data: pd.DataFrame, title: str, configs: list[str]) -> str:
    rows = common(data, configs)
    text = f"## {title} ({rows['id'].nunique()} questions)\n\n"
    if rows.empty:
        return text + "No question is scored for all these configurations yet.\n"
    columns = [metrics(rows[rows["config"] == name]) for name in configs]
    return text + markdown(["", *(NAMES[name] for name in configs)],
                           [[label, *(c[label] for c in columns)] for label in columns[0]])


def category_table(data: pd.DataFrame, configs: list[str]) -> str:
    rows = common(data, configs)
    lines = [[category, *(rate(group[group["config"] == name]["success"]) for name in configs)]
             for category, group in rows.groupby("category", sort=False)]
    return (f"## Success by category, comparison B ({rows['id'].nunique()} questions)\n\n"
            + markdown(["Category", *(NAMES[name] for name in configs)], lines))


def question_table(data: pd.DataFrame) -> str:
    lines = []
    for question_id, group in data.groupby("id", sort=False):
        marks = {row["config"]: " / ".join(str(row[c]) for c in CRITERIA)
                 for _, row in group.iterrows()}
        first = group.iloc[0]
        lines.append([question_id, first["category"] + (", complex" if first["complex"] else ""),
                      first["question"], *(marks.get(name, "-") for name in NAMES)])
    return (f"## Scores by question ({len(lines)} questions)\n\n"
            "Correctness / relevance / hallucination. `-` = not run or not scored.\n\n"
            + markdown(["Id", "Category", "Question", *NAMES.values()], lines))


def summary(data: pd.DataFrame, missing: list[str], answers: list[dict]) -> str:
    expected = sum(len(q["configs"]) for q in read_jsonl(QUESTIONS_PATH))
    days = sorted(row["run_at"][:10] for row in answers)
    parts = ["# Evaluation results\n",
             "Written by `python eval/report.py`: do not edit. Rubric: `eval/README.md`.\n",
             f"Run from {days[0]} to {days[-1]} (UTC). Web answers depend on the date.\n"]
    if len(data) < expected:
        parts.append(f"**Partial results:** {expected} answers planned, {len(answers)} run, "
                     f"{len(data)} scored."
                     + (f" Not scored: {', '.join(missing)}." if missing else "") + "\n")
    parts += [
        "Scored by an LLM (Claude) with the rubric, not by an independent human. "
        "Every table compares the configurations on the same questions. Success = correctness 2 "
        "and hallucination 2. Active time leaves out the rate-limit waits.\n",
        comparison_table(data, "Comparison A: classic RAG and agent with the same documents",
                         COMPARISONS["A"]),
        comparison_table(data, "Comparison B: classic RAG and full agent", COMPARISONS["B"]),
        category_table(data, COMPARISONS["B"]),
        comparison_table(data, "The three configurations on their shared questions", list(NAMES)),
        question_table(data),
        "## Charts\n",
        "![Quality scores](quality.png)\n",
        "![Success rate](success.png)\n",
        "![Time and tokens](cost.png)\n",
    ]
    return "\n".join(parts)


# ---- Charts ----

def draw_bars(ax, title: str, groups: list[str], values: list[dict[str, float]], label: str) -> None:
    """Grouped bars, one colour per configuration.

    values: for each group, the height of each configuration. label: format of the bar labels.
    """
    width = 0.26
    for x, heights in enumerate(values):
        for i, (name, height) in enumerate(heights.items()):
            offset = (i - (len(heights) - 1) / 2) * (width + 0.02)
            bar = ax.bar(x + offset, height, width, color=COLORS[name], label=NAMES[name], zorder=2)
            ax.bar_label(bar, [label.format(height)], padding=3, color=INK, fontsize=10)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    ax.set_xticks(range(len(groups)), groups, color=INK)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


def save_figure(fig, title: str, file: str) -> None:
    """Title and one legend for the whole figure, then write the PNG."""
    handles = {label: handle for ax in fig.axes
               for handle, label in zip(*ax.get_legend_handles_labels())}
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.legend([handles[n] for n in NAMES.values() if n in handles],
               [n for n in NAMES.values() if n in handles],
               loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(RESULTS_DIR / file, dpi=150, facecolor="white")
    plt.close(fig)


def draw_charts(data: pd.DataFrame) -> None:
    """Three PNG files. Each one shows comparisons A and B, if they have scored questions."""
    tables = {letter: common(data, configs) for letter, configs in COMPARISONS.items()}
    tables = {letter: rows for letter, rows in tables.items() if not rows.empty}
    if not tables:
        return
    panels = [(f"Comparison {letter} ({rows['id'].nunique()} questions)",
               {name: rows[rows["config"] == name] for name in COMPARISONS[letter]})
              for letter, rows in tables.items()]

    def new_figure(columns: int):
        fig, axes = plt.subplots(1, columns, figsize=(10, 4.6), layout="constrained", squeeze=False)
        return fig, axes[0]

    fig, axes = new_figure(len(panels))
    for ax, (title, by_config) in zip(axes, panels):
        draw_bars(ax, title, [c.capitalize() for c in CRITERIA],
                  [{name: rows[c].mean() for name, rows in by_config.items()} for c in CRITERIA],
                  "{:.2f}")
        ax.set_ylim(0, 2.2)
        ax.set_yticks([0, 1, 2])
    axes[0].set_ylabel("Mean score (0-2, higher is better)", color=MUTED)
    save_figure(fig, "Quality scores (hallucination: 2 = none)", "quality.png")

    fig, axes = new_figure(len(panels))
    for ax, (title, by_config) in zip(axes, panels):
        first = next(iter(by_config.values()))
        n_complex = int(first["complex"].sum())
        groups = [f"All ({len(first)})"] + ([f"Complex ({n_complex})"] if n_complex else [])
        values = [{name: 100 * rows["success"].mean() for name, rows in by_config.items()},
                  {name: 100 * rows[rows["complex"]]["success"].mean()
                   for name, rows in by_config.items()}]
        draw_bars(ax, title, groups, values[:len(groups)], "{:.0f}%")
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 50, 100])
    axes[0].set_ylabel("Successful answers (%)", color=MUTED)
    save_figure(fig, "Success rate (correct and nothing invented)", "success.png")

    fig, axes = new_figure(2)
    groups = [title.replace(" (", "\n(") for title, _ in panels]
    draw_bars(axes[0], "Active time (s)", groups,
              [{name: rows["active_s"].mean() for name, rows in by_config.items()}
               for _, by_config in panels], "{:.1f}")
    draw_bars(axes[1], "Tokens (input + output)", groups,
              [{name: (rows["input_tokens"] + rows["output_tokens"]).mean()
                for name, rows in by_config.items()} for _, by_config in panels], "{:,.0f}")
    for ax in axes:
        ax.margins(y=0.12)
        ax.yaxis.set_major_formatter("{x:,.0f}")
    save_figure(fig, "Mean cost of one question (rate-limit waits left out)", "cost.png")


def main(args: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sheet", action="store_true", help="write the scoring sheet")
    options = parser.parse_args(args)

    answers = load_answers()
    if not answers:
        sys.exit("No answers yet. Run first: python eval/run_eval.py")
    scores = read_scores(answers)
    if options.sheet:
        try:
            write_sheet(answers, scores)
        except PermissionError:
            sys.exit("scores.csv is open in another program: close it and try again.")
        print(f"{len(answers)} rows in {RESULTS_DIR / 'scores.csv'}")
        return

    try:
        data, missing = scored_table(answers, scores)
    except ValueError as e:
        sys.exit(str(e))
    if missing:
        print(f"{len(missing)} answers are not fully scored: {', '.join(missing)}")
        print("If they are not in the sheet, run: python eval/report.py --sheet")
    if data.empty:
        sys.exit("No scored answer: fill in eval/results/scores.csv first.")
    (RESULTS_DIR / "summary.md").write_text(summary(data, missing, answers), encoding="utf-8")
    draw_charts(data)
    print(f"Summary and charts written in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
