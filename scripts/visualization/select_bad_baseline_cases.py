#!/usr/bin/env python3
"""Select representative bad cases from baseline per-token PDMS results."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable


PDMS_COLUMNS = [
    "valid",
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
    "score",
]

REASON_TAGS = [
    "low_score",
    "collision",
    "drivable",
    "ttc",
    "low_progress",
    "direction",
]

FULL_BUCKET_COUNTS = {
    "catastrophic_score0": 30,
    "ttc_only": 15,
    "direction_only": 15,
    "collision_related": 15,
    "drivable_related": 15,
    "progress_only": 10,
}

QUICK_BUCKET_COUNTS = {
    "catastrophic_score0": 10,
    "ttc_only": 5,
    "direction_only": 5,
    "collision_related": 4,
    "drivable_related": 4,
    "progress_only": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select balanced baseline bad cases from all-ckpt PDMS outputs."
    )
    parser.add_argument(
        "--baseline-pdms-dir",
        type=Path,
        default=Path("exp/meanfuser_pdms_my_train/2026.05.10.15.46.01_all_ckpt_pdms"),
        help="Directory containing all_ckpt_pdms_summary.csv and per-checkpoint PDMS CSV folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("exp/case_visualization/baseline_bad_cases"),
        help="Directory where selected bad-case CSVs and indexes will be written.",
    )
    parser.add_argument("--full-size", type=int, default=100, help="Number of cases in the full set.")
    parser.add_argument("--quick-size", type=int, default=30, help="Number of cases in the quick set.")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.2,
        help="Score threshold used for the low_score reason tag.",
    )
    parser.add_argument(
        "--progress-threshold",
        type=float,
        default=0.5,
        help="Ego progress threshold used for the low_progress reason tag.",
    )
    return parser.parse_args()


def parse_value(row: dict[str, str], key: str) -> float:
    value = str(row.get(key, "")).strip()
    if value.lower() == "true":
        return 1.0
    if value.lower() == "false":
        return 0.0
    try:
        return float(value)
    except ValueError:
        return math.nan


def format_float(value: float) -> str:
    if math.isnan(value):
        return ""
    return f"{value:.12g}"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def find_best_baseline_csv(baseline_pdms_dir: Path) -> tuple[dict[str, str], Path]:
    summary_path = baseline_pdms_dir / "all_ckpt_pdms_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary CSV: {summary_path}")

    summary_rows = [row for row in read_csv_rows(summary_path) if row.get("average_score")]
    if not summary_rows:
        raise RuntimeError(f"No valid checkpoint rows found in {summary_path}")

    best_row = max(summary_rows, key=lambda row: float(row["average_score"]))
    ckpt_dir_name = best_row["ckpt_name"].removesuffix(".ckpt")
    local_ckpt_dir = baseline_pdms_dir / ckpt_dir_name
    local_csvs = sorted(local_ckpt_dir.glob("*.csv"))
    if local_csvs:
        return best_row, local_csvs[0]

    result_csv = Path(best_row.get("result_csv", ""))
    if result_csv.is_file():
        return best_row, result_csv

    raise FileNotFoundError(
        f"Could not find per-token CSV for {best_row['ckpt_name']} under {local_ckpt_dir} "
        f"or at summary result_csv={result_csv}"
    )


def reason_tags(row: dict[str, str], score_threshold: float, progress_threshold: float) -> list[str]:
    tags = []
    if parse_value(row, "score") <= score_threshold:
        tags.append("low_score")
    if parse_value(row, "no_at_fault_collisions") < 1.0:
        tags.append("collision")
    if parse_value(row, "drivable_area_compliance") < 1.0:
        tags.append("drivable")
    if parse_value(row, "time_to_collision_within_bound") < 1.0:
        tags.append("ttc")
    if parse_value(row, "ego_progress") <= progress_threshold:
        tags.append("low_progress")
    if parse_value(row, "driving_direction_compliance") < 1.0:
        tags.append("direction")
    return tags


def annotate_rows(
    rows: list[dict[str, str]], score_threshold: float, progress_threshold: float
) -> list[dict[str, object]]:
    annotated = []
    for row in rows:
        token = row.get("token", "")
        if not token:
            continue
        item = dict(row)
        item["_score"] = parse_value(row, "score")
        item["_ego_progress"] = parse_value(row, "ego_progress")
        item["_reasons"] = reason_tags(row, score_threshold, progress_threshold)
        annotated.append(item)
    return annotated


def take_cases(
    selected: list[tuple[str, dict[str, object]]],
    seen_tokens: set[str],
    source: str,
    candidates: Iterable[dict[str, object]],
    count: int,
    key: Callable[[dict[str, object]], object],
) -> None:
    added = 0
    for row in sorted(candidates, key=key):
        token = str(row["token"])
        if token in seen_tokens:
            continue
        selected.append((source, row))
        seen_tokens.add(token)
        added += 1
        if added >= count:
            break


def select_cases(
    rows: list[dict[str, object]], bucket_counts: dict[str, int], target_size: int
) -> list[tuple[str, dict[str, object]]]:
    selected: list[tuple[str, dict[str, object]]] = []
    seen_tokens: set[str] = set()

    take_cases(
        selected,
        seen_tokens,
        "catastrophic_score0",
        [row for row in rows if row["_score"] == 0.0],
        bucket_counts.get("catastrophic_score0", 0),
        lambda row: (row["_ego_progress"], row["token"]),
    )
    take_cases(
        selected,
        seen_tokens,
        "ttc_only",
        [row for row in rows if row["_reasons"] == ["ttc"]],
        bucket_counts.get("ttc_only", 0),
        lambda row: (row["_score"], row["token"]),
    )
    take_cases(
        selected,
        seen_tokens,
        "direction_only",
        [row for row in rows if row["_reasons"] == ["direction"]],
        bucket_counts.get("direction_only", 0),
        lambda row: (row["_score"], row["token"]),
    )
    take_cases(
        selected,
        seen_tokens,
        "collision_related",
        [row for row in rows if "collision" in row["_reasons"]],
        bucket_counts.get("collision_related", 0),
        lambda row: (row["_score"], row["token"]),
    )
    take_cases(
        selected,
        seen_tokens,
        "drivable_related",
        [row for row in rows if "drivable" in row["_reasons"]],
        bucket_counts.get("drivable_related", 0),
        lambda row: (row["_score"], row["token"]),
    )
    take_cases(
        selected,
        seen_tokens,
        "progress_only",
        [row for row in rows if row["_reasons"] == ["low_progress"]],
        bucket_counts.get("progress_only", 0),
        lambda row: (row["_ego_progress"], row["token"]),
    )
    take_cases(
        selected,
        seen_tokens,
        "low_score_fill",
        [row for row in rows if row["_reasons"]],
        max(0, target_size - len(selected)),
        lambda row: (row["_score"], row["token"]),
    )
    return selected[:target_size]


def build_output_rows(
    selected: list[tuple[str, dict[str, object]]], best_row: dict[str, str], baseline_csv: Path
) -> list[dict[str, object]]:
    output_rows = []
    for rank, (source, row) in enumerate(selected, start=1):
        reasons = list(row["_reasons"])
        output = {
            "rank": rank,
            "token": row["token"],
            "primary_reason": source,
            "selection_source": source,
            "all_reasons": "|".join(reasons),
            "reason_count": len(reasons),
            "baseline_ckpt": best_row["ckpt_name"],
            "baseline_average_score": best_row["average_score"],
            "baseline_pdms_csv": str(baseline_csv),
        }
        for column in PDMS_COLUMNS:
            output[column] = format_float(parse_value(row, column))
        output_rows.append(output)
    return output_rows


def write_grouped_outputs(output_dir: Path, output_rows: list[dict[str, object]], suffix: str) -> None:
    fieldnames = list(output_rows[0].keys()) if output_rows else []
    if not fieldnames:
        return

    for source in sorted({str(row["primary_reason"]) for row in output_rows}):
        source_rows = [row for row in output_rows if row["primary_reason"] == source]
        write_csv(output_dir / "cases_by_primary_reason" / source / f"selected_cases_{suffix}.csv", source_rows, fieldnames)

    for tag in REASON_TAGS:
        tag_rows = [row for row in output_rows if tag in str(row["all_reasons"]).split("|")]
        if tag_rows:
            write_csv(output_dir / "indexes" / f"{tag}_{suffix}.csv", tag_rows, fieldnames)


def print_summary(name: str, rows: list[dict[str, object]]) -> None:
    source_counts = Counter(str(row["primary_reason"]) for row in rows)
    tag_counts = Counter(
        tag for row in rows for tag in str(row["all_reasons"]).split("|") if tag
    )
    scores = [float(row["score"]) for row in rows if row["score"] != ""]
    print(f"\n{name}: {len(rows)} cases")
    print("  source_counts:", dict(source_counts))
    print("  tag_counts:", dict(tag_counts))
    if scores:
        print(f"  score_range: {min(scores):.6g} - {max(scores):.6g}")


def main() -> None:
    args = parse_args()
    baseline_pdms_dir = args.baseline_pdms_dir.resolve()
    output_dir = args.output_dir

    best_row, baseline_csv = find_best_baseline_csv(baseline_pdms_dir)
    raw_rows = read_csv_rows(baseline_csv)
    annotated_rows = annotate_rows(raw_rows, args.score_threshold, args.progress_threshold)
    bad_rows = [row for row in annotated_rows if row["_reasons"]]

    full_selected = select_cases(annotated_rows, FULL_BUCKET_COUNTS, args.full_size)
    quick_selected = select_cases(annotated_rows, QUICK_BUCKET_COUNTS, args.quick_size)

    full_rows = build_output_rows(full_selected, best_row, baseline_csv)
    quick_rows = build_output_rows(quick_selected, best_row, baseline_csv)
    fieldnames = list(full_rows[0].keys()) if full_rows else list(quick_rows[0].keys())

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / f"selected_bad_cases_{args.full_size}.csv", full_rows, fieldnames)
    write_csv(output_dir / f"selected_bad_cases_quick_{args.quick_size}.csv", quick_rows, fieldnames)
    write_grouped_outputs(output_dir, full_rows, str(args.full_size))
    write_grouped_outputs(output_dir, quick_rows, f"quick_{args.quick_size}")

    print("baseline_pdms_dir:", baseline_pdms_dir)
    print("best_ckpt:", best_row["ckpt_name"])
    print("best_average_score:", best_row["average_score"])
    print("baseline_csv:", baseline_csv)
    print("total_rows:", len(annotated_rows))
    print("bad_rows:", len(bad_rows))
    print("output_dir:", output_dir)
    print_summary(f"selected_bad_cases_{args.full_size}", full_rows)
    print_summary(f"selected_bad_cases_quick_{args.quick_size}", quick_rows)


if __name__ == "__main__":
    main()