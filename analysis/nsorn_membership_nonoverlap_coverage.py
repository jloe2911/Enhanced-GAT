"""NSORN membership path coverage after exact train/test-overlap filtering.

This is an additional diagnostic derived from ``path_coverage.py``. It does
not replace or rewrite the raw path-coverage analysis. Run from the repository
root with:

    python analysis/nsorn_membership_nonoverlap_coverage.py

An evaluated membership target is excluded when its normalized RDF triple is
already present exactly in the positive training graph. Coverage for the
remaining targets uses the same training-only ``rdf:type -> rdfs:subClassOf``
path definition as the primary analysis.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from path_coverage import DATASETS, ROOT, analyze_dataset


NSORN_DATASET_NAMES = ("Family", "Pizza 100", "Pizza 250", "OWL2DL-1")


@dataclass(frozen=True)
class NonOverlapCoverageRow:
    dataset: str
    total_membership_test_assertions: int
    directly_overlapping_with_positive_training_graph: int
    non_overlapping_test_assertions: int
    non_overlapping_covered_by_type_subclass_path: int
    non_overlapping_coverage_percent: float
    graph_scope: str
    overlap_definition: str
    train_file: str
    test_file: str
    train_sha256: str
    test_sha256: str


def compute_rows() -> list[NonOverlapCoverageRow]:
    rows: list[NonOverlapCoverageRow] = []
    configs = {config.name: config for config in DATASETS}

    for dataset_name in NSORN_DATASET_NAMES:
        config = configs[dataset_name]
        summary_rows, details = analyze_dataset(config)
        membership_summary = next(
            row for row in summary_rows if row.task == "membership"
        )
        membership_details = [
            detail for detail in details if detail.task == "membership"
        ]
        non_overlapping = [
            detail
            for detail in membership_details
            if not detail.target_present_in_inference_graph
        ]
        covered_non_overlapping = sum(detail.covered for detail in non_overlapping)
        total = len(membership_details)
        overlap = total - len(non_overlapping)

        if total != membership_summary.evaluated_test_assertions:
            raise AssertionError(f"Membership cohort mismatch for {dataset_name}")
        if overlap != membership_summary.target_present_in_inference_graph:
            raise AssertionError(f"Direct-overlap mismatch for {dataset_name}")
        if not non_overlapping:
            raise ValueError(
                f"No non-overlapping membership targets remain for {dataset_name}"
            )

        rows.append(
            NonOverlapCoverageRow(
                dataset=dataset_name,
                total_membership_test_assertions=total,
                directly_overlapping_with_positive_training_graph=overlap,
                non_overlapping_test_assertions=len(non_overlapping),
                non_overlapping_covered_by_type_subclass_path=(covered_non_overlapping),
                non_overlapping_coverage_percent=(
                    100.0 * covered_non_overlapping / len(non_overlapping)
                ),
                graph_scope="positive training assertions only",
                overlap_definition="exact normalized (subject, rdf:type, object) equality",
                train_file=membership_summary.train_file,
                test_file=membership_summary.test_file,
                train_sha256=membership_summary.train_sha256,
                test_sha256=membership_summary.test_sha256,
            )
        )

    return rows


def write_csv(path: Path, rows: list[NonOverlapCoverageRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(NonOverlapCoverageRow.__dataclass_fields__)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            values = asdict(row)
            values["non_overlapping_coverage_percent"] = (
                f"{row.non_overlapping_coverage_percent:.6f}"
            )
            writer.writerow(values)


def write_markdown(path: Path, rows: list[NonOverlapCoverageRow]) -> None:
    pooled_total = sum(row.total_membership_test_assertions for row in rows)
    pooled_overlap = sum(
        row.directly_overlapping_with_positive_training_graph for row in rows
    )
    pooled_non_overlap = sum(row.non_overlapping_test_assertions for row in rows)
    pooled_covered = sum(
        row.non_overlapping_covered_by_type_subclass_path for row in rows
    )
    pooled_percent = 100.0 * pooled_covered / pooled_non_overlap

    lines = [
        "# NSORN membership path coverage: non-overlapping test assertions",
        "",
        (
            "This is an additional leakage-controlled diagnostic. The existing raw "
            "path-coverage analysis and its outputs are unchanged."
        ),
        "",
        (
            "| Dataset | Total membership test assertions | Direct train overlap | "
            "Non-overlapping assertions | Non-overlapping assertions covered | "
            "Coverage among non-overlapping assertions |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.dataset} | {row.total_membership_test_assertions:,} | "
            f"{row.directly_overlapping_with_positive_training_graph:,} | "
            f"{row.non_overlapping_test_assertions:,} | "
            f"{row.non_overlapping_covered_by_type_subclass_path:,} | "
            f"{row.non_overlapping_coverage_percent:.2f}% |"
        )

    lines.extend(
        [
            "",
            (
                f"Descriptively pooling the four datasets gives {pooled_covered:,}/"
                f"{pooled_non_overlap:,} = {pooled_percent:.2f}% coverage after "
                f"excluding {pooled_overlap:,} direct overlaps from {pooled_total:,} "
                "membership test assertions."
            ),
            "",
            "## Definition",
            "",
            (
                "RDFLib parsing and graph deduplication match the NSORN protocol and "
                "the primary analysis. A test target is classified as directly "
                "overlapping when its exact normalized `(subject, rdf:type, object)` "
                "triple occurs in the positive training graph. Such targets are "
                "excluded from both the coverage numerator and denominator."
            ),
            "",
            (
                "For every remaining target `(A, rdf:type, C)`, coverage requires at "
                "least one `B` for which `(A, rdf:type, B)` and "
                "`(B, rdfs:subClassOf, C)` are present in the positive training graph. "
                "The positive training graph is not rewritten by this cohort filter; "
                "validation and test files are not added as path evidence, and the "
                "target edge itself cannot serve as path evidence."
            ),
            "",
            "## Input provenance",
            "",
            "| Dataset | Train SHA-256 | Test SHA-256 |",
            "|---|---|---|",
        ]
    )
    for row in rows:
        lines.append(f"| {row.dataset} | `{row.train_sha256}` | `{row.test_sha256}` |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def latex_escape(value: str) -> str:
    return value.replace("&", r"\&").replace("_", r"\_")


def write_latex(path: Path, rows: list[NonOverlapCoverageRow]) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{Leakage-controlled NSORN membership path coverage after "
            r"excluding exact test assertions already present in the positive "
            r"training graph.}"
        ),
        r"\label{tab:nsorn-membership-nonoverlap-path-coverage}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        (
            r"Dataset & Total & Direct overlap & Non-overlap & "
            r"Covered & Coverage (\%) \\"
        ),
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{latex_escape(row.dataset)} & "
            f"{row.total_membership_test_assertions:,} & "
            f"{row.directly_overlapping_with_positive_training_graph:,} & "
            f"{row.non_overlapping_test_assertions:,} & "
            f"{row.non_overlapping_covered_by_type_subclass_path:,} & "
            f"{row.non_overlapping_coverage_percent:.2f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{minipage}{0.96\linewidth}\footnotesize",
            (
                r"Coverage requires a positive-training-only "
                r"$\texttt{rdf:type}\rightarrow\texttt{rdfs:subClassOf}$ path. "
                r"Exact overlapping membership targets are excluded from the "
                r"numerator and denominator; the training graph itself is unchanged."
            ),
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=ROOT / "analysis/nsorn_membership_nonoverlap_coverage.csv",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=ROOT / "analysis/nsorn_membership_nonoverlap_coverage.md",
    )
    parser.add_argument(
        "--latex-output",
        type=Path,
        default=ROOT / "analysis/nsorn_membership_nonoverlap_coverage.tex",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = compute_rows()
    write_csv(args.csv_output, rows)
    write_markdown(args.report_output, rows)
    write_latex(args.latex_output, rows)
    print(f"Wrote {len(rows)} NSORN membership rows to {args.csv_output}")
    print(f"Wrote diagnostic report to {args.report_output}")
    print(f"Wrote LaTeX table to {args.latex_output}")


if __name__ == "__main__":
    main()
