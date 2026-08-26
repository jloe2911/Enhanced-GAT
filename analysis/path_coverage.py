"""Leakage-safe two-hop path coverage for Filtered 2-Hop GAT datasets.

The primary analysis uses positive training assertions as the inference message
graph.  Validation and test assertions are never added to supporting paths.
Functional-syntax ClassAssertion(C A) axioms are normalized to the RDF triple
(A, rdf:type, C), matching the intended rule and the current NSORN loader.

Run from the repository root:

    python analysis/path_coverage.py

The script writes a summary CSV, a compact LaTeX table, and a short report.
Use --details-output to additionally write one row per evaluated assertion.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, NamedTuple

try:
    import rdflib
    from rdflib import RDF, RDFS
except ImportError as exc:  # pragma: no cover - exercised only in an incomplete env
    raise SystemExit(
        "rdflib is required; install the repository requirements first."
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
RDF_TYPE = str(RDF.type)
RDFS_SUBCLASS = str(RDFS.subClassOf)
FUNCTIONAL_AXIOM = re.compile(
    r"^(SubClassOf|ClassAssertion|ObjectPropertyAssertion)\((.*)\)$"
)
GENERIC_FUNCTIONAL_AXIOM = re.compile(r"^([A-Za-z][A-Za-z0-9]*)\((.*)\)$")
FUNCTIONAL_TERM = re.compile(r"<[^>]+>|owl:Thing|owl:Nothing|[^\s()]+")


class Triple(NamedTuple):
    subject: str
    predicate: str
    object: str


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    family: str
    parser: str
    train_path: Path
    test_path: Path
    validation_path: Path | None = None


@dataclass(frozen=True)
class CoverageRow:
    dataset: str
    dataset_family: str
    task: str
    relation: str
    graph_scope: str
    parser: str
    train_file: str
    test_file: str
    train_sha256: str
    test_sha256: str
    inference_assertions: int
    evaluated_test_assertions: int
    target_present_in_inference_graph: int
    covered_assertions: int
    coverage_percent: float
    distinct_supporting_paths: int
    mean_paths_per_covered_assertion: float
    median_paths_per_covered_assertion: float


@dataclass(frozen=True)
class AssertionDetail:
    dataset: str
    task: str
    assertion_index: int
    subject: str
    relation: str
    object: str
    target_present_in_inference_graph: bool
    covered: bool
    supporting_path_count: int
    intermediate_nodes: tuple[str, ...]


DATASETS = (
    DatasetConfig(
        "OWL2Bench1",
        "SemRec",
        "functional",
        ROOT / "datasets/OWL2Bench/OWL2Bench1/_train_OWL2Bench1.owl",
        ROOT / "datasets/OWL2Bench/OWL2Bench1/_test_OWL2Bench1.owl",
        ROOT / "datasets/OWL2Bench/OWL2Bench1/_valid_OWL2Bench1.owl",
    ),
    DatasetConfig(
        "OWL2Bench2",
        "SemRec",
        "functional",
        ROOT / "datasets/OWL2Bench/OWL2Bench2/_train_OWL2Bench2.owl",
        ROOT / "datasets/OWL2Bench/OWL2Bench2/_test_OWL2Bench2.owl",
        ROOT / "datasets/OWL2Bench/OWL2Bench2/_valid_OWL2Bench2.owl",
    ),
    DatasetConfig(
        "ORE1",
        "SemRec",
        "functional",
        ROOT / "datasets/ORE/ORE1/_train_ORE1.owl",
        ROOT / "datasets/ORE/ORE1/_test_ORE1.owl",
        ROOT / "datasets/ORE/ORE1/_valid_ORE1.owl",
    ),
    DatasetConfig(
        "ORE2",
        "SemRec",
        "functional",
        ROOT / "datasets/ORE/ORE2/_train_ORE2.owl",
        ROOT / "datasets/ORE/ORE2/_test_ORE2.owl",
        ROOT / "datasets/ORE/ORE2/_valid_ORE2.owl",
    ),
    DatasetConfig(
        "ORE3",
        "SemRec",
        "functional",
        ROOT / "datasets/ORE/ORE3/_train_ORE3.owl",
        ROOT / "datasets/ORE/ORE3/_test_ORE3.owl",
        ROOT / "datasets/ORE/ORE3/_valid_ORE3.owl",
    ),
    DatasetConfig(
        "CaLiGraph10e4",
        "SemRec",
        "caligraph",
        ROOT / "datasets/clg/clg_10e4/clg_10e4-train.nt",
        ROOT / "datasets/clg/clg_10e4/clg_10e4-test.nt",
    ),
    DatasetConfig(
        "CaLiGraph10e5",
        "SemRec",
        "caligraph",
        ROOT / "datasets/clg/clg_10e5/clg_10e5-train.nt",
        ROOT / "datasets/clg/clg_10e5/clg_10e5-test.nt",
    ),
    DatasetConfig(
        "Family",
        "NSORN",
        "rdf",
        ROOT / "datasets/noise_family/family_train.owl",
        ROOT / "datasets/noise_family/family_test.owl",
        ROOT / "datasets/noise_family/family_val.owl",
    ),
    DatasetConfig(
        "Pizza 100",
        "NSORN",
        "rdf",
        ROOT / "datasets/noise_pizza/pizza_100_train.owl",
        ROOT / "datasets/noise_pizza/pizza_100_test.owl",
        ROOT / "datasets/noise_pizza/pizza_100_val.owl",
    ),
    DatasetConfig(
        "Pizza 250",
        "NSORN",
        "rdf",
        ROOT / "datasets/noise_pizza/pizza_250_train.owl",
        ROOT / "datasets/noise_pizza/pizza_250_test.owl",
        ROOT / "datasets/noise_pizza/pizza_250_val.owl",
    ),
    DatasetConfig(
        "OWL2DL-1",
        "NSORN",
        "rdf",
        ROOT / "datasets/noise_OWL2Bench/OWL2DL-1_train.owl",
        ROOT / "datasets/noise_OWL2Bench/OWL2DL-1_test.owl",
        ROOT / "datasets/noise_OWL2Bench/OWL2DL-1_val.owl",
    ),
)


def normalize_term(token: str) -> str:
    """Use URI strings consistently while preserving blank-node identifiers."""
    token = token.strip()
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    if token == "owl:Thing":
        return str(rdflib.OWL.Thing)
    if token == "owl:Nothing":
        return str(rdflib.OWL.Nothing)
    return token


def load_functional_assertions(path: Path) -> list[Triple]:
    """Parse the three axiom forms consumed by the SemRec preprocessing.

    ClassAssertion uses OWL functional order (class, individual), so it is
    deliberately reordered into the RDF direction (individual, type, class).
    """
    triples: list[Triple] = []
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            match = FUNCTIONAL_AXIOM.match(line)
            if not match:
                # Preserve the historical loader's generic first-two-term edge
                # for other axiom names (for example EquivalentClasses). Such
                # edges remain in the full message graph but cannot support
                # either relation-specific rule.
                generic_match = GENERIC_FUNCTIONAL_AXIOM.match(line)
                if generic_match:
                    axiom, body = generic_match.groups()
                    terms = FUNCTIONAL_TERM.findall(body)
                    if len(terms) >= 2:
                        triples.append(
                            Triple(
                                normalize_term(terms[0]),
                                axiom,
                                normalize_term(terms[1]),
                            )
                        )
                continue
            axiom, body = match.groups()
            terms = FUNCTIONAL_TERM.findall(body)
            if axiom == "SubClassOf" and len(terms) >= 2:
                triples.append(
                    Triple(
                        normalize_term(terms[0]),
                        RDFS_SUBCLASS,
                        normalize_term(terms[1]),
                    )
                )
            elif axiom == "ClassAssertion" and len(terms) >= 2:
                triples.append(
                    Triple(
                        normalize_term(terms[1]),
                        RDF_TYPE,
                        normalize_term(terms[0]),
                    )
                )
            elif axiom == "ObjectPropertyAssertion" and len(terms) >= 3:
                triples.append(
                    Triple(
                        normalize_term(terms[1]),
                        normalize_term(terms[0]),
                        normalize_term(terms[2]),
                    )
                )
            else:
                raise ValueError(f"Malformed supported axiom at {path}:{line_number}")
    return triples


def load_caligraph_assertions(path: Path) -> list[Triple]:
    """Match the legacy CaLiGraph preprocessing of one concatenated NT line."""
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        lines = handle.readlines()
    if not lines:
        return []

    triples: list[Triple] = []
    for index, chunk in enumerate(lines[0].split(" .")[:-1], start=1):
        terms = chunk.split(" ")
        if len(terms) < 3:
            raise ValueError(f"Malformed CaLiGraph assertion {index} in {path}")
        # The historical loader retained only the first three whitespace
        # tokens, including for literals that contained additional spaces.
        triples.append(
            Triple(*(normalize_term(term) for term in terms[:3]))
        )
    return triples


def load_rdf_assertions(path: Path) -> list[Triple]:
    """Match the current NSORN protocol's RDFLib parsing and graph deduplication."""
    graph = rdflib.Graph()
    graph.parse(path)
    return sorted(
        (Triple(str(subject), str(predicate), str(obj)) for subject, predicate, obj in graph),
        key=lambda triple: (triple.subject, triple.predicate, triple.object),
    )


def load_assertions(config: DatasetConfig, path: Path) -> list[Triple]:
    if not path.exists():
        raise FileNotFoundError(path)
    if config.parser == "functional":
        return load_functional_assertions(path)
    if config.parser == "caligraph":
        return load_caligraph_assertions(path)
    if config.parser == "rdf":
        return load_rdf_assertions(path)
    raise ValueError(f"Unknown parser: {config.parser}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def supporting_intermediates(
    subject: str,
    target: str,
    task: str,
    membership_by_subject: dict[str, set[str]],
    subclass_by_subject: dict[str, set[str]],
) -> tuple[str, ...]:
    """Return distinct B nodes for permitted paths, excluding the target edge."""
    relation = RDF_TYPE if task == "membership" else RDFS_SUBCLASS
    first_objects = (
        membership_by_subject.get(subject, set())
        if task == "membership"
        else subclass_by_subject.get(subject, set())
    )
    intermediates = []
    target_triple = Triple(subject, relation, target)
    for intermediate in first_objects:
        first = Triple(subject, relation, intermediate)
        second = Triple(intermediate, RDFS_SUBCLASS, target)
        if first == target_triple or second == target_triple:
            continue
        if target in subclass_by_subject.get(intermediate, set()):
            intermediates.append(intermediate)
    return tuple(sorted(intermediates))


def analyze_dataset(
    config: DatasetConfig,
) -> tuple[list[CoverageRow], list[AssertionDetail]]:
    train = load_assertions(config, config.train_path)
    test = load_assertions(config, config.test_path)
    train_set = set(train)

    membership_by_subject: dict[str, set[str]] = defaultdict(set)
    subclass_by_subject: dict[str, set[str]] = defaultdict(set)
    for triple in train:
        if triple.predicate == RDF_TYPE:
            membership_by_subject[triple.subject].add(triple.object)
        elif triple.predicate == RDFS_SUBCLASS:
            subclass_by_subject[triple.subject].add(triple.object)

    train_hash = sha256(config.train_path)
    test_hash = sha256(config.test_path)
    rows: list[CoverageRow] = []
    details: list[AssertionDetail] = []

    for task, relation in (
        ("membership", RDF_TYPE),
        ("subsumption", RDFS_SUBCLASS),
    ):
        targets = [triple for triple in test if triple.predicate == relation]
        # A task with no test assertions was not evaluated and is omitted.
        if not targets:
            continue

        path_counts: list[int] = []
        target_present_count = 0
        for assertion_index, target_triple in enumerate(targets):
            target_present = target_triple in train_set
            target_present_count += int(target_present)
            intermediates = supporting_intermediates(
                target_triple.subject,
                target_triple.object,
                task,
                membership_by_subject,
                subclass_by_subject,
            )
            path_counts.append(len(intermediates))
            details.append(
                AssertionDetail(
                    config.name,
                    task,
                    assertion_index,
                    target_triple.subject,
                    relation,
                    target_triple.object,
                    target_present,
                    bool(intermediates),
                    len(intermediates),
                    intermediates,
                )
            )

        covered_counts = [count for count in path_counts if count > 0]
        covered = len(covered_counts)
        rows.append(
            CoverageRow(
                dataset=config.name,
                dataset_family=config.family,
                task=task,
                relation=relation,
                graph_scope="positive training assertions only",
                parser=config.parser,
                train_file=config.train_path.relative_to(ROOT).as_posix(),
                test_file=config.test_path.relative_to(ROOT).as_posix(),
                train_sha256=train_hash,
                test_sha256=test_hash,
                inference_assertions=len(train),
                evaluated_test_assertions=len(targets),
                target_present_in_inference_graph=target_present_count,
                covered_assertions=covered,
                coverage_percent=100.0 * covered / len(targets),
                distinct_supporting_paths=sum(path_counts),
                mean_paths_per_covered_assertion=(
                    statistics.mean(covered_counts) if covered_counts else 0.0
                ),
                median_paths_per_covered_assertion=(
                    statistics.median(covered_counts) if covered_counts else 0.0
                ),
            )
        )
    return rows, details


def write_summary_csv(path: Path, rows: Iterable[CoverageRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(CoverageRow.__dataclass_fields__)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            values = row.__dict__.copy()
            for key in (
                "coverage_percent",
                "mean_paths_per_covered_assertion",
                "median_paths_per_covered_assertion",
            ):
                values[key] = f"{values[key]:.6f}"
            writer.writerow(values)


def write_details_csv(path: Path, details: Iterable[AssertionDetail]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(AssertionDetail.__dataclass_fields__)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for detail in details:
            values = detail.__dict__.copy()
            values["intermediate_nodes"] = " | ".join(detail.intermediate_nodes)
            writer.writerow(values)


def latex_escape(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("#", r"\#")
    )


def write_latex_table(path: Path, rows: list[CoverageRow]) -> None:
    by_dataset = defaultdict(dict)
    for row in rows:
        by_dataset[row.dataset][row.task] = row

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Leakage-safe coverage of evaluated assertions by the two rule-guided paths.}",
        r"\label{tab:filtered-gat-path-coverage}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Dataset & \multicolumn{2}{c}{Membership} & \multicolumn{2}{c}{Subsumption} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & $N$ & Covered (\%) & $N$ & Covered (\%) \\",
        r"\midrule",
    ]
    for config in DATASETS:
        task_rows = by_dataset.get(config.name, {})
        membership = task_rows.get("membership")
        subsumption = task_rows.get("subsumption")

        def cells(row: CoverageRow | None) -> tuple[str, str]:
            if row is None:
                return "--", "--"
            return (
                f"{row.evaluated_test_assertions:,}",
                f"{row.covered_assertions:,} ({row.coverage_percent:.2f})",
            )

        mem_n, mem_covered = cells(membership)
        sub_n, sub_covered = cells(subsumption)
        lines.append(
            f"{latex_escape(config.name)} & {mem_n} & {mem_covered} & "
            f"{sub_n} & {sub_covered} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\begin{minipage}{0.96\linewidth}\footnotesize",
            (
                r"Coverage uses positive training assertions only. A target is covered "
                r"when at least one distinct intermediate node instantiates the relevant "
                r"two-edge pattern; the target edge itself is excluded from evidence."
            ),
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def row_for(rows: list[CoverageRow], dataset: str, task: str) -> CoverageRow:
    return next(row for row in rows if row.dataset == dataset and row.task == task)


def weighted_coverage(rows: Iterable[CoverageRow]) -> float:
    rows = list(rows)
    denominator = sum(row.evaluated_test_assertions for row in rows)
    return 100.0 * sum(row.covered_assertions for row in rows) / denominator


def write_report(path: Path, rows: list[CoverageRow]) -> None:
    owl_membership = [
        row_for(rows, "OWL2Bench1", "membership"),
        row_for(rows, "OWL2Bench2", "membership"),
    ]
    clg_membership = row_for(rows, "CaLiGraph10e5", "membership")
    clg_subsumption = row_for(rows, "CaLiGraph10e5", "subsumption")
    nsorn_membership = [
        row for row in rows if row.dataset_family == "NSORN" and row.task == "membership"
    ]
    nsorn_macro = statistics.mean(row.coverage_percent for row in nsorn_membership)
    nsorn_micro = weighted_coverage(nsorn_membership)
    overlap_rows = [row for row in rows if row.target_present_in_inference_graph]

    overlap_text = ", ".join(
        f"{row.dataset} {row.task} "
        f"({row.target_present_in_inference_graph}/{row.evaluated_test_assertions})"
        for row in overlap_rows
    ) or "none"

    text = f"""# Filtered 2-Hop GAT path coverage

## Inference-graph audit and adopted definition

The primary analysis uses only positive assertions from each clean training file. This is the message graph used by `src/nsorn_protocol.py` and by the corrected evaluation call in `main.py`; validation assertions select a checkpoint but are not encoded, and test assertions only define evaluation queries and the transductive candidate vocabulary. In the NSORN implementation, however, candidate class/individual sets are derived from a tensor that contains train, validation, and all selected test variants, so test endpoints and their broad types influence the ranking universe even though test edges do not carry encoder messages. Full ontology files, validation files, and other test/noise variants are not added to a supporting path. Stored training triples may already be materialized upstream, but this repository performs no additional logical inference during loading.

The legacy SemRec notebook is an important non-equivalent alternative: training used the clean training graph and ignored validation, but evaluation rebuilt embeddings from each complete test relation graph, including every target assertion, and also inserted sampled negative edges into message passing. Its historical functional loader encoded `ClassAssertion(C A)` in the reverse `C -> A` direction. In addition, the notebook trained the checkpoint named Filtered 2-Hop GAT through the ordinary `2-Hop GAT` branch. That test-graph definition is not leakage-safe and does not faithfully instantiate the stated membership rule, so it is audited but is not used for the coverage table. The SemRec rows below instead apply the intended RDF normalization and the leakage-safe positive-training graph that a valid inference procedure would use.

The two current code paths also differ. `FilteredTwoHopGatEncoder` in the NSORN protocol explicitly constructs `subClassOf o subClassOf` and `rdf:type o subClassOf`, exactly matching the two rules. The non-NSORN `GNN` path constructs the subclass square but supplies the one-hop membership graph and the subclass square as separate inputs; it never explicitly constructs `rdf:type o subClassOf`. Therefore the adopted definition is directly model-faithful for the current NSORN Filtered encoder and is the intended, leakage-safe semantic analysis for SemRec; it must not be presented as a literal diagnostic of the historically saved SemRec Filtered checkpoint.

No inverse relations are generated. Explicitly stored inverse predicates remain ordinary training assertions. `GATConv` disables automatic self-loops; linear residual terms provide self-information without adding graph edges. Two-hop adjacency can nevertheless contain a diagonal entry if two stored edges form a cycle. Numeric relation IDs are loader-run-specific in the NSORN protocol, so the analysis identifies relations by their stable canonical URIs `{RDF_TYPE}` and `{RDFS_SUBCLASS}`. In the legacy SemRec full-train graphs, `SubClassOf`/`rdfs:subClassOf` was ID 0 and `ClassAssertion`/`rdf:type` was ID 1, but those attributes were discarded when the homogeneous adjacency was constructed.

Exact targets already present in the positive training graph were found for: {overlap_text}. The overlapping `rdf:type` targets are ontology/schema declarations (for example OWL classes and properties), not ABox memberships. They remain in the evaluated denominator because the NSORN evaluation code treats every `rdf:type` triple as Membership, but the script explicitly forbids the target edge from serving as either edge of its own supporting path. The nine subsumption targets in each Pizza test file are Genealogy/Family axioms rather than Pizza axioms; the raw evaluator did score them, so they are retained and flagged rather than silently removed.

## Methods paragraph

For each evaluated test assertion, path coverage was computed over the positive training assertions available to the encoder, after applying the repository's RDF term normalization and converting OWL functional-syntax `ClassAssertion(C A)` to `(A, rdf:type, C)`. A subsumption target `(A, rdfs:subClassOf, C)` was marked covered iff at least one distinct class `B` satisfied both `(A, rdfs:subClassOf, B)` and `(B, rdfs:subClassOf, C)` in the training graph. A membership target `(A, rdf:type, C)` was marked covered iff at least one distinct class `B` satisfied `(A, rdf:type, B)` and `(B, rdfs:subClassOf, C)`. Validation and test assertions, generated negative edges, full-ontology files, inverse-edge augmentation, and runtime closure were excluded. The target assertion itself was removed as possible evidence per example. Percentages use the exact number of relation-specific test assertions scored by the corresponding evaluation path; supporting-path statistics count distinct intermediate nodes.

## Results paragraph

Coverage is dataset-dependent and should be interpreted as structural opportunity, not as an explanation of model accuracy. OWL2Bench membership coverage is {owl_membership[0].coverage_percent:.2f}% and {owl_membership[1].coverage_percent:.2f}%, while its subsumption targets have no training-only two-edge witnesses. ORE membership coverage is roughly 50--53%, but its subsumption coverage is also zero. CaLiGraph10e4 has substantially higher coverage for both tasks; CaLiGraph10e5 falls to {clg_membership.coverage_percent:.2f}% for membership and {clg_subsumption.coverage_percent:.2f}% for subsumption. Across the four clean NSORN datasets, membership coverage is {nsorn_macro:.2f}% by unweighted dataset mean and {nsorn_micro:.2f}% when assertions are pooled; all raw NSORN subsumption evaluations have zero eligible two-hop witnesses. Direct schema overlap in Family and OWL2DL-1, the inclusion of schema `rdf:type` triples in the Membership task, and the cross-ontology Pizza subsumption targets are separate cohort-quality issues and must not be described as two-hop coverage.

## Thesis-claim comparison

- **OWL2Bench membership, approximately 17--22%:** supported. The recomputed values are {owl_membership[0].coverage_percent:.2f}% and {owl_membership[1].coverage_percent:.2f}%.
- **CaLiGraph10e5 subsumption, approximately 0.34%:** not supported. Subsumption is {clg_subsumption.coverage_percent:.2f}% ({clg_subsumption.covered_assertions}/{clg_subsumption.evaluated_test_assertions}); {clg_membership.coverage_percent:.2f}% ({clg_membership.covered_assertions}/{clg_membership.evaluated_test_assertions}) is the membership value and is the likely source of the 0.34% claim.
- **Membership across NSORN, approximately 9%:** not supported under either common aggregation. The unweighted mean is {nsorn_macro:.2f}% and pooled coverage is {nsorn_micro:.2f}%.

## Assumptions and limitations

- The checked-in split files are the authoritative evaluated cohorts; no external SemRec or NSORN regeneration is assumed.
- A task is included when the raw evaluation code scored at least one matching test relation. This retains the invalid Genealogy subsumption rows in both Pizza datasets; omitting them would be a separate corrected-cohort analysis.
- Stored training assertions are treated as available even if an upstream generator materialized them. The repository contains no per-triple provenance that can separate asserted from pre-inferred training axioms.
- Functional-syntax membership uses standard OWL/RDF semantics. This intentionally corrects the legacy SemRec loader's reversed edge direction; consequently, the SemRec percentages describe coverage of the stated logical rule under a leakage-safe corrected inference graph, not what the historically saved nominal Filtered checkpoint literally encoded.
- RDFLib graph parsing deduplicates RDF triples, matching the current NSORN loader. The functional and CaLiGraph parsers preserve the legacy evaluated line multiplicity; the current files contain no duplicate targets for the reported task rows.
- Distinct paths are distinct intermediate nodes `B`; duplicate serializations of the same two triples are not separate logical paths.
- Validation-only and train-plus-validation graphs are defensible post-selection analysis variants, but neither is the actual encoder message graph in the current implementation, so they are not mixed into the primary results.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def self_test() -> None:
    membership = defaultdict(set, {"a": {"b", "c"}})
    subclass = defaultdict(set, {"b": {"c"}, "a": {"b"}})
    assert supporting_intermediates("a", "c", "membership", membership, subclass) == (
        "b",
    )
    assert supporting_intermediates("a", "c", "subsumption", membership, subclass) == (
        "b",
    )
    # Direct targets cannot create a path through a self-loop-shaped endpoint.
    subclass["c"].add("c")
    assert supporting_intermediates("a", "c", "subsumption", membership, subclass) == (
        "b",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=ROOT / "analysis/path_coverage_results.csv",
    )
    parser.add_argument(
        "--latex-output",
        type=Path,
        default=ROOT / "analysis/path_coverage_table.tex",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=ROOT / "analysis/path_coverage_report.md",
    )
    parser.add_argument(
        "--details-output",
        type=Path,
        help="Optional CSV with one row per evaluated assertion.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    self_test()
    rows: list[CoverageRow] = []
    details: list[AssertionDetail] = []
    for config in DATASETS:
        dataset_rows, dataset_details = analyze_dataset(config)
        rows.extend(dataset_rows)
        details.extend(dataset_details)

    write_summary_csv(args.csv_output, rows)
    write_latex_table(args.latex_output, rows)
    write_report(args.report_output, rows)
    if args.details_output:
        write_details_csv(args.details_output, details)

    print(f"Wrote {len(rows)} dataset/task rows to {args.csv_output}")
    print(f"Wrote LaTeX table to {args.latex_output}")
    print(f"Wrote methods/results report to {args.report_output}")
    if args.details_output:
        print(f"Wrote {len(details)} assertion rows to {args.details_output}")


if __name__ == "__main__":
    main()
