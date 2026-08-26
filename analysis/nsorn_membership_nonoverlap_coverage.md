# NSORN membership path coverage: non-overlapping test assertions

This is an additional leakage-controlled diagnostic. The existing raw path-coverage analysis and its outputs are unchanged.

| Dataset | Total membership test assertions | Direct train overlap | Non-overlapping assertions | Non-overlapping assertions covered | Coverage among non-overlapping assertions |
|---|---:|---:|---:|---:|---:|
| Family | 310 | 59 | 251 | 57 | 22.71% |
| Pizza 100 | 364 | 0 | 364 | 88 | 24.18% |
| Pizza 250 | 438 | 0 | 438 | 96 | 21.92% |
| OWL2DL-1 | 510 | 247 | 263 | 39 | 14.83% |

Descriptively pooling the four datasets gives 280/1,316 = 21.28% coverage after excluding 306 direct overlaps from 1,622 membership test assertions.

## Definition

RDFLib parsing and graph deduplication match the NSORN protocol and the primary analysis. A test target is classified as directly overlapping when its exact normalized `(subject, rdf:type, object)` triple occurs in the positive training graph. Such targets are excluded from both the coverage numerator and denominator.

For every remaining target `(A, rdf:type, C)`, coverage requires at least one `B` for which `(A, rdf:type, B)` and `(B, rdfs:subClassOf, C)` are present in the positive training graph. The positive training graph is not rewritten by this cohort filter; validation and test files are not added as path evidence, and the target edge itself cannot serve as path evidence.

## Input provenance

| Dataset | Train SHA-256 | Test SHA-256 |
|---|---|---|
| Family | `8c0c2bc8bc8c028dab68f27900024df946bb0287e80b6f8a1167a015d726e632` | `c13f9a36cefc084e629134235e935fc14ce60129cf12b00a5db633352844fea7` |
| Pizza 100 | `7c3faff7faac821e171206443a8d220b2639c17c2941952d889cf4422fd8ffd8` | `d039afd85046de5131be44e746344ddc9d8a1c97c3e05fc9d8a53c0c17af5142` |
| Pizza 250 | `bb234481ca2df822da8d29be272309440d7bd7f25b65d362026b2ad60181b828` | `9d2816021dad25d90a19f6e80fdbcee4359c5858e9fe2d7dd3e85e51746d7819` |
| OWL2DL-1 | `2903c7d6e3f65c9437db07cf7457ec134ad257bf552011adada0982dd63b27c9` | `fcd1f4e657005de781865e801bbffc820fadbfd8f1a4f56aaf6bcacde664e2c6` |
