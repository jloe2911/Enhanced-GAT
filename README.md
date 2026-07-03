# SemREC2023

This branch contains the SemREC benchmark setup for ORE, OWL2Bench, and CaLiGraph.

## Datasets

Download the benchmark datasets and keep the following local layout:

```text
datasets/OWL2Bench/OWL2Bench1/
datasets/OWL2Bench/OWL2Bench2/
datasets/ORE/ORE1/
datasets/ORE/ORE2/
datasets/ORE/ORE3/
datasets/clg/clg_10e4/
datasets/clg/clg_10e5/
```

Dataset sources:

- OWL2Bench and ORE: <https://semrec.github.io/>
- CaLiGraph: <https://data.dws.informatik.uni-mannheim.de/CaLiGraph/CaLiGraph-for-SemREC/SemREC-2022-Datasets/>

## Models

The evaluated model variants are:

- `GAT`: Graph Attention Network.
- `2-Hop GAT`: GAT with an additional two-hop message-passing path.
- `Filtered 2-Hop GAT`: rule-guided two-hop GAT using subclass transitivity and membership reasoning patterns.

Pretrained Colab/SemREC model checkpoints are stored in:

```text
results_semrec/
```

The expected checkpoint names follow this pattern:

```text
<dataset>_GAT.zip
<dataset>_2HopGAT.zip
<dataset>_Filtered2HopGAT.zip
```

## Evaluation

To reuse the pretrained Colab models and calculate `MRR`, `Hits@1`, `Hits@5`, and `Hits@10` for subsumption and membership relations, run:

```powershell
python scripts/evaluate_semrec_models.py
```

The result table is written to:

```text
results_semrec/semrec_reuse_eval_metrics.csv
```

To evaluate only selected datasets:

```powershell
python scripts/evaluate_semrec_models.py --datasets ORE1 OWL2Bench1
```

The script reloads the saved Colab weights into current PyTorch Geometric model modules for compatibility, then evaluates the trained embeddings without retraining.

## Training

To retrain the models from scratch, use:

```text
train.ipynb
```

To run the original notebook-based evaluation workflow, use:

```text
eval.ipynb
```

## Quick Tour

- `caligraph_full.ipynb`: runs the models on the full CaLiGraph ontology.
- `axioms.ipynb`: outputs counts of different axiom types for each dataset.
- `stats.ipynb`: outputs edge and node statistics for each dataset.
- `scripts/evaluate_semrec_models.py`: reuses pretrained SemREC models and writes MRR/Hits metrics for subsumption and membership.
