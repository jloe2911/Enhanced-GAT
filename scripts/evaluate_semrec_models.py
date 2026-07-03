import argparse
import csv
import random
import sys
from pathlib import Path

import networkx as nx
import torch
import torch_geometric
import torch_geometric.inspector as pyg_inspector

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gnn import GNN, GAT, Two_Hop_GAT
from src.utils import load_clg_graphs, load_ore_graphs


sys.modules["torch_geometric.nn.conv.utils.inspector"] = pyg_inspector


def apply_legacy_pyg_compatibility():
    from torch_geometric.nn.dense.linear import Linear as PyGLinear

    if not hasattr(PyGLinear, "_lazy_load_hook"):
        PyGLinear._lazy_load_hook = None

    original_implements = pyg_inspector.Inspector.implements

    def implements(self, func_name):
        if not hasattr(self, "_cls"):
            return False
        return original_implements(self, func_name)

    pyg_inspector.Inspector.implements = implements


def dataset_configs():
    return [
        {
            "dataset": "OWL2Bench1",
            "path": "./datasets/OWL2Bench/OWL2Bench1/",
            "train_file": "_train_OWL2Bench1.owl",
            "test_file": "_test_OWL2Bench1.owl",
            "loader": load_ore_graphs,
        },
        {
            "dataset": "OWL2Bench2",
            "path": "./datasets/OWL2Bench/OWL2Bench2/",
            "train_file": "_train_OWL2Bench2.owl",
            "test_file": "_test_OWL2Bench2.owl",
            "loader": load_ore_graphs,
        },
        {
            "dataset": "ORE1",
            "path": "./datasets/ORE/ORE1/",
            "train_file": "_train_ORE1.owl",
            "test_file": "_test_ORE1.owl",
            "loader": load_ore_graphs,
        },
        {
            "dataset": "ORE2",
            "path": "./datasets/ORE/ORE2/",
            "train_file": "_train_ORE2.owl",
            "test_file": "_test_ORE2.owl",
            "loader": load_ore_graphs,
        },
        {
            "dataset": "ORE3",
            "path": "./datasets/ORE/ORE3/",
            "train_file": "_train_ORE3.owl",
            "test_file": "_test_ORE3.owl",
            "loader": load_ore_graphs,
        },
        {
            "dataset": "clg_10e4",
            "path": "./datasets/clg/clg_10e4/",
            "train_file": "clg_10e4-train.nt",
            "test_file": "clg_10e4-test.nt",
            "loader": load_clg_graphs,
        },
        {
            "dataset": "clg_10e5",
            "path": "./datasets/clg/clg_10e5/",
            "train_file": "clg_10e5-train.nt",
            "test_file": "clg_10e5-test.nt",
            "loader": load_clg_graphs,
        },
    ]


def model_specs(dataset_name, models_dir):
    return [
        ("GAT", "GAT", models_dir / f"{dataset_name}_GAT.zip"),
        ("2-Hop GAT", "2-Hop GAT", models_dir / f"{dataset_name}_2HopGAT.zip"),
        (
            "Filtered 2-Hop GAT",
            "2-Hop GAT",
            models_dir / f"{dataset_name}_Filtered2HopGAT.zip",
        ),
    ]


def load_model(path, device):
    model = torch.load(path, map_location=device, weights_only=False)
    model.device = device
    model.node_embeds = model.node_embeds.to(device)
    old_state = model.model.state_dict()
    if isinstance(model.model, GAT):
        fresh_model = GAT(model.hidden_dim, model.output_dim).to(device)
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=device)
        fresh_model(model.node_embeds[:2], edge_index)
    elif isinstance(model.model, Two_Hop_GAT):
        fresh_model = Two_Hop_GAT(model.hidden_dim, model.output_dim).to(device)
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=device)
        fresh_model(model.node_embeds[:2], edge_index, edge_index)
    else:
        raise TypeError(f"Unsupported model type in {path}: {type(model.model)}")

    fresh_model.load_state_dict(old_state)
    model.model = fresh_model
    model.model.eval()
    return model


def graph_edge_index(graph, device):
    adj = nx.to_scipy_sparse_array(graph)
    return torch_geometric.utils.from_scipy_sparse_matrix(adj)[0].to(device), adj


def model_output(model, variant, graph, device):
    edge_index, adj = graph_edge_index(graph, device)
    if variant == "2-Hop GAT":
        edge_index_2hop = torch_geometric.utils.from_scipy_sparse_matrix(adj.dot(adj))[
            0
        ].to(device)
        return model.model(model.node_embeds, edge_index, edge_index_2hop).to(device)
    return model.model(model.node_embeds, edge_index).to(device)


def candidate_nodes(pos_edge_index, tail_pred=True):
    row = 1 if tail_pred else 0
    return sorted(set(pos_edge_index[row, :].detach().cpu().tolist()))


def ranking_metrics(graph, output, max_candidates, device, seed=10):
    pos_edge_index, _ = graph_edge_index(graph, device)
    candidates = candidate_nodes(pos_edge_index, tail_pred=True)
    ranks = []
    rng = random.Random(seed)

    for idx in range(pos_edge_index.size(1)):
        head = pos_edge_index[0, idx].item()
        true_tail = pos_edge_index[1, idx].item()
        negatives = [
            tail
            for tail in candidates
            if tail != true_tail and not graph.has_edge(head, tail)
        ]

        if max_candidates and len(negatives) > max_candidates:
            negatives = rng.sample(negatives, max_candidates)

        eval_tails = negatives + [true_tail]
        head_embed = output[head].unsqueeze(0)
        tail_embeds = output[torch.tensor(eval_tails, dtype=torch.long, device=device)]
        scores = torch.sum(tail_embeds * head_embed, dim=-1)
        true_score = scores[-1]
        rank = int((scores >= true_score).sum().item())
        ranks.append(rank)

    if not ranks:
        return {
            "MRR": float("nan"),
            "Hits@1": float("nan"),
            "Hits@5": float("nan"),
            "Hits@10": float("nan"),
            "test_edges": 0,
        }

    rank_tensor = torch.tensor(ranks, dtype=torch.float)
    return {
        "MRR": torch.mean(1.0 / rank_tensor).item(),
        "Hits@1": torch.mean((rank_tensor <= 1).float()).item(),
        "Hits@5": torch.mean((rank_tensor <= 5).float()).item(),
        "Hits@10": torch.mean((rank_tensor <= 10).float()).item(),
        "test_edges": len(ranks),
    }


def evaluate_dataset(config, models_dir, device, max_candidates):
    (
        _g_train,
        _g_train_filter_subclass,
        _g_train_filter_assertion,
        _g_test,
        g_test_filter_subclass,
        g_test_filter_assertion,
    ) = config["loader"](config["path"], config["train_file"], config["test_file"])

    relation_graphs = [
        ("subsumption", g_test_filter_subclass),
        ("membership", g_test_filter_assertion),
    ]
    rows = []

    for model_name, variant, path in model_specs(config["dataset"], models_dir):
        if not path.exists():
            print(f"Missing model: {path}")
            continue

        model = load_model(path, device)
        for relation_name, graph in relation_graphs:
            if graph.number_of_edges() == 0:
                continue
            with torch.no_grad():
                output = model_output(model, variant, graph, device)
                metrics = ranking_metrics(graph, output, max_candidates, device)
            rows.append(
                {
                    "dataset": config["dataset"],
                    "model": model_name,
                    "relation": relation_name,
                    **metrics,
                }
            )
            print(
                f"{config['dataset']} | {model_name} | {relation_name}: "
                f"MRR={metrics['MRR']:.4f}, "
                f"Hits@1={metrics['Hits@1']:.4f}, "
                f"Hits@5={metrics['Hits@5']:.4f}, "
                f"Hits@10={metrics['Hits@10']:.4f}"
            )

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default="results_semrec")
    parser.add_argument(
        "--output", default="results_semrec/semrec_reuse_eval_metrics.csv"
    )
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--max-candidates", type=int, default=100)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    apply_legacy_pyg_compatibility()
    device = torch.device(args.device)
    wanted = set(args.datasets or [])
    configs = [
        config
        for config in dataset_configs()
        if not wanted or config["dataset"] in wanted
    ]

    rows = []
    for config in configs:
        rows.extend(
            evaluate_dataset(
                config,
                Path(args.models_dir),
                device,
                max_candidates=args.max_candidates,
            )
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "model",
        "relation",
        "MRR",
        "Hits@1",
        "Hits@5",
        "Hits@10",
        "test_edges",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
