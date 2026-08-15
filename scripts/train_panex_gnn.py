import argparse
import os
import json
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli
from torch.nn import Linear, Dropout, LayerNorm
from torch_geometric.nn import GCNConv, GraphNorm, GlobalAttention, global_mean_pool
from torch_geometric.utils import subgraph
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import networkx as nx

import matplotlib
matplotlib.use("Agg")  # headless: save figures without a display (WSL/servers)
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, roc_curve, precision_recall_curve, auc

# =========================================================================
# MODEL DEFINITION  (ported from GCN_TopKPoolingAttentionPooling_..._CAM.ipynb)
#
# Key differences vs. the earlier PanEx-GNN model:
#   - node features arrive as TWO tensors, data.x (k-mer) + data.pos (node2vec),
#     concatenated inside forward();
#   - GraphNorm (per-graph, node level) + LayerNorm (graph level) replace
#     BatchNorm, so train/eval are consistent and batch_size=1 is safe;
#   - Grad-CAM activations/gradients are captured BEFORE the pooling layer so
#     causal genes are scored on the full node set (the "CAM" variant).
# =========================================================================


class HierarchicalRLPooling(nn.Module):
    """Stochastic node-selection ("RL") pooling with a straight-through estimator
    and a top-k fail-safe that guarantees at least `min_keep_nodes` per graph."""

    def __init__(self, in_dim, min_keep_nodes=5):
        super().__init__()
        self.min_keep_nodes = min_keep_nodes
        self.policy_net = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Linear(in_dim // 2, 1),
        )

    def forward(self, x, edge_index, batch):
        logits = self.policy_net(x).squeeze(-1)
        probs = torch.sigmoid(logits)

        # Straight-through estimator: sample in training, threshold in eval.
        if self.training:
            m = Bernoulli(probs)
            actions = m.sample()
            mask = actions + probs - probs.detach()
        else:
            mask = (probs > 0.5).float()

        keep_idx = mask > 0.5
        force_mask = torch.zeros_like(keep_idx, dtype=torch.bool)

        # Top-k fail-safe: never let a graph collapse below min_keep_nodes.
        num_graphs = batch.max().item() + 1
        for i in range(num_graphs):
            graph_node_mask = (batch == i)
            current_kept = keep_idx[graph_node_mask].sum().item()
            if current_kept < self.min_keep_nodes:
                probs_in_graph = probs[graph_node_mask]
                total_nodes_in_graph = probs_in_graph.size(0)
                k = min(self.min_keep_nodes, total_nodes_in_graph)
                _, top_k_local_indices = torch.topk(probs_in_graph, k)
                global_indices = torch.where(graph_node_mask)[0][top_k_local_indices]
                force_mask[global_indices] = True

        keep_idx = keep_idx | force_mask
        # Keep gradients flowing for rescued nodes without in-place ops.
        ste_ones = 1.0 + probs - probs.detach()
        mask = torch.where(force_mask, ste_ones, mask)

        x_masked = x * mask.unsqueeze(-1)
        x_new = x_masked[keep_idx]
        batch_new = batch[keep_idx]

        edge_index_new, _ = subgraph(
            subset=keep_idx,
            edge_index=edge_index,
            relabel_nodes=True,
            num_nodes=x.size(0),
        )

        return x_new, edge_index_new, batch_new, keep_idx, probs


class SubGraphClassiferGCN(nn.Module):
    def __init__(self, in_dim, pos_dim, hidden_dim, out_dim, dropout_p=0.3):
        super().__init__()
        # GNN layers (input = k-mer features concatenated with positional features)
        self.conv1 = GCNConv(in_dim + pos_dim, hidden_dim)
        self.gn1 = GraphNorm(hidden_dim)

        # Graph-pruning pooling layer
        self.gpool = HierarchicalRLPooling(in_dim=hidden_dim)

        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.gn2 = GraphNorm(hidden_dim)

        # Global attention readout + graph-level LayerNorm
        self.att_pool = GlobalAttention(
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        )
        self.ln_pool = LayerNorm(hidden_dim)

        # Classifier head
        self.fc1 = Linear(hidden_dim, hidden_dim)
        self.dropout = Dropout(dropout_p)
        self.fc2 = Linear(hidden_dim, out_dim)

        # Grad-CAM buffers (captured on the FULL node set, before pooling)
        self.activations = None
        self.gradients = None
        self.batch_full = None
        self.keep_idx = None

    def save_gradient(self, grad):
        self.gradients = grad

    def forward(self, data):
        x = torch.cat([data.x, data.pos], dim=1)
        edge_index, batch = data.edge_index, data.batch

        # GCN block 1 on all original nodes
        x = F.relu(self.gn1(self.conv1(x, edge_index), batch))

        # Capture activations/gradients BEFORE pruning (Grad-CAM on full graph)
        if not self.training:
            self.activations = x.detach()
            self.batch_full = batch.detach()
            x.register_hook(self.save_gradient)

        # Hierarchical pooling (structure pruning)
        x, edge_index, batch, keep_idx, probs = self.gpool(x, edge_index, batch)
        if not self.training:
            self.keep_idx = keep_idx.detach()

        # GCN block 2 on the pruned graph
        x = self.conv2(x, edge_index)
        x = self.gn2(x, batch)
        x = F.relu(x)

        # Global attention readout
        x_pool = self.att_pool(x, batch)
        x_pool = self.ln_pool(x_pool)
        x_pool = self.dropout(x_pool)

        # Classification
        x_out = F.relu(self.fc1(x_pool))
        x_out = self.dropout(x_out)
        out = self.fc2(x_out)

        return out, probs, keep_idx

    def get_cam(self):
        """Grad-CAM scores for the full (pre-pooling) node set."""
        if self.gradients is None or self.activations is None:
            raise ValueError("backward() must be called before get_cam()!")
        weights = global_mean_pool(self.gradients, self.batch_full)
        node_weights = weights[self.batch_full]
        cam = (self.activations * node_weights).sum(dim=1)
        cam = F.relu(cam)
        return cam.cpu().numpy()


# =========================================================================
# DATA LOADING
# =========================================================================

def load_graph_data(sample_id, graphs_dir, tfidf_dict, node2vec_dict, label):
    """Load one graphml and attach separate x (k-mer) and pos (node2vec) tensors."""
    graph_path = os.path.join(graphs_dir, sample_id, f"{sample_id}_graph.graphml")
    if not os.path.exists(graph_path):
        return None

    G = nx.read_graphml(graph_path)
    node_ids = list(G.nodes())
    node_map = {node: idx for idx, node in enumerate(node_ids)}

    len_x = len(next(iter(tfidf_dict.values()))) if tfidf_dict else 0
    len_pos = len(next(iter(node2vec_dict.values()))) if node2vec_dict else 0

    x_feats, pos_feats = [], []
    for node in node_ids:
        x_feats.append(np.asarray(tfidf_dict.get(node, np.zeros(len_x)), dtype=np.float32))
        pos_feats.append(np.asarray(node2vec_dict.get(node, np.zeros(len_pos)), dtype=np.float32))

    x = torch.tensor(np.array(x_feats), dtype=torch.float)
    pos = torch.tensor(np.array(pos_feats), dtype=torch.float)

    edge_index = [[node_map[u], node_map[v]] for u, v in G.edges()]
    edge_index = (
        torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        if edge_index else torch.empty((2, 0), dtype=torch.long)
    )

    data = Data(x=x, edge_index=edge_index, pos=pos, y=torch.tensor([label], dtype=torch.long))
    data.sample_id = sample_id
    return data


# =========================================================================
# TRAINING / EVALUATION UTILITIES
# =========================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def train(model, loader, optimizer, criterion, device, target_keep_ratio, sparsity_lambda):
    model.train()
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        out, probs, _ = model(batch)
        if out.size(0) != batch.y.size(0):
            continue
        loss_cls = criterion(out, batch.y)
        loss_sparsity = torch.abs(probs.mean() - target_keep_ratio)
        loss = loss_cls + sparsity_lambda * loss_sparsity
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
    return total_loss / max(len(loader.dataset), 1)


def test(model, loader, device):
    # NOTE: no torch.no_grad() here. In eval mode the model registers a
    # backward hook on its conv1 output for Grad-CAM, which requires grad
    # tracking to be enabled; wrapping this in no_grad() would raise.
    model.eval()
    correct = 0
    preds, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        out, _, _ = model(batch)
        pred = out.argmax(dim=1)
        correct += int((pred == batch.y).sum())
        preds.extend(pred.detach().cpu().numpy())
        labels.extend(batch.y.cpu().numpy())
    if labels:
        f1 = f1_score(labels, preds, average="binary", pos_label=1, zero_division=0)
        acc = correct / max(len(loader.dataset), 1)
    else:
        f1, acc = 0.0, 0.0
    return acc, f1, preds, labels


def evaluate_ensemble(models, loader, device):
    """Soft-voting (avg probs) and hard-voting (majority) over an ensemble."""
    for model in models:
        model.eval()

    # NOTE: no torch.no_grad() — see the comment in test(); the eval-mode
    # Grad-CAM hook requires grad tracking. We detach outputs explicitly instead.
    soft_preds_all, hard_preds_all, labels_all, soft_probs_all = [], [], [], []
    for batch in loader:
        batch = batch.to(device)
        labels_all.extend(batch.y.cpu().numpy())

        batch_probs, batch_hard_votes = [], []
        for model in models:
            out, _, _ = model(batch)
            probs_sm = F.softmax(out, dim=1)
            batch_probs.append(probs_sm.detach().unsqueeze(0))
            batch_hard_votes.append(out.argmax(dim=1).detach().unsqueeze(0))

        avg_probs = torch.mean(torch.cat(batch_probs, dim=0), dim=0)
        soft_preds_all.extend(avg_probs.argmax(dim=1).cpu().numpy())
        soft_probs_all.extend(avg_probs[:, 1].cpu().numpy())

        hard_pred, _ = torch.mode(torch.cat(batch_hard_votes, dim=0), dim=0)
        hard_preds_all.extend(hard_pred.cpu().numpy())

    return {
        "labels": labels_all,
        "soft_preds": soft_preds_all,
        "soft_probs": soft_probs_all,
        "hard_preds": hard_preds_all,
        "soft_acc": accuracy_score(labels_all, soft_preds_all),
        "soft_f1": f1_score(labels_all, soft_preds_all, average="binary", pos_label=1, zero_division=0),
        "hard_acc": accuracy_score(labels_all, hard_preds_all),
        "hard_f1": f1_score(labels_all, hard_preds_all, average="binary", pos_label=1, zero_division=0),
    }


def _safe_auc(x, y):
    try:
        val = auc(x, y)
        return float(val) if val == val else float("nan")  # NaN guard
    except Exception:
        return float("nan")


def plot_roc_curve(labels, probs, filename):
    if len(set(labels)) < 2:
        return [], [], float("nan")
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = _safe_auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()
    return fpr.tolist(), tpr.tolist(), roc_auc


def plot_pr_curve(labels, probs, filename):
    if len(set(labels)) < 2:
        return [], [], float("nan")
    precision, recall, _ = precision_recall_curve(labels, probs)
    pr_auc = _safe_auc(recall, precision)
    plt.figure()
    plt.plot(recall, precision, color="blue", lw=2, label=f"PR curve (area = {pr_auc:.2f})")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()
    return precision.tolist(), recall.tolist(), pr_auc


# =========================================================================
# ONE SEED: K-fold ensemble training + hold-out test evaluation
# =========================================================================

def run_one_seed(seed, dataset_train, dataset_test, train_labels, in_dim, pos_dim, args, device):
    set_seed(seed)
    ab = args.label_col
    print(f"\n{'='*36}\nSEED {seed}\n{'='*36}")

    skf = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=seed)
    best_models = []
    fold_val = []

    for fold, (ti, vi) in enumerate(skf.split(np.zeros(len(dataset_train)), train_labels)):
        train_loader = DataLoader([dataset_train[i] for i in ti], batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader([dataset_train[i] for i in vi], batch_size=args.batch_size)

        model = SubGraphClassiferGCN(in_dim, pos_dim, args.hidden_dim, 2, args.dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.CrossEntropyLoss()

        best_f1, best_acc, best_state = -1.0, 0.0, None
        for ep in range(1, args.epochs + 1):
            if ep <= args.anneal_epochs:
                keep = args.start_ratio - (args.start_ratio - args.target_ratio) * (ep / args.anneal_epochs)
            else:
                keep = args.target_ratio
            loss = train(model, train_loader, optimizer, criterion, device, keep, args.sparsity_lambda)
            acc, f1, _, _ = test(model, val_loader, device)
            if f1 > best_f1:
                best_f1, best_acc, best_state = f1, acc, copy.deepcopy(model.state_dict())
            if ep % 20 == 0:
                print(f"  seed {seed} fold {fold+1} | epoch {ep:3d} | loss {loss:.4f} | val F1 {f1:.4f}")

        print(f"  seed {seed} fold {fold+1} | best val F1 {best_f1:.4f} (acc {best_acc:.4f})")
        fold_val.append({"fold": fold + 1, "best_val_f1": best_f1, "best_val_acc": best_acc})

        if best_state is not None:
            model_path = os.path.join(args.out_dir, f"{ab}_seed{seed}_best_model_fold_{fold+1}.pt")
            torch.save(best_state, model_path)
            m = SubGraphClassiferGCN(in_dim, pos_dim, args.hidden_dim, 2, args.dropout).to(device)
            m.load_state_dict(best_state)
            best_models.append(m)

    if not best_models:
        print(f"  seed {seed}: no valid fold models; skipping test evaluation.")
        return None

    # ---- Ensemble evaluation on the hold-out test set ----
    test_loader = DataLoader(dataset_test, batch_size=args.batch_size)
    metrics = evaluate_ensemble(best_models, test_loader, device)
    labels = np.array(metrics["labels"])
    soft_probs = np.array(metrics["soft_probs"])

    roc_png = os.path.join(args.out_dir, f"{ab}_seed{seed}_roc_curve.png")
    pr_png = os.path.join(args.out_dir, f"{ab}_seed{seed}_pr_curve.png")
    fpr, tpr, roc_auc = plot_roc_curve(labels, soft_probs, roc_png)
    precision, recall, pr_auc = plot_pr_curve(labels, soft_probs, pr_png)

    print(f"  seed {seed} TEST | F1 {metrics['soft_f1']:.4f} | Acc {metrics['soft_acc']:.4f} "
          f"| AUC-ROC {roc_auc:.4f} | AUC-PR {pr_auc:.4f} "
          f"(hard: F1 {metrics['hard_f1']:.4f} Acc {metrics['hard_acc']:.4f})")

    results_to_save = {
        "seed": seed,
        "antibiotic": ab,
        "fold_validation": fold_val,
        "test_metrics": {
            "soft_voting": {
                "accuracy": metrics["soft_acc"],
                "f1_score": metrics["soft_f1"],
                "auc_roc": roc_auc,
                "auc_pr": pr_auc,
            },
            "hard_voting": {
                "accuracy": metrics["hard_acc"],
                "f1_score": metrics["hard_f1"],
            },
        },
        "roc_curve_data": {"fpr": fpr, "tpr": tpr},
        "pr_curve_data": {"precision": precision, "recall": recall},
        "true_labels": metrics["labels"],
        "soft_predictions": metrics["soft_preds"],
        "soft_probabilities": metrics["soft_probs"],
        "hard_predictions": metrics["hard_preds"],
    }
    results_path = os.path.join(args.out_dir, f"{ab}_seed{seed}_ensemble_test_results.json")
    with open(results_path, "w") as f:
        json.dump(results_to_save, f, indent=4, cls=NumpyEncoder)
    print(f"  seed {seed}: saved ensemble results -> {results_path}")

    return {
        "seed": seed,
        "f1": metrics["soft_f1"],
        "accuracy": metrics["soft_acc"],
        "auc_roc": roc_auc,
        "auc_pr": pr_auc,
        "hard_f1": metrics["hard_f1"],
        "hard_acc": metrics["hard_acc"],
    }


# =========================================================================
# MAIN
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train PanEx-GNN (CAM model) with K-fold ensembles across multiple seeds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--graphs_dir", required=True, help="Directory with per-sample graphml folders")
    parser.add_argument("--tfidf_json", required=True, help="JSON of k-mer feature vectors {node: vec} (data.x)")
    parser.add_argument("--node2vec_json", required=True, help="JSON of node2vec vectors {node: vec} (data.pos)")
    parser.add_argument("--labels_csv", required=True, help="CSV mapping sample_id -> phenotype")
    parser.add_argument("--label_col", default="AMP", help="Phenotype column in labels_csv (also names outputs)")
    parser.add_argument("--train_list", required=True, help="TXT of train sample IDs (one per line)")
    parser.add_argument("--test_list", required=True, help="TXT of test sample IDs (one per line)")
    parser.add_argument("--out_dir", required=True, help="Output directory")

    # Multi-seed
    parser.add_argument("--seeds", default="42,100,2023,777,999",
                        help="Comma-separated random seeds; one full K-fold ensemble is trained per seed")

    # Model / training hyperparameters (defaults follow the notebook)
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--anneal_epochs", type=int, default=50, help="Epochs to anneal keep-ratio over")
    parser.add_argument("--start_ratio", type=float, default=1.0, help="Initial target keep-ratio")
    parser.add_argument("--target_ratio", type=float, default=0.1, help="Final target keep-ratio")
    parser.add_argument("--sparsity_lambda", type=float, default=0.1, help="Weight of the sparsity penalty")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Device: {device}")

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip() != ""]

    # ---- Load features and labels ----
    print("[*] Loading features and labels...")
    with open(args.tfidf_json) as f:
        tfidf_dict = json.load(f)
    with open(args.node2vec_json) as f:
        node2vec_dict = json.load(f)

    labels_df = pd.read_csv(args.labels_csv)
    if args.label_col not in labels_df.columns:
        raise ValueError(
            f"Label column '{args.label_col}' not found in {args.labels_csv}. "
            f"Available columns: {list(labels_df.columns)}"
        )
    label_map = {}
    for _, row in labels_df.iterrows():
        val = str(row[args.label_col]).strip().lower()
        if val in ("r", "resistant", "1"):
            label_map[str(row["sample_id"])] = 1
        elif val in ("s", "susceptible", "0"):
            label_map[str(row["sample_id"])] = 0
        # other/missing values are skipped

    with open(args.train_list) as f:
        train_ids = [line.strip() for line in f if line.strip()]
    with open(args.test_list) as f:
        test_ids = [line.strip() for line in f if line.strip()]

    # ---- Build datasets ----
    print("[*] Building datasets...")
    dataset_train, dataset_test = [], []
    for sid in train_ids:
        if sid in label_map:
            d = load_graph_data(sid, args.graphs_dir, tfidf_dict, node2vec_dict, label_map[sid])
            if d is not None:
                dataset_train.append(d)
    for sid in test_ids:
        if sid in label_map:
            d = load_graph_data(sid, args.graphs_dir, tfidf_dict, node2vec_dict, label_map[sid])
            if d is not None:
                dataset_test.append(d)

    print(f"    -> Train: {len(dataset_train)} | Test: {len(dataset_test)}")
    if not dataset_train or not dataset_test:
        print("[!] Not enough data loaded (check graphs_dir / feature JSONs / label column). Exiting.")
        return

    in_dim = dataset_train[0].x.shape[1]
    pos_dim = dataset_train[0].pos.shape[1]
    train_labels = [d.y.item() for d in dataset_train]
    print(f"    -> in_dim={in_dim}, pos_dim={pos_dim} | train class balance: "
          f"{np.bincount(train_labels).tolist()}")

    # ---- Multi-seed training ----
    per_seed = []
    for seed in seeds:
        res = run_one_seed(seed, dataset_train, dataset_test, train_labels, in_dim, pos_dim, args, device)
        if res is not None:
            per_seed.append(res)

    if not per_seed:
        print("[!] No seed produced results. Exiting.")
        return

    # ---- Aggregate mean/std across seeds ----
    metric_keys = ["f1", "accuracy", "auc_roc", "auc_pr", "hard_f1", "hard_acc"]
    pretty = {"f1": "F1-score", "accuracy": "Accuracy", "auc_roc": "AUC-ROC", "auc_pr": "AUC-PR",
              "hard_f1": "F1-score (hard)", "hard_acc": "Accuracy (hard)"}
    mean_std = {}
    for k in metric_keys:
        vals = np.array([r[k] for r in per_seed], dtype=float)
        vals = vals[~np.isnan(vals)]  # ignore seeds where a metric was undefined
        if vals.size:
            mean_std[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": int(vals.size)}
        else:
            mean_std[k] = {"mean": float("nan"), "std": float("nan"), "n": 0}

    print(f"\n{'='*36}\nFINAL RESULTS ACROSS {len(per_seed)} SEEDS (mean ± std)\n{'='*36}")
    for k in ["f1", "accuracy", "auc_roc", "auc_pr"]:
        print(f"  {pretty[k]:<10s}: {mean_std[k]['mean']:.4f} ± {mean_std[k]['std']:.4f}")

    summary = {
        "antibiotic": args.label_col,
        "seeds": seeds,
        "n_train": len(dataset_train),
        "n_test": len(dataset_test),
        "in_dim": in_dim,
        "pos_dim": pos_dim,
        "per_seed": per_seed,
        "mean": {k: mean_std[k]["mean"] for k in metric_keys},
        "std": {k: mean_std[k]["std"] for k in metric_keys},
    }
    summary_path = os.path.join(args.out_dir, f"{args.label_col}_multiseed_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4, cls=NumpyEncoder)
    print(f"\n[*] Saved cross-seed summary -> {summary_path}")


if __name__ == "__main__":
    main()
