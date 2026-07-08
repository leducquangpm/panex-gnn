import argparse
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli
from torch_geometric.nn import GCNConv, BatchNorm, GlobalAttention, global_mean_pool
from torch.nn import Linear, Dropout
from torch_geometric.utils import subgraph
from torch_geometric.data import Data, DataLoader
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, auc, confusion_matrix
import copy

# =========================================================================
# MODEL DEFINITION
# =========================================================================

class HierarchicalRLPooling(nn.Module):
    def __init__(self, in_dim, min_keep_nodes=5):
        super().__init__()
        self.min_keep_nodes = min_keep_nodes
        self.policy_net = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Linear(in_dim // 2, 1)
        )

    def forward(self, x, edge_index, batch):
        logits = self.policy_net(x).squeeze(-1)
        probs = torch.sigmoid(logits)

        if self.training:
            m = Bernoulli(probs)
            actions = m.sample()
            mask = actions + probs - probs.detach()
        else:
            mask = (probs > 0.5).float()

        keep_idx = mask > 0.5
        force_mask = torch.zeros_like(keep_idx, dtype=torch.bool)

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
        ste_ones = 1.0 + probs - probs.detach()
        mask = torch.where(force_mask, ste_ones, mask)

        x_masked = x * mask.unsqueeze(-1)
        x_new = x_masked[keep_idx]
        batch_new = batch[keep_idx]

        edge_index_new, _ = subgraph(
            subset=keep_idx,
            edge_index=edge_index,
            relabel_nodes=True,
            num_nodes=x.size(0)
        )

        return x_new, edge_index_new, batch_new, keep_idx, probs


class SubGraphClassiferGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout_p=0.3):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.bn1 = BatchNorm(hidden_dim)
        
        self.gpool = HierarchicalRLPooling(in_dim=hidden_dim)
        
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2 = BatchNorm(hidden_dim)
        
        self.att_pool = GlobalAttention(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)))
        self.bn_pool = BatchNorm(hidden_dim)
        
        self.fc1 = Linear(hidden_dim, hidden_dim)
        self.dropout = Dropout(dropout_p)
        self.fc2 = Linear(hidden_dim, out_dim)

    def forward(self, data):
        x = data.x
        edge_index, batch = data.edge_index, data.batch

        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x, edge_index, batch, keep_idx, pool_probs = self.gpool(x, edge_index, batch)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        
        x_pool = self.att_pool(x, batch)
        x_pool = self.bn_pool(x_pool)
        x_pool = self.dropout(x_pool)
        
        x_out = F.relu(self.fc1(x_pool))
        x_out = self.dropout(x_out)
        out = self.fc2(x_out)

        return out, pool_probs, keep_idx

# =========================================================================
# DATA LOADING UTILITIES
# =========================================================================

def load_graph_data(sample_id, graphs_dir, tfidf_dict, node2vec_dict, label):
    """Loads a single graphml file and maps its features."""
    graph_path = os.path.join(graphs_dir, sample_id, f"{sample_id}_graph.graphml")
    if not os.path.exists(graph_path):
        return None
    
    G = nx.read_graphml(graph_path)
    
    node_features = []
    node_map = {}
    
    for idx, node in enumerate(G.nodes()):
        node_map[node] = idx
        # Combine TF-IDF and Node2Vec embeddings
        f_tfidf = tfidf_dict.get(node, np.zeros(len(next(iter(tfidf_dict.values())))))
        f_n2v = node2vec_dict.get(node, np.zeros(len(next(iter(node2vec_dict.values())))))
        node_features.append(np.concatenate([f_tfidf, f_n2v]))
        
    x = torch.tensor(np.array(node_features), dtype=torch.float)
    
    edge_index = []
    for u, v in G.edges():
        edge_index.append([node_map[u], node_map[v]])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous() if edge_index else torch.empty((2, 0), dtype=torch.long)
    
    y = torch.tensor([label], dtype=torch.long)
    
    data = Data(x=x, edge_index=edge_index, y=y)
    data.sample_id = sample_id
    return data

# =========================================================================
# MAIN TRAINING PIPELINE
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Train PanEx-GNN with K-Fold Ensemble on Train Set and Evaluate on Test Set.")
    parser.add_argument("--graphs_dir", required=True, help="Directory containing sample folders with graphml files")
    parser.add_argument("--tfidf_json", required=True, help="JSON file containing K-mer TF-IDF vectors")
    parser.add_argument("--node2vec_json", required=True, help="JSON file containing Node2Vec embeddings")
    parser.add_argument("--labels_csv", required=True, help="CSV file mapping sample ID to phenotype (ast_labels.csv)")
    parser.add_argument("--train_list", required=True, help="TXT file containing train sample IDs (one per line)")
    parser.add_argument("--test_list", required=True, help="TXT file containing test sample IDs (one per line)")
    parser.add_argument("--out_dir", required=True, help="Output directory for best models and results")
    
    # Model Hyperparams
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--k_folds", type=int, default=5)
    
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"[*] Device: {device}")
    
    # 1. Load Features and Labels
    print("[*] Loading features and labels...")
    with open(args.tfidf_json, 'r') as f:
        tfidf_dict = json.load(f)
    with open(args.node2vec_json, 'r') as f:
        node2vec_dict = json.load(f)
        
    labels_df = pd.read_csv(args.labels_csv)
    # Assuming columns are 'sample_id' and 'phenotype' (Resistant/Susceptible)
    label_map = {row['sample_id']: (1 if str(row['phenotype']).lower() in ['resistant', 'r', '1'] else 0) for _, row in labels_df.iterrows()}

    with open(args.train_list, 'r') as f:
        train_ids = [line.strip() for line in f if line.strip()]
    with open(args.test_list, 'r') as f:
        test_ids = [line.strip() for line in f if line.strip()]

    # 2. Prepare Data Objects
    print("[*] Building PyTorch Geometric Datasets...")
    train_dataset = []
    test_dataset = []
    
    for sid in train_ids:
        if sid in label_map:
            data = load_graph_data(sid, args.graphs_dir, tfidf_dict, node2vec_dict, label_map[sid])
            if data: train_dataset.append(data)
            
    for sid in test_ids:
        if sid in label_map:
            data = load_graph_data(sid, args.graphs_dir, tfidf_dict, node2vec_dict, label_map[sid])
            if data: test_dataset.append(data)

    print(f"    -> Train samples: {len(train_dataset)}")
    print(f"    -> Test samples: {len(test_dataset)}")
    
    in_dim = train_dataset[0].x.size(1)
    print(f"    -> Node Feature Dimension: {in_dim}")

    # 3. K-Fold Cross Validation on Train Set
    kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=42)
    ensemble_models = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_dataset)):
        print(f"\n================ FOLD {fold+1}/{args.k_folds} ================")
        
        fold_train_data = [train_dataset[i] for i in train_idx]
        fold_val_data = [train_dataset[i] for i in val_idx]
        
        train_loader = DataLoader(fold_train_data, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(fold_val_data, batch_size=args.batch_size, shuffle=False)
        
        model = SubGraphClassiferGCN(in_dim=in_dim, hidden_dim=64, out_dim=2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        criterion_cls = nn.CrossEntropyLoss()
        
        best_val_pr_auc = 0
        best_model_weights = copy.deepcopy(model.state_dict())
        patience_counter = 0
        patience_limit = 20
        
        for epoch in range(args.epochs):
            model.train()
            train_loss = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out, pool_probs, keep_idx = model(batch)
                
                loss_cls = criterion_cls(out, batch.y)
                # Sparsity penalty (optional, kept from your architecture)
                loss_sparsity = torch.mean(pool_probs)
                loss = loss_cls + 0.1 * loss_sparsity
                
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            # Validation
            model.eval()
            val_probs, val_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out, _, _ = model(batch)
                    probs = F.softmax(out, dim=1)[:, 1].cpu().numpy()
                    val_probs.extend(probs)
                    val_labels.extend(batch.y.cpu().numpy())
            
            val_pr_auc = average_precision_score(val_labels, val_probs)
            
            if val_pr_auc > best_val_pr_auc:
                best_val_pr_auc = val_pr_auc
                best_model_weights = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= patience_limit:
                print(f"    -> Early stopping at epoch {epoch+1}")
                break
                
        print(f"    -> Best Val PR-AUC: {best_val_pr_auc:.4f}")
        
        # Save best model for this fold
        model.load_state_dict(best_model_weights)
        fold_model_path = os.path.join(args.out_dir, f"best_model_fold_{fold+1}.pth")
        torch.save(model.state_dict(), fold_model_path)
        ensemble_models.append(model)
        
    # 4. Ensemble Evaluation on Test Set
    print("\n================ ENSEMBLE EVALUATION ON TEST SET ================")
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Set all models to eval
    for m in ensemble_models:
        m.eval()
        
    test_results_dict = {}
    test_soft_probs = []
    test_true_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            batch_probs_all_models = []
            
            for m in ensemble_models:
                out, _, _ = m(batch)
                probs = F.softmax(out, dim=1)
                batch_probs_all_models.append(probs.unsqueeze(0))
                
            # Soft Voting: Average probabilities across all K models
            stacked_probs = torch.cat(batch_probs_all_models, dim=0)
            avg_probs = torch.mean(stacked_probs, dim=0)
            
            # Extract probability of class 1 (Resistant)
            class_1_probs = avg_probs[:, 1].cpu().numpy()
            true_labels = batch.y.cpu().numpy()
            
            test_soft_probs.extend(class_1_probs)
            test_true_labels.extend(true_labels)
            
            # Map back to sample IDs for JSON output
            for i, sid in enumerate(batch.sample_id):
                test_results_dict[sid] = {
                    "true_label": int(true_labels[i]),
                    "pred_prob_resistant": float(class_1_probs[i]),
                    "pred_label": 1 if class_1_probs[i] > 0.5 else 0
                }
                
    # Calculate Final Metrics
    test_preds = (np.array(test_soft_probs) > 0.5).astype(int)
    f1 = f1_score(test_true_labels, test_preds)
    acc = accuracy_score(test_true_labels, test_preds)
    roc_auc = roc_auc_score(test_true_labels, test_soft_probs)
    pr_auc = average_precision_score(test_true_labels, test_soft_probs)
    
    # Save Metrics to TXT
    metrics_path = os.path.join(args.out_dir, "test_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("=== PanEx-GNN Ensemble Test Results ===\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        f.write(f"ROC-AUC:  {roc_auc:.4f}\n")
        f.write(f"PR-AUC:   {pr_auc:.4f}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(confusion_matrix(test_true_labels, test_preds)))
    print(f"[*] Saved test metrics to {metrics_path}")

    # Save Predictions to JSON
    json_path = os.path.join(args.out_dir, "test_predictions.json")
    with open(json_path, "w") as f:
        json.dump(test_results_dict, f, indent=4)
    print(f"[*] Saved test probabilities to {json_path}")
    
    # 5. Plot ROC and PR Curves
    # ROC Curve
    fpr, tpr, _ = roc_curve(test_true_labels, test_soft_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(args.out_dir, "ROC_Curve.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    # PR Curve
    precision, recall, _ = precision_recall_curve(test_true_labels, test_soft_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AP = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.savefig(os.path.join(args.out_dir, "PR_Curve.png"), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("[*] Saved ROC and PR curve images. Pipeline Complete!")

if __name__ == "__main__":
    main()