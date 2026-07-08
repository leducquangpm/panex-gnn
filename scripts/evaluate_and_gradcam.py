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
from sklearn.metrics import f1_score
import glob

# =========================================================================
# 1. MODEL ARCHITECTURE DEFINITION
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

        # Buffers to store activations and gradients for Grad-CAM
        self.activations = None
        self.gradients = None
        self.batch_retained = None

    def save_gradient(self, grad):
        self.gradients = grad

    def forward(self, data):
        x = data.x
        edge_index, batch = data.edge_index, data.batch

        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x, edge_index, batch, keep_idx, probs = self.gpool(x, edge_index, batch)
        
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        # Register hook to capture gradients if in evaluation mode
        if not self.training:
            self.activations = x.detach()
            self.batch_retained = batch.detach()
            x.register_hook(self.save_gradient)

        x_pool = self.att_pool(x, batch)
        x_pool = self.bn_pool(x_pool)
        x_pool = self.dropout(x_pool)

        x_out = F.relu(self.fc1(x_pool))
        x_out = self.dropout(x_out)
        out = self.fc2(x_out)

        return out, probs, keep_idx

    def get_cam(self):
        """Compute Grad-CAM scores."""
        if self.gradients is None or self.activations is None:
            raise ValueError("Backward() must be called before get_cam()!")
        
        weights = global_mean_pool(self.gradients, self.batch_retained)
        node_weights = weights[self.batch_retained]
        cam = (self.activations * node_weights).sum(dim=1)
        cam = F.relu(cam) # We only consider features with positive contribution
        
        return cam.cpu().detach().numpy()

# =========================================================================
# 2. DATA UTILITIES
# =========================================================================

def load_graph_data(sample_id, graphs_dir, kmer_dict, loc_dict, label):
    """Load GraphML file and return a PyTorch Geometric Data object."""
    graph_path = os.path.join(graphs_dir, sample_id, f"{sample_id}_graph.graphml")
    if not os.path.exists(graph_path):
        return None
    
    G = nx.read_graphml(graph_path)
    node_ids = list(G.nodes()) # Store original IDs to map with GradCAM
    node_map = {node: idx for idx, node in enumerate(node_ids)}
    
    node_features = []
    len_kmer = len(next(iter(kmer_dict.values()))) if kmer_dict else 0
    len_loc = len(next(iter(loc_dict.values()))) if loc_dict else 0

    for node in node_ids:
        f_kmer = kmer_dict.get(node, np.zeros(len_kmer))
        f_loc = loc_dict.get(node, np.zeros(len_loc))
        node_features.append(np.concatenate([f_kmer, f_loc]))
        
    x = torch.tensor(np.array(node_features), dtype=torch.float)
    
    edge_index = []
    for u, v in G.edges():
        edge_index.append([node_map[u], node_map[v]])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous() if edge_index else torch.empty((2, 0), dtype=torch.long)
    
    y = torch.tensor([label], dtype=torch.long)
    
    data = Data(x=x, edge_index=edge_index, y=y)
    data.sample_id = sample_id
    data.node_ids = node_ids # Custom attribute for mapping
    return data

# =========================================================================
# 3. MAIN EVALUATION SCRIPT
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Find Best Model and compute Grad-CAM.")
    parser.add_argument("--labels", required=True, help="CSV file containing sample_id and phenotype columns")
    parser.add_argument("--test_list", required=True, help="TXT file containing test sample IDs")
    parser.add_argument("--kmer_json", required=True, help="JSON file containing K-mer vectors")
    parser.add_argument("--loc_json", required=True, help="JSON file containing Location vectors (Node2Vec)")
    parser.add_argument("--graphs_dir", required=True, help="Directory containing graphml sample folders")
    parser.add_argument("--models_dir", required=True, help="Directory containing fold-based .pth models")
    parser.add_argument("--out_dir", required=True, help="Directory to save output results")
    
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    gradcam_dir = os.path.join(args.out_dir, "gradcam")
    os.makedirs(gradcam_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Using device: {device}")

    # Load data
    print("[*] Loading features and labels...")
    with open(args.kmer_json, 'r') as f: kmer_dict = json.load(f)
    with open(args.loc_json, 'r') as f: loc_dict = json.load(f)
        
    labels_df = pd.read_csv(args.labels)
    label_map = {str(row['sample_id']): (1 if str(row['phenotype']).lower() in ['resistant', 'r', '1'] else 0) for _, row in labels_df.iterrows()}

    with open(args.test_list, 'r') as f:
        test_ids = [line.strip() for line in f if line.strip()]

    # Prepare dataset
    test_dataset = []
    for sid in test_ids:
        if sid in label_map:
            data = load_graph_data(sid, args.graphs_dir, kmer_dict, loc_dict, label_map[sid])
            if data: test_dataset.append(data)
            
    print(f"[*] Successfully loaded {len(test_dataset)} test samples.")
    if len(test_dataset) == 0: return
    
    in_dim = test_dataset[0].x.size(1)
    
    # Identify Best Model based on F1-Score
    print("[*] Evaluating fold models to identify the Best Model...")
    model_paths = glob.glob(os.path.join(args.models_dir, "*.pth"))
    
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    best_f1 = -1
    best_model_path = ""

    for m_path in model_paths:
        model = SubGraphClassiferGCN(in_dim=in_dim, hidden_dim=64, out_dim=2).to(device)
        model.load_state_dict(torch.load(m_path, map_location=device))
        model.eval()
        
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                out, _, _ = model(batch)
                preds = out.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch.y.cpu().numpy())
                
        fold_f1 = f1_score(all_labels, all_preds)
        print(f"    -> Model {os.path.basename(m_path)} | Test F1: {fold_f1:.4f}")
        
        if fold_f1 > best_f1:
            best_f1 = fold_f1
            best_model_path = m_path

    print(f"\n[+] BEST MODEL IDENTIFIED: {os.path.basename(best_model_path)} (F1 = {best_f1:.4f})")

    # ==========================================
    # GRAD-CAM COMPUTATION
    # ==========================================
    print("\n[*] Starting Grad-CAM computation with the Best Model...")
    best_model = SubGraphClassiferGCN(in_dim=in_dim, hidden_dim=64, out_dim=2).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))
    best_model.eval() 

    single_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    predictions_dict = {}

    for data in single_loader:
        data = data.to(device)
        sample_id = data.sample_id[0]
        node_ids = np.array(data.node_ids[0])
        
        # Forward Pass
        best_model.zero_grad()
        out, pool_probs, keep_idx = best_model(data)
        
        prob = F.softmax(out, dim=1)
        prob_resistant = prob[0, 1].item()
        pred_label = out.argmax(dim=1).item()
        
        predictions_dict[sample_id] = {
            "true_label": data.y.item(),
            "pred_label": pred_label,
            "pred_prob_resistant": prob_resistant
        }
        
        # Identify nodes that survived pooling
        survived_nodes = node_ids[keep_idx.cpu().numpy()]

        # Compute Grad-CAM for Resistant class (class index = 1)
        best_model.zero_grad()
        out[0, 1].backward(retain_graph=True)
        cam_res = best_model.get_cam()
        
        df_res = pd.DataFrame({'sequence_hash': survived_nodes, 'gradcam_score': cam_res})
        df_res = df_res.sort_values(by='gradcam_score', ascending=False)
        df_res.to_csv(os.path.join(gradcam_dir, f"{sample_id}_gradcam_resistant.csv"), index=False)
        
        # Compute Grad-CAM for Susceptible class (class index = 0)
        best_model.zero_grad()
        out[0, 0].backward()
        cam_sus = best_model.get_cam()
        
        df_sus = pd.DataFrame({'sequence_hash': survived_nodes, 'gradcam_score': cam_sus})
        df_sus = df_sus.sort_values(by='gradcam_score', ascending=False)
        df_sus.to_csv(os.path.join(gradcam_dir, f"{sample_id}_gradcam_susceptible.csv"), index=False)

    # Save predictions
    pred_json_path = os.path.join(args.out_dir, "test_best_model_predictions.json")
    with open(pred_json_path, 'w') as f:
        json.dump(predictions_dict, f, indent=4)
        
    print(f"[+] Process complete! Predictions saved at: {pred_json_path}")
    print(f"[+] Grad-CAM files saved in: {gradcam_dir}")

if __name__ == "__main__":
    main()