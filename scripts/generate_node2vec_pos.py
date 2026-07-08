import argparse
import os
import json
import networkx as nx
import torch
from torch_geometric.nn import Node2Vec

def run_node2vec(graphml_file, embedding_dim, walk_length, context_size, walks_per_node, batch_size, epochs, lr):
    """
    Reads a GraphML file, trains a Node2Vec model, and returns the node embeddings.
    
    Args:
        graphml_file (str): Path to the input GraphML file.
        embedding_dim (int): Dimensionality of the node embeddings.
        walk_length (int): Length of each random walk.
        context_size (int): Context window size for skip-gram.
        walks_per_node (int): Number of random walks to start at each node.
        batch_size (int): Batch size for the data loader.
        epochs (int): Number of training epochs.
        lr (float): Learning rate for the SparseAdam optimizer.
        
    Returns:
        dict: A dictionary mapping node IDs to their embedding vectors (as lists).
    """
    print(f"[*] Loading graph from {graphml_file}...")
    try:
        # Load the graph using NetworkX
        G = nx.read_graphml(graphml_file)
        print(f"    -> Graph loaded successfully: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    except Exception as e:
        print(f"[!] Error loading GraphML file: {e}")
        return None

    # Map node string IDs to integer indices for PyTorch Geometric
    node_list = list(G.nodes())
    node_to_idx = {node: i for i, node in enumerate(node_list)}

    # Extract directed edges and convert them to the edge_index format
    edges = list(G.edges())
    edge_index = torch.tensor([[node_to_idx[u], node_to_idx[v]] for u, v in edges], dtype=torch.long).t().contiguous()

    # Check for available hardware (CUDA or CPU)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[*] Initializing Node2Vec model on {device.upper()}...")

    # Initialize the Node2Vec model
    model = Node2Vec(
        edge_index,
        embedding_dim=embedding_dim,
        walk_length=walk_length,
        context_size=context_size,
        walks_per_node=walks_per_node,
        num_nodes=len(node_list),
        sparse=True
    ).to(device)

    # Initialize data loader and optimizer
    # num_workers can be increased if running on a machine with multiple CPU cores
    loader = model.loader(batch_size=batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=lr)

    # Training loop
    print("[*] Starting training...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Calculate average loss for the epoch
        avg_loss = total_loss / len(loader)
        print(f"    -> Epoch {epoch+1:03d}/{epochs:03d}, Loss: {avg_loss:.4f}")

    # Extract embeddings
    print("[*] Extracting embeddings...")
    model.eval()
    with torch.no_grad():
        # Move embeddings back to CPU for serialization
        embeddings = model.embedding.weight.cpu()

    # Re-map the embeddings to the original node string IDs and convert tensors to lists
    gene2vec = {node: embeddings[i].tolist() for i, node in enumerate(node_list)}
    
    return gene2vec


def main():
    # Set up command-line arguments parsing
    parser = argparse.ArgumentParser(description="Generate Node2Vec embeddings from a Pan-genome GraphML file.")
    
    # Required arguments
    parser.add_argument("--graph", required=True, help="Path to the input GraphML file (e.g., merged_graph_with_counts.graphml)")
    parser.add_argument("--output", required=True, help="Path to the output JSON file to save embeddings")
    
    # Node2Vec Hyperparameters
    parser.add_argument("--dim", type=int, default=64, help="Embedding dimension (default: 64)")
    parser.add_argument("--walk_length", type=int, default=10, help="Walk length (default: 10)")
    parser.add_argument("--context_size", type=int, default=10, help="Context size (default: 10)")
    parser.add_argument("--walks_per_node", type=int, default=10, help="Walks per node (default: 10)")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for data loader (default: 256)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs (default: 5)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate (default: 0.01)")

    args = parser.parse_args()

    # Ensure the output directory exists
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Run the Node2Vec pipeline
    gene2vec = run_node2vec(
        graphml_file=args.graph,
        embedding_dim=args.dim,
        walk_length=args.walk_length,
        context_size=args.context_size,
        walks_per_node=args.walks_per_node,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr
    )

    # Save to JSON
    if gene2vec is not None:
        print(f"[*] Saving embeddings to {args.output}...")
        try:
            with open(args.output, 'w') as f:
                json.dump(gene2vec, f)
            print("[*] Completed successfully!")
        except Exception as e:
            print(f"[!] Error saving JSON file: {e}")

if __name__ == "__main__":
    main()