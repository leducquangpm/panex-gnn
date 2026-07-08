import argparse
import os
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

def get_kmers(sequence, k):
    """
    Extract k-mers (of size k) sliding along the sequence.
    Return a string containing the k-mers separated by spaces.
    """
    sequence = sequence.upper() # Ensure the sequence is in uppercase (A, C, G, T)
    if len(sequence) < k:
        return sequence # Return the sequence itself if it's shorter than k
        
    kmers = [sequence[i:i+k] for i in range(len(sequence) - k + 1)]
    return " ".join(kmers)

def numpy_serializer(obj):
    """
    Helper function to convert numpy arrays to lists 
    so they can be serialized into JSON format.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

def main():
    # 1. Set up input parameters (Command line arguments)
    parser = argparse.ArgumentParser(description="Generate K-mer based TF-IDF vectors for sequences.")
    parser.add_argument("--sequences", required=True, help="Path to the JSON file containing the sequence dictionary (e.g., merged_data.json)")
    parser.add_argument("--kmer", type=int, default=6, help="K-mer size (default: 6)")
    parser.add_argument("--outdir", required=True, help="Output directory for the JSON file")
    
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 2. Load data
    print(f"[*] Loading sequence dictionary from: {args.sequences}")
    try:
        with open(args.sequences, 'r') as f:
            sequence_dict = json.load(f)
        print(f"    -> Loaded {len(sequence_dict)} sequences.")
    except Exception as e:
        print(f"[!] Error reading JSON file: {e}")
        return

    # 3. Extract k-mers for each sequence
    print(f"[*] Generating {args.kmer}-mers for sequences...")
    node_ids = []
    corpus = [] # Contains k-mer strings for TF-IDF
    missing_seqs = 0

    # Iterate directly through the dictionary keys and values
    for node_id, seq in sequence_dict.items():
        if seq:
            kmers_string = get_kmers(seq, args.kmer)
            corpus.append(kmers_string)
            node_ids.append(node_id)
        else:
            missing_seqs += 1
            # If sequence is somehow empty, leave blank to maintain index order
            corpus.append("") 
            node_ids.append(node_id)

    if missing_seqs > 0:
        print(f"[!] Warning: Empty sequences found for {missing_seqs} items.")

    # 4. Train the TF-IDF model
    print("[*] Calculating TF-IDF matrix...")
    # Use default token_pattern for words; letters A, C, G, T are all valid
    vectorizer = TfidfVectorizer(analyzer='word', token_pattern=r"(?u)\b\w+\b")
    
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
        print(f"    -> TF-IDF matrix shape: {tfidf_matrix.shape} (nodes x unique k-mers)")
    except ValueError as e:
        print(f"[!] Error calculating TF-IDF (corpus might be empty): {e}")
        return

    # Convert sklearn sparse matrix to a dense numpy array
    tfidf_dense = tfidf_matrix.toarray()

    # 5. Map vectors back to each node
    print("[*] Packaging vectors for each node...")
    node_kmer_vectors = {}
    for idx, node_id in enumerate(node_ids):
        # Save vector as a numpy array (will be handled by the serializer when saving to JSON)
        node_kmer_vectors[node_id] = tfidf_dense[idx]

    # 6. Save results to a JSON file
    output_filename = f"node_kmer{args.kmer}_tfidf_vectors.json"
    output_filepath = os.path.join(args.outdir, output_filename)
    
    print(f"[*] Saving K-mer vectors to file: {output_filepath}")
    try:
        with open(output_filepath, 'w') as f:
            json.dump(node_kmer_vectors, f, default=numpy_serializer)
        print("[*] Completed successfully!")
    except Exception as e:
        print(f"[!] Error saving JSON file: {e}")

if __name__ == "__main__":
    main()