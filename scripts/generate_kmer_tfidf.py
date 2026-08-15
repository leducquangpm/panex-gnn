#!/usr/bin/env python3
"""
Node feature generation for PanEx-GNN pangenome graphs.

Port of GenerateVectorForSequencesLongK_filtered.ipynb into a CLI script:
  - k = 12 nucleotide k-mers (was 6), EXACT 2-bit canonical encoding
    (4**12 == 2**24 -> no hashing, no collisions)
  - proteins encoded as amino-acid k-mers (k_aa = 4, 20**4 == 160_000)
  - document-frequency pruning (--min_df / --max_df) drops k-mers that are too
    rare to generalise or too common to discriminate
  - TF-IDF weighting + L2 normalisation, fully sparse (never densifies n_features)
  - SparseRandomProjection to a fixed --n_components width (Count-Sketch regime),
    which is what the GNN consumes as node features
  - 2 streaming passes, peak RAM ~300 MB regardless of corpus size

Outputs (into --outdir):
  - node_kmer{K}_srp{n_components}.npy .......... memory-mapped (n_nodes, n_components) float32
  - node_kmer{K}_srp{n_components}_tfidf_vectors.json  {node_id: [floats]}  <- train_panex_gnn.py --tfidf_json
  - vectorizer.joblib .......................... IDF + projection + remap, to embed new isolates identically

Usage:
    python generate_kmer_tfidf.py --sequences ../out/preprocess/merged_data.json --outdir ../out/preprocess
    python generate_kmer_tfidf.py --sequences merged_data.json --outdir ./out --min_df 5 --n_components 256

Diagnostic (before raising --min_df on real data):
    python generate_kmer_tfidf.py --sequences merged_data.json --outdir ./out \
        --check_genes known_amr_nodes.txt
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from sklearn.random_projection import SparseRandomProjection

# ----------------------------------------------------------------------------
# Fixed k-mer geometry (see module docstring). k=12 makes the DNA feature space
# exactly 2**24, so every k-mer maps to a distinct column with no hashing.
# ----------------------------------------------------------------------------

K = 12                      # nucleotide k-mer size. 4**12 == 2**24 -> exact, no hashing
K_AA = 4                    # amino-acid k-mer size for protein nodes. 20**4 == 160_000

# Defaults for the tunable parameters (overridable on the command line).
DEFAULT_N_COMPONENTS = 256  # must match data.x width expected by the GNN
DEFAULT_BATCH_SIZE = 2048
DEFAULT_MIN_DF = 5          # document-frequency floor (see --min_df help)
DEFAULT_MAX_DF_FRAC = 0.99  # drop k-mers present in > this fraction of nodes
DEFAULT_SEED = 0

N_FEAT_DNA = 4 ** K                 # 16_777_216
N_FEAT_AA = 20 ** K_AA              # 160_000
N_FEAT = N_FEAT_DNA + N_FEAT_AA     # single unified feature space, both blocks exact

_DNA_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    _DNA_LUT[_b] = _i
    _DNA_LUT[_b + 32] = _i          # lowercase

_AA_ALPHABET = b"ACDEFGHIKLMNPQRSTVWY"
_AA_LUT = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(_AA_ALPHABET):
    _AA_LUT[_b] = _i
    _AA_LUT[_b + 32] = _i

_ACGTN = set("ACGTNacgtn")
_AASET = set(_AA_ALPHABET.decode()) | set(_AA_ALPHABET.decode().lower()) | set("XBZJUO*-")


# ----------------------------------------------------------------------------
# Sequence typing
# ----------------------------------------------------------------------------

def classify_sequence(seq: str, sample: int = 400) -> str:
    """Return 'dna', 'protein' or 'unknown'.

    Robust replacement for a naive >20% rule, which misfires on DNA containing
    IUPAC ambiguity codes (R, Y, K, M, S, W, H, D, V, N are all simultaneously
    valid amino-acid letters).
    """
    if not seq:
        return "unknown"
    probe = seq[:sample]
    n = len(probe)
    dna_frac = sum(c in _ACGTN for c in probe) / n
    if dna_frac >= 0.90:
        return "dna"
    aa_frac = sum(c in _AASET for c in probe) / n
    if aa_frac >= 0.90:
        return "protein"
    return "unknown"


# ----------------------------------------------------------------------------
# Exact k-mer encoders (vectorised, no Python string slicing)
# ----------------------------------------------------------------------------

def dna_canonical_kmers(seq: str, k: int = K) -> np.ndarray:
    """Canonical 2-bit codes for every valid k-mer window.

    Canonical = min(forward, reverse-complement), so a gene annotated on either
    strand produces the same profile. Windows containing N or any non-ACGT
    character are dropped rather than silently concatenated across the gap.
    """
    codes = _DNA_LUT[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    n = codes.size - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.int64)

    c = codes.astype(np.int64)
    fwd = np.zeros(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for j in range(k):
        fwd = fwd * 4 + c[j:j + n]
        rev = rev * 4 + (3 - c[k - 1 - j:k - 1 - j + n])

    # Drop any window overlapping an invalid base, using a rolling invalid count
    bad = (codes == 255).astype(np.int32)
    if bad.any():
        cs = np.concatenate(([0], np.cumsum(bad)))
        keep = (cs[k:] - cs[:-k]) == 0
        fwd, rev = fwd[keep], rev[keep]
        if fwd.size == 0:
            return np.empty(0, dtype=np.int64)

    return np.minimum(fwd, rev)


def protein_kmers(seq: str, k: int = K_AA) -> np.ndarray:
    """Exact base-20 codes for amino-acid k-mers, offset into the AA block."""
    codes = _AA_LUT[np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)]
    n = codes.size - k + 1
    if n <= 0:
        return np.empty(0, dtype=np.int64)

    c = codes.astype(np.int64)
    idx = np.zeros(n, dtype=np.int64)
    for j in range(k):
        idx = idx * 20 + np.where(c[j:j + n] == 255, 0, c[j:j + n])

    bad = (codes == 255).astype(np.int32)
    if bad.any():
        cs = np.concatenate(([0], np.cumsum(bad)))
        idx = idx[(cs[k:] - cs[:-k]) == 0]

    return idx + N_FEAT_DNA


def encode(seq: str) -> np.ndarray:
    kind = classify_sequence(seq)
    if kind == "protein":
        return protein_kmers(seq)
    return dna_canonical_kmers(seq)


def batch_to_csr(seqs: list[str]) -> sp.csr_matrix:
    """Build one CSR row per sequence. nnz per row <= len(seq) - k + 1."""
    indptr = np.zeros(len(seqs) + 1, dtype=np.int64)
    idx_parts, val_parts = [], []
    for i, s in enumerate(seqs):
        codes = encode(s)
        if codes.size:
            uniq, cnt = np.unique(codes, return_counts=True)   # already sorted -> valid CSR row
        else:
            uniq = np.empty(0, dtype=np.int64)
            cnt = np.empty(0, dtype=np.int64)
        idx_parts.append(uniq)
        val_parts.append(cnt.astype(np.float32))
        indptr[i + 1] = indptr[i] + uniq.size

    indices = np.concatenate(idx_parts) if idx_parts else np.empty(0, dtype=np.int64)
    data = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(seqs), N_FEAT), dtype=np.float32)


def remap_csr(X: sp.csr_matrix, remap: np.ndarray, n_keep: int) -> sp.csr_matrix:
    """Drop pruned features and renumber survivors, staying sparse throughout.

    `remap` has length N_FEAT: a compact index for kept features, -1 for dropped.
    Because remap increases monotonically over kept features, indices remain
    sorted within each row, so the result is a valid CSR matrix.
    """
    new_idx = remap[X.indices]
    mask = new_idx >= 0
    # Indexing the cumulative kept-count by the old indptr yields the new
    # indptr directly, and handles empty rows correctly (np.add.reduceat does not).
    cs = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    return sp.csr_matrix((X.data[mask], new_idx[mask].astype(np.int64), cs[X.indptr]),
                         shape=(X.shape[0], n_keep), dtype=np.float32)


# ----------------------------------------------------------------------------
# Streaming input
# ----------------------------------------------------------------------------

def iter_sequences(path: str, batch_size: int = DEFAULT_BATCH_SIZE):
    """Yield (ids, seqs) batches. Streams with ijson if available.

    json.load() on ~1.9M sequences holds ~2 GB of Python strings for the whole
    run; ijson keeps only the current batch. Install with `pip install ijson`
    for large corpora.
    """
    try:
        import ijson
        with open(path, "rb") as fh:
            ids, seqs = [], []
            for node_id, seq in ijson.kvitems(fh, ""):
                ids.append(node_id)
                seqs.append(seq if isinstance(seq, str) else "")
                if len(ids) >= batch_size:
                    yield ids, seqs
                    ids, seqs = [], []
            if ids:
                yield ids, seqs
    except ImportError:
        print("  [warn] ijson not installed (pip install ijson) - loading whole JSON into RAM")
        with open(path) as fh:
            data = json.load(fh)
        keys = list(data.keys())
        for i in range(0, len(keys), batch_size):
            chunk = keys[i:i + batch_size]
            yield chunk, [data[c] if isinstance(data[c], str) else "" for c in chunk]


def count_sequences(path: str, batch_size: int = DEFAULT_BATCH_SIZE) -> int:
    n = 0
    for ids, _ in iter_sequences(path, batch_size):
        n += len(ids)
    return n


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------

def build_embeddings(seq_path: str, outdir: str,
                     n_components: int = DEFAULT_N_COMPONENTS,
                     batch_size: int = DEFAULT_BATCH_SIZE,
                     min_df: int = DEFAULT_MIN_DF,
                     max_df_frac: float = DEFAULT_MAX_DF_FRAC,
                     seed: int = DEFAULT_SEED,
                     l2_output: bool = True,
                     emit_json: bool = True) -> str:
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()

    # ---- Pass 0: count rows so we can allocate the output memmap -----------
    print("Pass 0/2: counting sequences...")
    n_samples = count_sequences(seq_path, batch_size)
    print(f"  {n_samples:,} sequences")

    # ---- Pass 1: document frequency -> IDF ---------------------------------
    # Only RAM cost is one int32 array of length N_FEAT (~68 MB at k=12).
    print("Pass 1/2: document frequencies...")
    df = np.zeros(N_FEAT, dtype=np.int32)
    n_empty = 0
    kinds = {"dna": 0, "protein": 0, "unknown": 0}
    seen = 0
    for ids, seqs in iter_sequences(seq_path, batch_size):
        for s in seqs:
            kinds[classify_sequence(s)] += 1
        X = batch_to_csr(seqs)
        # X.indices is already unique within each row, so a flat add counts
        # each feature once per document -> exactly document frequency
        np.add.at(df, X.indices, 1)
        n_empty += int((np.diff(X.indptr) == 0).sum())
        seen += len(ids)
        if seen % (batch_size * 50) == 0:
            print(f"    {seen:,}/{n_samples:,}")
    print(f"  types: {kinds}   empty/too-short rows: {n_empty:,}")
    n_obs = int((df > 0).sum())
    n_single = int((df == 1).sum())
    print(f"  distinct features observed : {n_obs:,} / {N_FEAT:,}")
    print(f"  seen in exactly one node   : {n_single:,} ({n_single / max(n_obs, 1):.1%})")

    # ---- Document-frequency pruning ----------------------------------------
    hi = max(1, int(max_df_frac * n_samples))
    keep = np.where((df >= min_df) & (df <= hi))[0]
    n_keep = int(keep.size)
    if n_keep == 0:
        raise RuntimeError(
            f"min_df={min_df} pruned every feature ({n_obs:,} observed). "
            f"Lower --min_df (try 1 for small datasets)."
        )
    total_mass = float(df.sum())
    kept_mass = float(df[keep].sum()) / max(total_mass, 1.0)
    print(f"  pruning: min_df={min_df}, max_df={hi:,} ({max_df_frac:.0%} of nodes)")
    print(f"    kept {n_keep:,} / {n_obs:,} features ({n_keep / max(n_obs, 1):.1%}), "
          f"retaining {kept_mass:.1%} of token mass")
    print(f"    features colliding per output dim: "
          f"{n_obs / n_components:.0f} -> {n_keep / n_components:.0f}")

    # IDF uses the ORIGINAL corpus statistics, then is subset to the survivors:
    # pruning changes which features exist, not how informative a survivor is.
    idf = (np.log((n_samples + 1.0) / (df[keep] + 1.0)) + 1.0).astype(np.float32)
    remap = np.full(N_FEAT, -1, dtype=np.int32)
    remap[keep] = np.arange(n_keep, dtype=np.int32)
    del df, keep

    # ---- Build the projection ---------------------------------------------
    # SparseRandomProjection is data-independent: fit() only reads the shape,
    # so there is no fitting pass and no batch-order bias (unlike IncrementalPCA).
    #
    # density MUST be set explicitly. sklearn's default (1/sqrt(n_features)) is
    # calibrated for dense data. Our rows carry only ~1000 non-zeros out of 17M,
    # so density = 1/n_components gives each input feature ~1 non-zero across the
    # outputs (a Count-Sketch), the right regime for ultra-sparse input.
    density = 1.0 / n_components
    print(f"Building SparseRandomProjection (density={density:.3e})...")
    srp = SparseRandomProjection(n_components=n_components,
                                 density=density,
                                 dense_output=True,
                                 random_state=seed)
    srp.fit(sp.csr_matrix((1, n_keep), dtype=np.float32))
    print(f"  components: {srp.components_.shape}, "
          f"nnz={srp.components_.nnz:,} ({srp.components_.data.nbytes / 1e6:.0f} MB), "
          f"density={srp.density_:.2e}")

    # ---- Pass 2: transform and write --------------------------------------
    emb_path = os.path.join(outdir, f"node_kmer{K}_srp{n_components}.npy")
    out = np.lib.format.open_memmap(emb_path, mode="w+",
                                    dtype=np.float32, shape=(n_samples, n_components))
    node_ids: list[str] = []

    print("Pass 2/2: projecting...")
    row, n_zero_rows, occ = 0, 0, 0.0
    for ids, seqs in iter_sequences(seq_path, batch_size):
        X = batch_to_csr(seqs)
        X = remap_csr(X, remap, n_keep)             # prune + renumber, stays sparse
        X.data *= idf[X.indices]                    # TF-IDF, in place
        X = normalize(X, norm="l2", axis=1, copy=False)
        Z = srp.transform(X)                        # (batch, n_components) dense
        occ += float((Z != 0).sum())
        nz = np.linalg.norm(Z, axis=1) > 0
        n_zero_rows += int((~nz).sum())
        if l2_output:
            Z[nz] /= np.linalg.norm(Z[nz], axis=1, keepdims=True)
        out[row:row + len(ids)] = Z.astype(np.float32)
        node_ids.extend(ids)
        row += len(ids)
        if row % (batch_size * 50) == 0:
            print(f"    {row:,}/{n_samples:,}")
    out.flush()
    print(f"  mean output occupancy: {occ / max(n_samples * n_components, 1):.1%} of dims non-zero")
    print(f"  all-zero rows: {n_zero_rows:,}  (empty/too-short inputs: {n_empty:,}; "
          f"any excess is a node whose every k-mer was pruned)")

    # ---- JSON dict {node_id: vector} for train_panex_gnn.py --tfidf_json ----
    json_path = os.path.join(outdir, f"node_kmer{K}_srp{n_components}_tfidf_vectors.json")
    if emit_json:
        emb_dict = {nid: out[i].tolist() for i, nid in enumerate(node_ids)}
        with open(json_path, "w") as fh:
            json.dump(emb_dict, fh)
        del emb_dict
    else:
        print("  [skip] --no_json set; JSON dict not written (use the .npy via load_node_features)")

    # ---- Persist everything needed to embed new isolates identically -------
    import joblib
    # `remap` (int32, one entry per possible k-mer) is what lets a new isolate
    # be pruned and renumbered identically at inference time.
    vec_path = os.path.join(outdir, "vectorizer.joblib")
    joblib.dump({"k": K, "k_aa": K_AA, "n_features": N_FEAT, "n_keep": n_keep,
                 "n_components": n_components, "seed": seed,
                 "min_df": min_df, "max_df_frac": max_df_frac,
                 "l2_output": l2_output, "idf": idf, "srp": srp, "remap": remap},
                vec_path, compress=3)

    print(f"\nDone in {time.time() - t0:.0f}s")
    print(f"  embeddings : {emb_path}  {out.shape} float32 "
          f"({out.nbytes / 1e9:.2f} GB on disk)")
    if emit_json:
        print(f"  json dict  : {json_path}")
    print(f"  vectorizer : {vec_path}")
    return emb_path


# ----------------------------------------------------------------------------
# Inference on new isolates + loader for the GNN training script
# ----------------------------------------------------------------------------

def embed_new_sequences(seq_dict: dict[str, str], vectorizer_path: str,
                        batch_size: int = DEFAULT_BATCH_SIZE) -> dict[str, np.ndarray]:
    """Embed unseen sequences with the saved IDF + projection."""
    import joblib
    v = joblib.load(vectorizer_path)
    idf, srp, remap, n_keep = v["idf"], v["srp"], v["remap"], v["n_keep"]
    ids = list(seq_dict.keys())
    outs = {}
    for i in range(0, len(ids), batch_size):
        chunk = ids[i:i + batch_size]
        X = batch_to_csr([seq_dict[c] for c in chunk])
        X = remap_csr(X, remap, n_keep)     # identical pruning to training
        X.data *= idf[X.indices]
        X = normalize(X, norm="l2", axis=1, copy=False)
        Z = srp.transform(X)
        if v["l2_output"]:
            Z = normalize(Z, norm="l2", axis=1)
        for j, c in enumerate(chunk):
            outs[c] = Z[j].astype(np.float32)
    return outs


def check_genes(seq_path: str, probe_ids: list[str],
                batch_size: int = DEFAULT_BATCH_SIZE) -> None:
    """Report how a candidate min_df would affect specific nodes.

    Pruning is safe only if the k-mers that distinguish your resistance genes
    survive it. Pass the node IDs of known AMR alleles; this prints, for each
    threshold, what fraction of each node's k-mers would be kept.
    """
    print("Computing document frequencies...")
    df = np.zeros(N_FEAT, dtype=np.int32)
    probe_codes: dict[str, np.ndarray] = {}
    want = set(probe_ids)
    for ids, seqs in iter_sequences(seq_path, batch_size):
        X = batch_to_csr(seqs)
        np.add.at(df, X.indices, 1)
        for nid, s in zip(ids, seqs):
            if nid in want:
                probe_codes[nid] = encode(s)

    missing = want - set(probe_codes)
    if missing:
        print(f"  [warn] not found in the corpus: {sorted(missing)[:5]}")

    thresholds = [1, 2, 3, 5, 10, 20]
    print(f"\n{'node':<34s}" + "".join(f"{'df>=' + str(t):>9s}" for t in thresholds))
    print("-" * (34 + 9 * len(thresholds)))
    for nid, codes in probe_codes.items():
        if codes.size == 0:
            print(f"{nid[:33]:<34s}  (no k-mers)")
            continue
        d = df[np.unique(codes)]
        print(f"{nid[:33]:<34s}" +
              "".join(f"{(d >= t).mean():9.1%}" for t in thresholds))
    print("\nA node retaining <50% of its k-mers at your chosen min_df is at risk; "
          "lower the threshold.")


def load_node_features(emb_path: str, ids_path: str, device="cpu"):
    """Drop-in replacement for load_node_features_from_json in the GNN script.

    Returns {node_id: torch.FloatTensor}. The .npy is memory-mapped, so the
    array is not copied into RAM up front.
    """
    import torch
    Z = np.load(emb_path, mmap_mode="r")
    with open(ids_path) as fh:
        ids = json.load(fh)
    if isinstance(ids, dict):
        ids = list(ids.keys())
    return {nid: torch.from_numpy(np.array(Z[i])).to(device) for i, nid in enumerate(ids)}


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate k-mer TF-IDF + SparseRandomProjection node features for PanEx-GNN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--sequences", required=True,
                        help="JSON file mapping node_id -> sequence (e.g. merged_data.json)")
    parser.add_argument("--outdir", required=True, help="Output directory")

    # --- Tunable parameters (with defaults) ---------------------------------
    parser.add_argument("--n_components", type=int, default=DEFAULT_N_COMPONENTS,
                        help="SparseRandomProjection output width; must match the GNN's node-feature dim")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="Streaming batch size (rows processed per chunk)")
    parser.add_argument("--min_df", type=int, default=DEFAULT_MIN_DF,
                        help="Keep k-mers seen in at least this many DISTINCT nodes. "
                             "Raising it removes rare/noisy features; too high can drop rare "
                             "AMR alleles (run --check_genes first). Use 1 for tiny datasets.")
    parser.add_argument("--max_df", type=float, default=DEFAULT_MAX_DF_FRAC,
                        help="Drop k-mers present in more than this FRACTION of nodes (0-1)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed for the SparseRandomProjection")
    parser.add_argument("--no_l2_output", action="store_true",
                        help="Do not L2-normalise the final projected vectors")
    parser.add_argument("--no_json", action="store_true",
                        help="Skip writing the {node_id: vector} JSON (keep only the .npy + vectorizer)")
    parser.add_argument("--check_genes", default=None,
                        help="Diagnostic mode: path to a text file of node IDs (one per line). "
                             "Reports k-mer survival at various min_df thresholds instead of building.")

    args = parser.parse_args()

    if args.check_genes:
        with open(args.check_genes) as fh:
            probe_ids = [line.strip() for line in fh if line.strip()]
        check_genes(args.sequences, probe_ids, batch_size=args.batch_size)
        return

    build_embeddings(
        seq_path=args.sequences,
        outdir=args.outdir,
        n_components=args.n_components,
        batch_size=args.batch_size,
        min_df=args.min_df,
        max_df_frac=args.max_df,
        seed=args.seed,
        l2_output=not args.no_l2_output,
        emit_json=not args.no_json,
    )


if __name__ == "__main__":
    main()
