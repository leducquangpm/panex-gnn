# panex-gnn
## Setup
```bash
conda create -n prokka bioconda::prokka
conda activate prokka
prokka --version
pip install pandas psutil gffutils pyfaidx biopython networkx numpy matplotlib scikit-learn
pip install torch torchvision torchaudio
pip install torch_geometric
pip install pyg_lib 
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.11.0+cpu.html
```
## Prepare data
### Unzip examples 
```bash
tar -xzvf data.tar.gz
```

### Generate genome graphs and pan-genome graph
```bash
cd scripts
python prepare_graphs.py --assembly_dir ../data/assembly --output_dir ../out/preprocess --cpus <num cpu>
```
Output:
- Genome graphs in each sub-folder of output dir
- Mapping sequence id (hash value) with DNA sequences: merge_data.json
- Pan-genome graph: merge_graph_with_count.graphml 
### Generate kmer vectors for each node in graphs
```bash
python generate_kmer_tfidf.py \
  --sequences ../out/preprocess/merged_data.json \
  --kmer 6 \
  --outdir ../out/preprocess
  ```
### Generate node location vector for each node in pan-genome graph 
```bash
python generate_node2vec_pos.py \
  --graph ../out/preprocess/merged_graph_with_counts.graphml \
  --output ../out/preprocess/node2vec_embeddings.json
  or 
  python generate_node2vec_pos.py \
  --graph ../out/preprocess/merged_graph_with_counts.graphml \
  --output ../out/preprocess/node2vec_embeddings.json \
  --dim 128 \
  --walk_length 20 \
  --context_size 10 \
  --walks_per_node 20 \
  --epochs 10 \
  --batch_size 128 \
  --lr 0.02
```
  ### Option: Split train-test dataset (or use your predefined train-test)

  ## Training and Validation
  ```bash
python train_panex_gnn.py \
  --graphs_dir ../out/preprocess/ \
  --tfidf_json ../out/preprocess/node_kmer6_tfidf_vectors.json \
  --node2vec_json ../out/preprocess/node2vec_embeddings_128.json \
  --labels_csv ../data/ast_labels.csv \
  --train_list ../data/train_samples.txt \
  --test_list ../data/test_samples.txt \
  --out_dir ../out/results/ \
  --epochs 100 \
  --batch_size 32 \
  --k_folds 5
  ```
  ## Find AMR markers
```bash
python evaluate_and_gradcam.py \
  --labels ../data/ast_labels.csv \
  --test_list ../data/test_samples.txt \
  --kmer_json ../out/preprocess/node_kmer6_tfidf_vectors.json \
  --loc_json ../out/preprocess/node2vec_embeddings_128.json \
  --graphs_dir ../out/preprocess/ \
  --models_dir ../out/results/ \
  --out_dir ../out/results/
```