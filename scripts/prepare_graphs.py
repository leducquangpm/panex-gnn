import argparse
import os
import subprocess
import concurrent.futures
import shutil
import gzip
import json
import re
import networkx as nx
import pandas as pd
from Bio.Seq import Seq
from Bio.SeqUtils.CheckSum import seguid
from pyfaidx import Fasta
import gffutils

def run_prokka(assembly_file, sample_id, output_dir):
    """
    Step 1: Run Prokka for genome annotation.
    """
    sample_out_dir = os.path.join(output_dir, sample_id)
    gff_file_path = os.path.join(sample_out_dir, f"{sample_id}.gff")

    if os.path.exists(gff_file_path):
        return True, sample_id, "GFF already exists. Skipped."

    target_fasta = assembly_file
    is_temp = False

    # Handle GZIP decompression
    if assembly_file.endswith('.gz'):
        target_fasta = os.path.join(output_dir, f"{sample_id}_temp.fasta")
        try:
            with gzip.open(assembly_file, 'rb') as f_in, open(target_fasta, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
            is_temp = True
        except Exception as e:
            return False, sample_id, f"Decompression failed: {e}"

    cmd = [
        "prokka",
        "--outdir", sample_out_dir,
        "--prefix", sample_id,
        "--locustag", sample_id,
        "--cpus", "1", # Run single-threaded per process (parallelization is handled by ProcessPool)
        "--force",
        target_fasta
    ]

    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if is_temp and os.path.exists(target_fasta):
            os.remove(target_fasta)

        if res.returncode == 0:
            return True, sample_id, "Success"
        else:
            return False, sample_id, res.stderr
    except Exception as e:
        return False, sample_id, str(e)


def get_feature_name(feature):
    if 'Name' in feature.attributes:
        return feature.attributes['Name'][0]
    elif 'ID' in feature.attributes:
        return feature.attributes['ID'][0]
    else:
        return feature.featuretype


def build_genome_graph(sample_id, output_dir):
    """
    Step 2: Build Genome Graph from GFF and FASTA files.
    """
    sample_subdir = os.path.join(output_dir, sample_id)
    gff_file_path = os.path.join(sample_subdir, f"{sample_id}.gff")
    
    if not os.path.exists(gff_file_path):
        return False, sample_id, "GFF not found"

    output_graphml_path = os.path.join(sample_subdir, f'{sample_id}_graph.graphml')
    if os.path.exists(output_graphml_path):
        return True, sample_id, "Graph already exists. Skipped."

    temp_fasta_path = os.path.join(sample_subdir, f'{sample_id}_temp.fasta')
    fasta_lines = []
    in_fasta_section = False

    # 1. Extract embedded ##FASTA from GFF
    try:
        with open(gff_file_path, 'r') as f_gff:
            for line in f_gff:
                if line.strip() == '##FASTA':
                    in_fasta_section = True
                    continue
                if in_fasta_section:
                    fasta_lines.append(line)
        if fasta_lines:
            with open(temp_fasta_path, 'w') as f_fasta:
                f_fasta.writelines(fasta_lines)
        else:
            return False, sample_id, "No ##FASTA section in GFF"
    except Exception as e:
        return False, sample_id, f"Error parsing FASTA from GFF: {e}"

    # 2. Build GFF Database
    db_fn = f'{gff_file_path}.db'
    try:
        db = gffutils.create_db(gff_file_path, db_fn, force=True, keep_order=True, merge_strategy='merge')
        genome = Fasta(temp_fasta_path)
    except Exception as e:
        return False, sample_id, f"Error building GFF DB or PyFaidx: {e}"

    # 3. Analyze Annotated & Unannotated Regions
    contig_all_regions = {}
    for contig_id in genome.keys():
        contig_length = len(genome[contig_id])
        try:
            features_for_contig = list(db.region(seqid=contig_id))
        except:
            features_for_contig = []

        regions = []
        if contig_id not in contig_all_regions:
            contig_all_regions[contig_id] = []
            
        for feature in features_for_contig:
            regions.append((feature.start, feature.end))
            contig_all_regions[contig_id].append({
                'start': feature.start, 'end': feature.end,
                'type': 'annotated', 'feature': feature
            })

        regions.sort()
        gaps = []
        if regions:
            if regions[0][0] > 1: gaps.append((1, regions[0][0] - 1))
            for i in range(len(regions) - 1):
                if regions[i+1][0] > regions[i][1] + 1:
                    gaps.append((regions[i][1] + 1, regions[i+1][0] - 1))
            if regions[-1][1] < contig_length: gaps.append((regions[-1][1] + 1, contig_length))
        else:
            if contig_length > 0: gaps.append((1, contig_length))

        for gap_start, gap_end in gaps:
            if (gap_end - gap_start + 1) >= 10:
                contig_all_regions[contig_id].append({
                    'start': gap_start, 'end': gap_end,
                    'type': 'unannotated', 'feature': None
                })

    # 4. Hash data (Seguid) and Extract Sequences
    fasta_entries = []
    for contig_id in sorted(contig_all_regions.keys()):
        regions_for_contig = sorted(contig_all_regions[contig_id], key=lambda x: x['start'])
        for region in regions_for_contig:
            start, end, region_type = region['start'], region['end'], region['type']
            sequence_str = str(genome[contig_id][start - 1:end])

            if region_type == 'annotated':
                feat = region['feature']
                feature_name = get_feature_name(feat)
                strand, ftype = feat.strand, feat.featuretype
                
                if strand == '-':
                    sequence_str = str(Seq(sequence_str).reverse_complement())
                    
                if ftype == 'CDS':
                    try:
                        sequence_str = str(Seq(sequence_str).translate(table=1, to_stop=True))
                        ftype = 'CDS_protein'
                    except: pass
                header = f'>{contig_id};{start};{end};{strand};{ftype};{feature_name};annotated'
            else:
                strand = '.'
                header = f'>{contig_id};{start};{end};{strand};unannotated_region;unannotated_region;unannotated'
            
            fasta_entries.append((header, sequence_str))

    # 5. Save Hashed TSV & JSON Hash-Sequence mapping
    sequence_hash_map = {}
    output_tsv_path = os.path.join(sample_subdir, f'{sample_id}_hashed.tsv')
    
    with open(output_tsv_path, 'w') as tsv:
        tsv.write('sequence_hash\tcontig_id\tstart_position\tend_position\tstrand\tfeature_type\n')
        for header, seq in fasta_entries:
            seq_hash = seguid(seq.lower())
            sequence_hash_map[seq_hash] = seq
            
            parts = header[1:].split(';')
            if len(parts) >= 6:
                tsv.write(f"{seq_hash}\t{parts[0]}\t{parts[1]}\t{parts[2]}\t{parts[3]}\t{parts[4]}\n")

    json_map_path = os.path.join(sample_subdir, f'{sample_id}_sequence_hash_to_sequence_map.json')
    with open(json_map_path, 'w') as f:
        json.dump(sequence_hash_map, f, indent=4)

    # 6. Create GraphML
    df_hashed = pd.read_csv(output_tsv_path, sep='\t')
    G = nx.DiGraph()
    for _, row in df_hashed.iterrows():
        G.add_node(str(row['sequence_hash']), contig_id=row['contig_id'],
                   start_position=row['start_position'], end_position=row['end_position'],
                   strand=row['strand'], feature_type=row['feature_type'])

    for _, group_df in df_hashed.groupby('contig_id'):
        group_df_sorted = group_df.sort_values(by='start_position').reset_index(drop=True)
        for i in range(len(group_df_sorted) - 1):
            G.add_edge(str(group_df_sorted.loc[i, 'sequence_hash']), str(group_df_sorted.loc[i+1, 'sequence_hash']))

    nx.write_graphml(G, output_graphml_path)

    # Cleanup temporary files
    genome.close()
    if os.path.exists(temp_fasta_path): os.remove(temp_fasta_path)
    if os.path.exists(db_fn): os.remove(db_fn)

    return True, sample_id, "Success"


def map_hash_gene_id(sample_id, output_dir):
    """
    Step 3: Map sequence hash to locus_tag.
    """
    sample_subdir = os.path.join(output_dir, sample_id)
    gff_path = os.path.join(sample_subdir, f"{sample_id}.gff")
    hash_path = os.path.join(sample_subdir, f"{sample_id}_hashed.tsv")
    out_path = os.path.join(sample_subdir, f"{sample_id}_mapseqidhash.tsv")

    if not (os.path.exists(gff_path) and os.path.exists(hash_path)):
        return False, sample_id, "Missing files"

    # Extract Features from GFF
    features = []
    with open(gff_path, 'r') as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split('\t')
            if len(parts) >= 9:
                match = re.search(r'locus_tag=([^;]+)', parts[8])
                if match:
                    try:
                        features.append({'contig': parts[0], 'start': int(parts[3]), 'end': int(parts[4]), 'locus_tag': match.group(1)})
                    except: pass

    # Cross-reference with Hash TSV
    mapped_pairs = []
    with open(hash_path, 'r') as f:
        f.readline() # skip header
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                seq_hash, contig = parts[0], parts[1]
                try:
                    start_pos, end_pos = int(parts[2]), int(parts[3])
                except: continue
                
                for feat in features:
                    if feat['contig'] == contig and feat['start'] == start_pos and feat['end'] == end_pos:
                        mapped_pairs.append({'locus_tag': feat['locus_tag'], 'hash': seq_hash})

    if mapped_pairs:
        with open(out_path, 'w') as out_f:
            out_f.write("locus_tag\tsequence_hash\n")
            for pair in mapped_pairs:
                out_f.write(f"{pair['locus_tag']}\t{pair['hash']}\n")
        return True, sample_id, "Success"
    return False, sample_id, "No mappings found"


def combine_graphs(output_dir):
    """
    Step 4: Create Pangenome Master Graph from all samples.
    """
    master_graph = nx.Graph()
    node_occurrences = {}
    edge_occurrences = {}
    
    graphml_files = [os.path.join(root, file) for root, _, files in os.walk(output_dir) for file in files if file.endswith('_graph.graphml')]
    
    print(f"--> Found {len(graphml_files)} graphs to combine...")
    for filepath in graphml_files:
        current_graph = nx.read_graphml(filepath)
        for node_id, data in current_graph.nodes(data=True):
            master_graph.add_node(node_id)
            node_occurrences[node_id] = node_occurrences.get(node_id, 0) + 1
            if 'feature_type' in data:
                master_graph.nodes[node_id]['feature_type'] = data['feature_type']
                
        for u, v in current_graph.edges():
            master_graph.add_edge(u, v)
            edge_key = tuple(sorted((u, v)))
            edge_occurrences[edge_key] = edge_occurrences.get(edge_key, 0) + 1

    if master_graph.number_of_nodes() > 0:
        for node_id in master_graph.nodes():
            master_graph.nodes[node_id]['occurrence_count'] = node_occurrences.get(node_id, 0)
        for u, v in master_graph.edges():
            master_graph.edges[u, v]['occurrence_count'] = edge_occurrences.get(tuple(sorted((u, v))), 0)

        output_filename = os.path.join(output_dir, 'merged_graph_with_counts.graphml')
        nx.write_graphml(master_graph, output_filename)
        print(f"--> Merged Graph saved: {output_filename}")


def combine_hash_sequences(output_dir):
    """
    Step 5: Merge sequence hash maps into a single JSON dictionary.
    """
    json_files = [os.path.join(root, file) for root, _, files in os.walk(output_dir) for file in files if file.endswith('_sequence_hash_to_sequence_map.json')]
    
    merged_json_data = {}
    print(f"--> Found {len(json_files)} sequence map files to merge...")
    
    for file_path in json_files:
        with open(file_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, dict):
                merged_json_data.update(data)

    if merged_json_data:
        out_json_path = os.path.join(output_dir, 'merged_data.json')
        with open(out_json_path, 'w') as f:
            json.dump(merged_json_data, f, indent=4)
        print(f"--> Merged JSON saved (Total Keys: {len(merged_json_data)}): {out_json_path}")


def main():
    parser = argparse.ArgumentParser(description="Pangenome Pipeline: Prokka -> Graph -> Mapping -> Master Graph")
    parser.add_argument("--assembly_dir", required=True, help="Directory containing .fasta/.fna assembly files")
    parser.add_argument("--output_dir", required=True, help="Directory to save output results")
    parser.add_argument("--cpus", type=int, default=os.cpu_count(), help="Number of CPUs to use")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    # Identify all FASTA/FNA files
    assemblies = [f for f in os.listdir(args.assembly_dir) if f.endswith(('.fasta', '.fna', '.fa', '.gz'))]
    print(f"Total samples found: {len(assemblies)}")

    # 1. Run Prokka in Parallel
    print("\n[Step 1] Running Prokka...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpus) as executor:
        futures = {
            executor.submit(run_prokka, os.path.join(args.assembly_dir, asm), asm.split('.')[0], args.output_dir): asm
            for asm in assemblies
        }
        for future in concurrent.futures.as_completed(futures):
            ok, sid, msg = future.result()
            if not ok: print(f"Prokka Error [{sid}]: {msg}")

    # 2. Build Genome Graphs in Parallel
    print("\n[Step 2] Building Genome Graphs...")
    sample_ids = [asm.split('.')[0] for asm in assemblies]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpus) as executor:
        futures = {executor.submit(build_genome_graph, sid, args.output_dir): sid for sid in sample_ids}
        for future in concurrent.futures.as_completed(futures):
            ok, sid, msg = future.result()
            if not ok: print(f"Graph Error [{sid}]: {msg}")

    # 3. Create LocusTag to Hash mappings in Parallel
    print("\n[Step 3] Creating LocusTag to Sequence Hash mappings...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpus) as executor:
        futures = {executor.submit(map_hash_gene_id, sid, args.output_dir): sid for sid in sample_ids}
        for future in concurrent.futures.as_completed(futures):
            ok, sid, msg = future.result()
            if not ok: print(f"Mapping Error [{sid}]: {msg}")

    # 4 & 5. Combine into Master Graph & Hash dictionary (Sequential)
    print("\n[Step 4] Creating Pangenome Master Graph...")
    combine_graphs(args.output_dir)

    print("\n[Step 5] Merging Hash-Sequence dictionary...")
    combine_hash_sequences(args.output_dir)

    print("\n[Pipeline Completed Successfully!]")

if __name__ == "__main__":
    main()