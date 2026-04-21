import pandas as pd
import numpy as np
import random
from scipy.stats import skew, kurtosis
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def topos_to_matrix(topo_file, nodes):
    net_topo = pd.read_csv(topo_file, sep=r"\s+", header=None, names=["Source", "Target", "Type"])
    net_topo = net_topo.loc[1:].reset_index(drop=True)

    A = pd.DataFrame(0, index = nodes, columns = nodes)

    for _, row in net_topo.iterrows():
        if (row['Type'] == '1'):
            A.loc[row['Source'], row['Target']] = 1
        elif (row['Type'] == '2'):
            A.loc[row['Source'], row['Target']] = -1

    return A #rows are source and col are target


def compute_infl (A, lmax):
    n = A.shape[0]
    A_max = (A!=0).astype(int)
    infl = np.zeros((n,n), dtype = float)
    for i in range(1, lmax):
        A_l = np.linalg.matrix_power(A, i)
        A_max_l = np.linalg.matrix_power(A_max, i)
        

        with np.errstate(divide='ignore', invalid='ignore'):
            frac = np.divide(A_l, A_max_l, 
                        out=np.zeros_like(A_l, dtype=float), 
                        where=A_max_l!=0)
        infl += frac

    infl /= lmax
    return infl


def get_clusters_team_str(influence_mat):
    infl_concat = np.concatenate((influence_mat, influence_mat.T), axis=1)
    dist_mat = pdist(infl_concat, metric="correlation")
    Z = linkage(dist_mat, method = 'average')
    labels = fcluster(Z, t=2, criterion='maxclust')

    teams = {}
    for idx, t in enumerate(labels):
        teams.setdefault(t, []).append(idx)
    
    T_vals = {}
    for k in teams:
        for l in teams:
            
            members_k = teams[k]
            members_l = teams[l]
            nkl = len(members_k) * len(members_l)
            if nkl == 0: 
                T_vals[(k, l)] = 0
            else:
                val = influence_mat[np.ix_(members_k, members_l)].sum() / nkl
                T_vals[(k, l)] = val
            
    TS = sum(abs(val) for val in T_vals.values()) / 4
    return TS, teams


def read_topo_file(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()

    header = lines[0].strip()
    edges = [line.strip().split() for line in lines[1:]]
    return header, edges


def randomize_edges(edges, n): 

    edge_types = [edge[2] for edge in edges]
    randomized = [] 
    seen = set() 
    seen.add(tuple(edge_types)) 
    randomized.append(edge_types.copy()) 
    for _ in range(n): 
        temp = edge_types.copy() 
        random.shuffle(temp) 
        tup = tuple(temp) 
        if tup not in seen: 
            seen.add(tup) 
            randomized.append(temp) 
    
    return randomized


def join_edges_with_types(edges, edge_types):
  
    return [[src, tgt, etype] for (src, tgt), etype in zip([(e[0], e[1]) for e in edges], edge_types)]


def write_topo_file(filepath, header, edges):
 
    with open(filepath, "w") as f:
        f.write(f"{header}\n")
        for src, tgt, etype in edges:
            f.write(f"{src}\t{tgt}\t{etype}\n")


def generate_random_topos(input_file, output_dir, n=400):
  
    header, edges = read_topo_file(input_file)
    os.makedirs(output_dir, exist_ok=True)

    random_lists = randomize_edges(edges, n)

    for i, edge_types in enumerate(random_lists, start=1):
        randomized_edges = join_edges_with_types(edges, edge_types)
        outpath = os.path.join(output_dir, f"random_{i}.topo")
        write_topo_file(outpath, header, randomized_edges)

    print(f"✅ Generated {n} random topo files in {output_dir}")

def process_sol_files (sol_files, genes):
    dfs = []

    for file in sol_files:
        df = pd.read_csv(file, sep= r"\s+", header=None)
        dfs.append(df)

    all_states = []

    for i in range(len(sol_files)):
            df = dfs[i]
            
            for idx, row in df.iterrows():
                num_states = int(row[1]) 
                n_genes = (len(row) - 2) // num_states 
                
                # Split row into individual states
                for s in range(num_states):
                    start = 2 + s * n_genes
                    end = start + n_genes
                    state_row = row[start:end].values
                    all_states.append(state_row)
                    
    all_states_df = pd.DataFrame(all_states, columns=genes)
    return all_states_df

def run_PCA(all_states_df):

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(all_states_df)

    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(scaled_data)

    pc1_variance = pca.explained_variance_ratio_[0] * 100

    return pc1_variance  

def sarle_bimodality_coeff (x):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    n = len(x)

    if n < 4:
        return np.nan  # undefined for very small samples

    g = skew(x, bias=False)                  # sample skewness
    k = kurtosis(x, fisher=True, bias=False) # excess kurtosis

    b = (g**2 + 1) / (k + (3 * (n - 1)**2) / ((n - 2) * (n - 3)))
    return b

def read_gene_names(file_path):
    gene_names = []
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    num_genes = 0
    start_idx = None
    
    # Find number of genes
    for i, line in enumerate(lines):
        if line.startswith("NumberOfGenes"):
            num_genes = int(line.strip().split()[-1])
            start_idx = i + 1
            break
    
    if start_idx is None:
        raise ValueError("NumberOfGenes not found in file")
    
    # Read next num_genes lines for gene names
    for i in range(start_idx, start_idx + num_genes):
        parts = lines[i].strip().split()
        if len(parts) >= 2:
            gene_names.append(parts[1])
    
    return gene_names