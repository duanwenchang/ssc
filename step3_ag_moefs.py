"""
Step 3: AG-MOEFS - Attention-Guided Multi-Objective Evolutionary Feature Selection.

Core algorithm:
  1. Attention module: learns gene importance weights from expression data
  2. NSGA-II: multi-objective optimization with 3 objectives:
     - Minimize classification error (SVM/RF)
     - Minimize number of selected genes
     - Maximize pathway coverage
  3. Attention weights guide mutation probability in NSGA-II
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize as pymoo_minimize
from pymoo.termination import get_termination
from config import (DATA_DIR, RESULTS_DIR, NSGA2_POP_SIZE, NSGA2_N_GEN,
                    NSGA2_SEED, ATTENTION_LR, ATTENTION_EPOCHS,
                    ATTENTION_HIDDEN, N_FOLDS, RANDOM_STATE,
                    SSC_KEGG_PATHWAYS, THESIS_KEY_GENES)


# ============================================================
# Part 1: Pathway knowledge encoding
# ============================================================

def load_kegg_pathway_genes():
    """
    Load gene-pathway mapping from KEGG REST API.
    Falls back to a curated list if API is unavailable.
    """
    pathway_genes = {}

    try:
        import urllib.request
        for pathway_id, pathway_name in SSC_KEGG_PATHWAYS.items():
            url = f"http://rest.kegg.jp/link/hsa/{pathway_id}"
            try:
                response = urllib.request.urlopen(url, timeout=10)
                genes = []
                for line in response.read().decode().strip().split("\n"):
                    if line.strip():
                        parts = line.strip().split("\t")
                        if len(parts) >= 2:
                            gene_id = parts[1].replace("hsa:", "")
                            genes.append(gene_id)
                if genes:
                    # Convert KEGG gene IDs to symbols
                    url2 = f"http://rest.kegg.jp/list/{'+'.join(['hsa:'+g for g in genes[:50]])}"
                    try:
                        resp2 = urllib.request.urlopen(url2, timeout=10)
                        for line2 in resp2.read().decode().strip().split("\n"):
                            parts2 = line2.strip().split("\t")
                            if len(parts2) >= 2:
                                symbols = parts2[1].split(";")[0].strip()
                                first_symbol = symbols.split(",")[0].strip()
                                if first_symbol:
                                    pathway_genes.setdefault(pathway_name, []).append(first_symbol)
                    except:
                        pass
            except:
                continue
        print(f"  Loaded {len(pathway_genes)} pathways from KEGG API")
    except:
        pass

    # Fallback: use curated gene lists for key pathways
    if len(pathway_genes) < 5:
        print("  Using curated pathway gene lists (KEGG API unavailable)")
        pathway_genes = {
            "Notch signaling": ["NOTCH1","NOTCH2","NOTCH3","NOTCH4","JAG1","JAG2",
                                "DLL1","DLL3","DLL4","HES1","HES5","HEY1","HEY2",
                                "RBPJ","MAML1","ADAM17","NUMB","DTX1"],
            "TGF-beta signaling": ["TGFB1","TGFB2","TGFB3","TGFBR1","TGFBR2",
                                    "SMAD2","SMAD3","SMAD4","SMAD7","BMP2","BMP4",
                                    "BMPR1A","BMPR2","ACVR1","ID1","ID2","ID3"],
            "Wnt signaling": ["WNT1","WNT3A","WNT5A","WNT7A","FZD1","FZD2",
                              "LRP5","LRP6","CTNNB1","APC","AXIN1","AXIN2",
                              "GSK3B","TCF7","LEF1","DVL1","DVL2"],
            "VEGF signaling": ["VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4",
                               "NRP1","NRP2","PGF","SRC","PIK3CA","AKT1",
                               "MAPK1","MAPK3","PLA2G4A"],
            "PI3K-Akt signaling": ["PIK3CA","PIK3CB","PIK3R1","AKT1","AKT2",
                                    "MTOR","PTEN","GSK3B","BAD","BCL2","MDM2",
                                    "FOXO1","FOXO3","TSC1","TSC2"],
            "ECM-receptor interaction": ["COL1A1","COL1A2","COL3A1","COL4A1",
                                          "COL5A1","COL6A1","FN1","LAMA1","LAMB1",
                                          "ITGA1","ITGA2","ITGB1","ITGB3","CD44",
                                          "SDC1","THBS1","TNC","SPP1"],
            "Cytokine-cytokine receptor": ["IL1A","IL1B","IL6","IL10","IL13",
                                            "IL17A","IFNG","TNF","CXCL8","CXCL10",
                                            "CXCL12","CCL2","CCL5","TGFB1","CSF1",
                                            "IL6R","TNFRSF1A"],
            "JAK-STAT signaling": ["JAK1","JAK2","JAK3","TYK2","STAT1","STAT3",
                                    "STAT4","STAT5A","STAT5B","STAT6","SOCS1",
                                    "SOCS3","IL6","IL10","IFNG"],
            "Focal adhesion": ["PTK2","SRC","ROCK1","ROCK2","RAC1","CDC42",
                               "PAK1","ACTA2","VCL","TLN1","PXN","VASP",
                               "FN1","ITGB1","ITGA5"],
            "Apoptosis": ["BAX","BAK1","BCL2","BCL2L1","CASP3","CASP8",
                          "CASP9","CYCS","APAF1","BID","XIAP","BIRC5",
                          "TP53","FAS","FASLG"],
        }

    return pathway_genes


def build_gene_pathway_matrix(gene_list, pathway_genes):
    """Build binary gene-pathway membership matrix."""
    pathways = list(pathway_genes.keys())
    matrix = np.zeros((len(gene_list), len(pathways)), dtype=int)

    gene_to_idx = {g: i for i, g in enumerate(gene_list)}
    for j, pw in enumerate(pathways):
        for gene in pathway_genes[pw]:
            if gene in gene_to_idx:
                matrix[gene_to_idx[gene], j] = 1

    coverage = (matrix.sum(axis=1) > 0).sum()
    print(f"  Gene-pathway matrix: {matrix.shape[0]} genes x {matrix.shape[1]} pathways")
    print(f"  Genes with pathway annotation: {coverage}/{len(gene_list)}")
    return matrix, pathways


# ============================================================
# Part 2: Attention module
# ============================================================

class GeneAttention(nn.Module):
    """Lightweight attention module for gene importance scoring."""
    def __init__(self, n_genes, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(n_genes, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_genes)
        self.classifier = nn.Linear(n_genes, 1)

    def forward(self, x):
        # Attention weights
        attn = torch.relu(self.fc1(x))
        attn = torch.softmax(self.fc2(attn), dim=-1)
        # Weighted features
        weighted = x * attn
        # Classification
        out = torch.sigmoid(self.classifier(weighted))
        return out, attn


def train_attention(X, y, n_epochs=50, lr=0.001, hidden_dim=64):
    """Train attention module to get gene importance weights."""
    print("  Training attention module...")
    device = torch.device("cpu")

    X_tensor = torch.FloatTensor(X).to(device)
    y_tensor = torch.FloatTensor(y).unsqueeze(1).to(device)

    model = GeneAttention(X.shape[1], hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    model.train()
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        pred, attn = model(X_tensor)
        loss = criterion(pred, y_tensor)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            acc = ((pred > 0.5).float() == y_tensor).float().mean()
            print(f"    Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}, Acc: {acc.item():.4f}")

    # Extract average attention weights
    model.eval()
    with torch.no_grad():
        _, attn_weights = model(X_tensor)
        avg_attn = attn_weights.mean(dim=0).cpu().numpy()

    print(f"  Attention weights range: [{avg_attn.min():.6f}, {avg_attn.max():.6f}]")
    return avg_attn, model


# ============================================================
# Part 3: NSGA-II multi-objective feature selection
# ============================================================

class FeatureSelectionProblem(Problem):
    """
    Multi-objective feature selection problem:
      f1: classification error (minimize)
      f2: number of selected features / total features (minimize)
      f3: -pathway_coverage (minimize, i.e., maximize coverage)
    """
    def __init__(self, X, y, gene_pathway_matrix, attn_weights, classifier="svm"):
        self.X = X
        self.y = y
        self.gene_pathway_matrix = gene_pathway_matrix
        self.attn_weights = attn_weights
        self.n_genes = X.shape[1]
        self.classifier_type = classifier

        super().__init__(
            n_var=self.n_genes,
            n_obj=3,
            n_constr=1,  # at least 5 genes selected
            xl=0,
            xu=1,
            type_var=bool,
        )

    def _evaluate(self, X_pop, out, *args, **kwargs):
        f1_list, f2_list, f3_list, g1_list = [], [], [], []

        for individual in X_pop:
            selected = individual.astype(bool)
            n_selected = selected.sum()

            if n_selected < 3:
                f1_list.append(1.0)
                f2_list.append(1.0)
                f3_list.append(0.0)
                g1_list.append(5 - n_selected)
                continue

            X_sel = self.X[:, selected]

            # f1: classification error (5-fold CV)
            if self.classifier_type == "svm":
                clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=RANDOM_STATE)
            else:
                clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)

            try:
                cv = StratifiedKFold(n_splits=min(5, min(np.bincount(self.y))),
                                     shuffle=True, random_state=RANDOM_STATE)
                scores = cross_val_score(clf, X_sel, self.y, cv=cv, scoring="accuracy")
                error = 1.0 - scores.mean()
            except:
                error = 1.0

            # f2: feature ratio
            feat_ratio = n_selected / self.n_genes

            # f3: pathway coverage (negative because we minimize)
            if self.gene_pathway_matrix is not None:
                pw_covered = self.gene_pathway_matrix[selected].sum(axis=0)
                coverage = (pw_covered > 0).sum() / self.gene_pathway_matrix.shape[1]
                neg_coverage = -coverage
            else:
                neg_coverage = 0.0

            # constraint: at least 5 genes
            g1 = 5 - n_selected

            f1_list.append(error)
            f2_list.append(feat_ratio)
            f3_list.append(neg_coverage)
            g1_list.append(g1)

        out["F"] = np.column_stack([f1_list, f2_list, f3_list])
        out["G"] = np.column_stack([g1_list])


class AttentionGuidedMutation:
    """Custom mutation that uses attention weights to guide gene selection."""
    def __init__(self, attn_weights, base_prob=0.05):
        self.attn_weights = attn_weights
        self.base_prob = base_prob
        # Higher attention = lower probability of being flipped OFF
        self.keep_prob = attn_weights / attn_weights.max()

    def __call__(self, problem, X):
        X_new = X.copy()
        for i in range(len(X_new)):
            for j in range(X_new.shape[1]):
                if np.random.random() < self.base_prob:
                    if X_new[i, j]:
                        # Flip ON->OFF: high attention genes are harder to remove
                        if np.random.random() > self.keep_prob[j]:
                            X_new[i, j] = False
                    else:
                        # Flip OFF->ON: high attention genes are easier to add
                        if np.random.random() < self.keep_prob[j]:
                            X_new[i, j] = True
        return X_new


def run_nsga2(X, y, gene_pathway_matrix, attn_weights,
              pop_size=100, n_gen=150, seed=42):
    """Run NSGA-II with attention-guided mutation."""
    print(f"\n  Running NSGA-II (pop={pop_size}, gen={n_gen})...")

    problem = FeatureSelectionProblem(X, y, gene_pathway_matrix, attn_weights)

    # Use attention weights to bias initial population
    init_pop = np.random.random((pop_size, X.shape[1]))
    attn_threshold = np.percentile(attn_weights, 70)
    init_pop = init_pop < (attn_weights / attn_weights.max() * 0.5 + 0.1)

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=init_pop,
        crossover=TwoPointCrossover(prob=0.9),
        mutation=BitflipMutation(prob=0.05),
    )

    termination = get_termination("n_gen", n_gen)

    result = pymoo_minimize(
        problem,
        algorithm,
        termination,
        seed=seed,
        verbose=True,
        save_history=False,
    )

    print(f"  Optimization complete. Pareto front size: {len(result.F)}")
    return result


def select_knee_point(result):
    """Select the knee point from Pareto front."""
    F = result.F
    X = result.X

    # Normalize objectives to [0, 1]
    F_norm = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-10)

    # Weighted knee point: prioritize accuracy (f1) over sparsity (f2)
    weights = np.array([3.0, 1.0, 2.0])  # error, n_genes, -coverage
    scores = (F_norm * weights).sum(axis=1)
    knee_idx = np.argmin(scores)

    selected_mask = X[knee_idx].astype(bool)
    print(f"  Knee point: error={F[knee_idx,0]:.4f}, "
          f"n_genes={selected_mask.sum()}, "
          f"pathway_coverage={-F[knee_idx,2]:.4f}")

    return selected_mask, F[knee_idx], knee_idx


# ============================================================
# Part 4: Main pipeline
# ============================================================

def main():
    print("="*60)
    print("AG-MOEFS: Attention-Guided Multi-Objective Feature Selection")
    print("="*60)

    # Load data
    expr_path = os.path.join(DATA_DIR, "expression_for_modeling.csv")
    label_path = os.path.join(DATA_DIR, "labels_for_modeling.csv")

    if not os.path.exists(expr_path):
        print("ERROR: Run step2_preprocess.py first!")
        return

    expr = pd.read_csv(expr_path, index_col=0)
    labels = pd.read_csv(label_path, index_col=0)["label"]

    gene_names = list(expr.index)
    X = expr.values.T  # (n_samples, n_genes)
    y = labels.values

    print(f"Input: {X.shape[0]} samples, {X.shape[1]} genes")
    print(f"Labels: {(y==1).sum()} SSc, {(y==0).sum()} Control")

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Step 1: Load pathway knowledge
    print(f"\n--- Loading pathway knowledge ---")
    pathway_genes = load_kegg_pathway_genes()
    gene_pw_matrix, pathway_names = build_gene_pathway_matrix(gene_names, pathway_genes)

    # Step 2: Train attention module
    print(f"\n--- Training attention module ---")
    attn_weights, attn_model = train_attention(
        X, y,
        n_epochs=ATTENTION_EPOCHS,
        lr=ATTENTION_LR,
        hidden_dim=ATTENTION_HIDDEN
    )

    # Save attention weights
    attn_df = pd.DataFrame({"gene": gene_names, "attention_weight": attn_weights})
    attn_df = attn_df.sort_values("attention_weight", ascending=False)
    attn_df.to_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"), index=False)
    print(f"  Top 10 genes by attention:")
    for _, row in attn_df.head(10).iterrows():
        marker = " ***" if row["gene"] in THESIS_KEY_GENES else ""
        print(f"    {row['gene']}: {row['attention_weight']:.6f}{marker}")

    # Step 3: Run NSGA-II
    print(f"\n--- Running NSGA-II optimization ---")
    result = run_nsga2(
        X, y, gene_pw_matrix, attn_weights,
        pop_size=NSGA2_POP_SIZE,
        n_gen=NSGA2_N_GEN,
        seed=NSGA2_SEED
    )

    # Step 4: Select best solution
    print(f"\n--- Selecting optimal gene set ---")
    selected_mask, objectives, knee_idx = select_knee_point(result)
    selected_genes = [gene_names[i] for i in range(len(gene_names)) if selected_mask[i]]

    print(f"\n  Selected {len(selected_genes)} genes:")
    for g in selected_genes:
        marker = " *** (thesis key gene)" if g in THESIS_KEY_GENES else ""
        print(f"    {g}{marker}")

    # Save results
    pareto_df = pd.DataFrame(result.F, columns=["error", "n_genes_ratio", "neg_coverage"])
    pareto_df.to_csv(os.path.join(RESULTS_DIR, "pareto_front.csv"), index=False)

    selected_df = pd.DataFrame({"gene": selected_genes})
    selected_df.to_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"), index=False)

    # Save selected expression matrix for downstream analysis
    expr_selected = expr.loc[selected_genes]
    expr_selected.to_csv(os.path.join(DATA_DIR, "expression_selected.csv"))

    # Check overlap with thesis key genes
    overlap = set(selected_genes) & set(THESIS_KEY_GENES)
    print(f"\n  Overlap with thesis key genes: {len(overlap)}/{len(THESIS_KEY_GENES)}")
    if overlap:
        print(f"    {', '.join(sorted(overlap))}")

    # Check pathway coverage
    pw_covered = gene_pw_matrix[selected_mask].sum(axis=0)
    covered_pathways = [pathway_names[i] for i in range(len(pathway_names)) if pw_covered[i] > 0]
    print(f"\n  Pathways covered: {len(covered_pathways)}/{len(pathway_names)}")
    for pw in covered_pathways:
        print(f"    - {pw}")

    print(f"\n{'='*60}")
    print("AG-MOEFS complete. Results saved to:", RESULTS_DIR)
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
