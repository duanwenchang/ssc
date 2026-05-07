"""
Step 13: Nested Cross-Validation
Outer loop: patient-level grouped CV
Inner loop: on training fold only → DEG + AG-MOEFS → evaluate on held-out fold

This proves that feature selection does NOT leak information from test set.
"""
import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.optimize import minimize as pymoo_minimize
from pymoo.termination import get_termination
from scipy import stats
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings("ignore")

from config import (DATA_DIR, RESULTS_DIR, N_FOLDS, RANDOM_STATE,
                    ATTENTION_LR, ATTENTION_EPOCHS, ATTENTION_HIDDEN,
                    SSC_KEGG_PATHWAYS)


PATHWAY_GENES = {
    "Notch signaling": ["NOTCH1","NOTCH2","NOTCH3","NOTCH4","JAG1","JAG2","DLL1","DLL3","DLL4","HES1","HES5","HEY1","HEY2","RBPJ","MAML1","ADAM17","NUMB","DTX1"],
    "TGF-beta signaling": ["TGFB1","TGFB2","TGFB3","TGFBR1","TGFBR2","SMAD2","SMAD3","SMAD4","SMAD7","BMP2","BMP4","BMPR1A","BMPR2","ACVR1","ID1","ID2","ID3"],
    "Wnt signaling": ["WNT1","WNT3A","WNT5A","WNT7A","FZD1","FZD2","LRP5","LRP6","CTNNB1","APC","AXIN1","AXIN2","GSK3B","TCF7","LEF1","DVL1","DVL2"],
    "VEGF signaling": ["VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4","NRP1","NRP2","PGF","SRC","PIK3CA","AKT1","MAPK1","MAPK3","PLA2G4A"],
    "PI3K-Akt signaling": ["PIK3CA","PIK3CB","PIK3R1","AKT1","AKT2","MTOR","PTEN","GSK3B","BAD","BCL2","MDM2","FOXO1","FOXO3","TSC1","TSC2"],
    "ECM-receptor interaction": ["COL1A1","COL1A2","COL3A1","COL4A1","COL5A1","COL6A1","FN1","LAMA1","LAMB1","ITGA1","ITGA2","ITGB1","ITGB3","CD44","SDC1","THBS1","TNC","SPP1"],
    "Cytokine-cytokine receptor": ["IL1A","IL1B","IL6","IL10","IL13","IL17A","IFNG","TNF","CXCL8","CXCL10","CXCL12","CCL2","TGFB1","CSF1","IL6R","TNFRSF1A"],
    "JAK-STAT signaling": ["JAK1","JAK2","JAK3","TYK2","STAT1","STAT3","STAT4","STAT5A","STAT5B","STAT6","SOCS1","SOCS3","IL6","IL10","IFNG"],
    "Focal adhesion": ["PTK2","SRC","ROCK1","ROCK2","RAC1","CDC42","PAK1","ACTA2","VCL","TLN1","PXN","VASP","FN1","ITGB1","ITGA5"],
    "Apoptosis": ["BAX","BAK1","BCL2","BCL2L1","CASP3","CASP8","CASP9","CYCS","APAF1","BID","XIAP","BIRC5","TP53","FAS","FASLG"],
}


def build_pathway_matrix(gene_list):
    pathways = list(PATHWAY_GENES.keys())
    matrix = np.zeros((len(gene_list), len(pathways)), dtype=int)
    g2i = {g: i for i, g in enumerate(gene_list)}
    for j, pw in enumerate(pathways):
        for gene in PATHWAY_GENES[pw]:
            if gene in g2i:
                matrix[g2i[gene], j] = 1
    return matrix, pathways


class GeneAttention(nn.Module):
    def __init__(self, n_genes, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(n_genes, hidden)
        self.fc2 = nn.Linear(hidden, n_genes)
        self.classifier = nn.Linear(n_genes, 1)

    def forward(self, x):
        attn = torch.relu(self.fc1(x))
        attn = torch.softmax(self.fc2(attn), dim=-1)
        weighted = x * attn
        out = torch.sigmoid(self.classifier(weighted))
        return out, attn


def train_attention(X, y, seed=42):
    device = torch.device("cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_t = torch.FloatTensor(X)
    y_t = torch.FloatTensor(y).unsqueeze(1)
    model = GeneAttention(X.shape[1], ATTENTION_HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=ATTENTION_LR)
    crit = nn.BCELoss()

    model.train()
    for _ in range(ATTENTION_EPOCHS):
        opt.zero_grad()
        pred, _ = model(X_t)
        loss = crit(pred, y_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, attn = model(X_t)
        return attn.mean(dim=0).cpu().numpy()


class FSProblem(Problem):
    def __init__(self, X, y, pw_mat, attn, seed=42):
        self.X = X
        self.y = y
        self.pw_mat = pw_mat
        self.attn = attn
        self.n_genes = X.shape[1]
        self.rng = np.random.default_rng(seed)
        super().__init__(n_var=self.n_genes, n_obj=3, n_constr=1, xl=0, xu=1, type_var=bool)

    def _evaluate(self, Xp, out, *args, **kwargs):
        f1, f2, f3, g1 = [], [], [], []
        for ind in Xp:
            sel = ind.astype(bool)
            n = sel.sum()
            if n < 3:
                f1.append(1.0); f2.append(1.0); f3.append(0.0); g1.append(5 - n)
                continue
            Xs = self.X[:, sel]
            try:
                cv = StratifiedKFold(n_splits=min(5, min(np.bincount(self.y))),
                                     shuffle=True, random_state=int(self.rng.integers(0, 100000)))
                from sklearn.model_selection import cross_val_score
                clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=int(self.rng.integers(0, 100000)))
                scores = cross_val_score(clf, Xs, self.y, cv=cv, scoring="accuracy")
                err = 1.0 - scores.mean()
            except:
                err = 1.0
            fr = n / self.n_genes
            if self.pw_mat is not None:
                cov = (self.pw_mat[sel].sum(axis=0) > 0).sum() / self.pw_mat.shape[1]
                ncov = -cov
            else:
                ncov = 0.0
            f1.append(err); f2.append(fr); f3.append(ncov); g1.append(5 - n)
        out["F"] = np.column_stack([f1, f2, f3])
        out["G"] = np.column_stack([g1])


def run_ag_moefs(X, y, pw_mat, attn, seed=42, pop_size=100, n_gen=50):
    """Fast AG-MOEFS for nested CV (reduced params for speed)."""
    prob = FSProblem(X, y, pw_mat, attn, seed=seed)
    rng = np.random.default_rng(seed)
    init_pop = rng.random((pop_size, X.shape[1]))
    init_pop = init_pop < (attn / (attn.max() + 1e-10) * 0.5 + 0.1)
    algo = NSGA2(pop_size=pop_size, sampling=init_pop,
                  crossover=TwoPointCrossover(prob=0.9),
                  mutation=BitflipMutation(prob=0.05))
    result = pymoo_minimize(prob, algo, get_termination("n_gen", n_gen),
                           seed=seed, verbose=False, save_history=False)
    F = result.F
    Xs = result.X
    F_norm = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-10)
    weights = np.array([3.0, 1.0, 2.0])
    scores = (F_norm * weights).sum(axis=1)
    knee = np.argmin(scores)
    return Xs[knee].astype(bool), F[knee]


def deg_analysis(X, y, p_thresh=0.05, fc_thresh=1.0):
    """DEG on training fold only."""
    ssc_idx = np.where(y == 1)[0]
    ctrl_idx = np.where(y == 0)[0]
    results = []
    for g in range(X.shape[1]):
        ssc_v = X[ssc_idx, g]
        ctrl_v = X[ctrl_idx, g]
        t, p = stats.ttest_ind(ssc_v, ctrl_v, equal_var=False)
        fc = np.mean(ssc_v) - np.mean(ctrl_v)
        results.append({"gene_idx": g, "logFC": fc, "p": p})
    df = pd.DataFrame(results)
    _, df["padj"], _, _ = multipletests(df["p"], method="fdr_bh")
    sig = df[(df["padj"] < p_thresh) & (df["logFC"].abs() > fc_thresh)]
    return set(sig["gene_idx"].tolist())


def extract_subject(meta_row):
    """Extract subject from metadata row."""
    if pd.notna(meta_row.get("subject")):
        return str(meta_row["subject"])
    title = str(meta_row.get("title", ""))
    m = re.match(r'^(MH_Norm_\d+|SScMH_\d+(?:_\d+mo)?)', title)
    if m:
        return m.group(1)
    return title


def main():
    print("=" * 60)
    print("Step 13: Nested Cross-Validation (Grouped Outer CV)")
    print("=" * 60)

    # Load data
    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    meta = pd.read_csv(os.path.join(DATA_DIR, "GSE76886_metadata.csv"), index_col=0)
    common = expr.columns.intersection(labels.index).intersection(meta.index)
    expr = expr[common]
    labels = labels.loc[common]
    meta = meta.loc[common]

    groups = np.array([extract_subject(meta.loc[s]) for s in common])

    X = expr.values.T.astype(np.float64)
    y = labels.values.astype(int)
    gene_names = list(expr.index)

    print(f"\nData: {X.shape[0]} samples, {X.shape[1]} genes")
    print(f"Groups: {len(np.unique(groups))} unique subjects")

    # Build pathway matrix
    pw_mat, pw_names = build_pathway_matrix(gene_names)

    # ---- Nested Grouped CV ----
    N_OUTER = 5
    cv = StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=RANDOM_STATE)

    fold_results = []
    fold_gene_sets = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
        print(f"\n{'='*50}")
        print(f"Fold {fold_idx + 1}/{N_OUTER} | Train: {len(train_idx)} samples, Test: {len(test_idx)} samples")
        print(f"{'='*50}")

        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Normalize within fold
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Step 1: DEG on training fold only
        print(f"  [1/4] DEG analysis on training fold...")
        deg_genes = deg_analysis(X_tr_s, y_tr)
        print(f"       {len(deg_genes)} DEGs (FDR<0.05, |logFC|>1)")

        # Filter to DEGs
        deg_idx = list(deg_genes)
        X_tr_deg = X_tr_s[:, deg_idx]
        X_te_deg = X_te_s[:, deg_idx]

        # Step 2: Train attention
        print(f"  [2/4] Training attention module...")
        attn = train_attention(X_tr_deg, y_tr, seed=RANDOM_STATE + fold_idx)

        # Step 3: AG-MOEFS on training DEGs
        print(f"  [3/4] Running AG-MOEFS on training fold...")
        pw_mat_sub = pw_mat[deg_idx] if pw_mat is not None else None
        deg_selected_mask, objectives = run_ag_moefs(
            X_tr_deg, y_tr, pw_mat_sub, attn,
            seed=RANDOM_STATE + fold_idx, pop_size=100, n_gen=50)

        # Map back to original gene indices
        selected_gene_idx = [deg_idx[i] for i in range(len(deg_idx)) if deg_selected_mask[i]]
        selected_mask_orig = np.zeros(X.shape[1], dtype=bool)
        selected_mask_orig[selected_gene_idx] = True
        selected_genes = [gene_names[i] for i in selected_gene_idx]
        fold_gene_sets.append(set(selected_genes))
        n_genes = len(selected_genes)
        print(f"       Selected {n_genes} genes | error={objectives[0]:.3f}, coverage={-objectives[2]:.1f}")

        # Step 4: Evaluate on held-out test fold (use full normalized data + selected mask)
        print(f"  [4/4] Evaluating on held-out test fold...")
        X_sel_tr = X_tr_s[:, selected_mask_orig]
        X_sel_te = X_te_s[:, selected_mask_orig]

        # SVM
        clf = SVC(kernel="rbf", C=50.0, gamma="auto", probability=True, random_state=RANDOM_STATE)
        clf.fit(X_sel_tr, y_tr)
        y_prob = clf.predict_proba(X_sel_te)[:, 1]
        y_pred = clf.predict(X_sel_te)

        auc = roc_auc_score(y_te, y_prob)
        bal_acc = balanced_accuracy_score(y_te, y_pred)
        acc = accuracy_score(y_te, y_pred)

        print(f"       SVM AUC: {auc:.4f} | Balanced Acc: {bal_acc:.4f} | Acc: {acc:.4f}")

        fold_results.append({
            "fold": fold_idx + 1,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "n_degs": len(deg_genes),
            "n_selected": n_genes,
            "auc": auc,
            "balanced_acc": bal_acc,
            "accuracy": acc,
            "coverage": -objectives[2],
        })

    # ---- Summary ----
    print(f"\n{'=' * 60}")
    print("Nested CV Results")
    print(f"{'=' * 60}")
    df = pd.DataFrame(fold_results)
    print(df.to_string(index=False))

    print(f"\nNested CV Mean SVM AUC: {df['auc'].mean():.4f} ± {df['auc'].std():.4f}")
    print(f"Nested CV Mean Balanced Acc: {df['balanced_acc'].mean():.4f} ± {df['balanced_acc'].std():.4f}")

    # Gene stability across folds
    all_genes = set()
    for gs in fold_gene_sets:
        all_genes.update(gs)
    freq = {g: sum(1 for gs in fold_gene_sets if g in gs) / N_OUTER for g in all_genes}
    stable = sorted([(g, f) for g, f in freq.items() if f >= 0.6], key=lambda x: -x[1])
    print(f"\nGenes selected in >=60% of folds ({len(stable)} genes):")
    for g, f in stable[:15]:
        print(f"  {g}: {f*100:.0f}%")

    # Compare with original 67-gene panel
    orig_genes = set(pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist())
    fold_consensus = set.intersection(*fold_gene_sets) if fold_gene_sets else set()
    overlap_with_orig = len(fold_consensus & orig_genes)
    print(f"\nFold consensus genes (selected in ALL folds): {len(fold_consensus)}")
    print(f"  Overlap with original 67-gene panel: {overlap_with_orig}/{len(orig_genes)}")
    if fold_consensus:
        print(f"  Consensus genes: {sorted(fold_consensus)}")

    df.to_csv(os.path.join(RESULTS_DIR, "nested_cv_results.csv"), index=False)

    # Save fold consensus genes
    pd.DataFrame({"gene": list(fold_consensus)}).to_csv(
        os.path.join(RESULTS_DIR, "nested_cv_consensus_genes.csv"), index=False)

    print(f"\nResults saved to nested_cv_results.csv")
    return df


if __name__ == "__main__":
    main()
