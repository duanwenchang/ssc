"""
Ablation study for AG-MOEFS:
  Variant 1: Vanilla NSGA-II (no attention, no pathway)
  Variant 2: NSGA-II + Attention (no pathway objective)
  Variant 3: NSGA-II + Pathway (no attention)
  Variant 4: Full AG-MOEFS (attention + pathway)
"""
import os, numpy as np, pandas as pd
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
import torch, torch.nn as nn
from config import DATA_DIR, RESULTS_DIR, RANDOM_STATE
import warnings; warnings.filterwarnings("ignore")

# Load data
expr = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
gene_names = list(expr.index)
X = StandardScaler().fit_transform(expr.values.T)
y = labels.values

# Pathway matrix
pathway_genes_dict = {
    "Notch": ["NOTCH1","NOTCH2","NOTCH3","NOTCH4","JAG1","JAG2","DLL1","DLL3","DLL4","HES1","HES5","HEY1","HEY2"],
    "TGF-beta": ["TGFB1","TGFB2","TGFB3","TGFBR1","TGFBR2","SMAD2","SMAD3","SMAD4","SMAD7"],
    "Wnt": ["WNT1","WNT3A","WNT5A","FZD1","FZD2","LRP5","LRP6","CTNNB1","APC","AXIN1","GSK3B","LEF1"],
    "VEGF": ["VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4","NRP1","NRP2"],
    "PI3K-Akt": ["PIK3CA","PIK3CB","PIK3R1","AKT1","AKT2","MTOR","PTEN","GSK3B","TSC1","TSC2"],
    "ECM": ["COL1A1","COL1A2","COL3A1","COL4A1","FN1","ITGA1","ITGA2","ITGB1","ITGB3","CD44","THBS1"],
    "Cytokine": ["IL1A","IL1B","IL6","IL10","TNF","CXCL8","CXCL10","CCL2","TGFB1","IL6R"],
    "JAK-STAT": ["JAK1","JAK2","JAK3","STAT1","STAT3","STAT4","SOCS1","SOCS3","IL6","IL10"],
    "Focal adhesion": ["PTK2","SRC","ROCK1","ROCK2","RAC1","ACTA2","VCL","FN1","ITGB1","ITGA5"],
    "Apoptosis": ["BAX","BAK1","BCL2","CASP3","CASP8","CASP9","BIRC5","TP53","FAS"],
}
pathways = list(pathway_genes_dict.keys())
gene2idx = {g: i for i, g in enumerate(gene_names)}
pw_matrix = np.zeros((len(gene_names), len(pathways)), dtype=int)
for j, pw in enumerate(pathways):
    for g in pathway_genes_dict[pw]:
        if g in gene2idx:
            pw_matrix[gene2idx[g], j] = 1

# Attention weights
class GeneAttn(nn.Module):
    def __init__(self, n, h=64):
        super().__init__()
        self.fc1 = nn.Linear(n, h)
        self.fc2 = nn.Linear(h, n)
        self.cls = nn.Linear(n, 1)
    def forward(self, x):
        a = torch.softmax(self.fc2(torch.relu(self.fc1(x))), dim=-1)
        return torch.sigmoid(self.cls(x * a)), a

Xt = torch.FloatTensor(X); yt = torch.FloatTensor(y).unsqueeze(1)
model = GeneAttn(X.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=0.001)
for _ in range(50):
    opt.zero_grad(); p, a = model(Xt); nn.BCELoss()(p, yt).backward(); opt.step()
model.eval()
with torch.no_grad():
    attn_w = model(Xt)[1].mean(0).numpy()

# Problem class
class FSProblem(Problem):
    def __init__(self, use_pathway=True):
        self.use_pathway = use_pathway
        n_obj = 3 if use_pathway else 2
        super().__init__(n_var=X.shape[1], n_obj=n_obj, n_constr=1, xl=0, xu=1, type_var=bool)
    def _evaluate(self, pop, out, *args, **kwargs):
        F = []; G = []
        for ind in pop:
            sel = ind.astype(bool); ns = sel.sum()
            if ns < 3:
                row = [1.0, 1.0] + ([-0.0] if self.use_pathway else [])
                F.append(row); G.append([5-ns]); continue
            clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
            cv = StratifiedKFold(n_splits=min(5, min(np.bincount(y))), shuffle=True, random_state=42)
            try:
                err = 1.0 - cross_val_score(clf, X[:, sel], y, cv=cv, scoring="accuracy").mean()
            except: err = 1.0
            row = [err, ns / X.shape[1]]
            if self.use_pathway:
                cov = (pw_matrix[sel].sum(0) > 0).sum() / len(pathways)
                row.append(-cov)
            F.append(row); G.append([5-ns])
        out["F"] = np.array(F); out["G"] = np.array(G)

def run_variant(name, use_attn, use_pathway):
    print(f"\n--- {name} ---")
    prob = FSProblem(use_pathway=use_pathway)
    if use_attn:
        init = (np.random.random((100, X.shape[1])) < (attn_w / attn_w.max() * 0.5 + 0.1))
    else:
        init = BinaryRandomSampling()
    algo = NSGA2(pop_size=100, sampling=init,
                 crossover=TwoPointCrossover(prob=0.9),
                 mutation=BitflipMutation(prob=0.05))
    res = pymoo_minimize(prob, algo, get_termination("n_gen", 150), seed=42, verbose=False)
    # Select knee
    F = res.F; Fn = (F - F.min(0)) / (F.max(0) - F.min(0) + 1e-10)
    if use_pathway:
        w = np.array([3.0, 1.0, 2.0])
    else:
        w = np.array([2.0, 1.0])
    knee = np.argmin((Fn * w).sum(1))
    sel = res.X[knee].astype(bool)
    genes = [gene_names[i] for i in range(len(gene_names)) if sel[i]]
    # Evaluate
    Xs = X[:, sel]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    svm = SVC(kernel="rbf", C=50.0, gamma="auto", probability=True, random_state=42)
    rf = RandomForestClassifier(n_estimators=500, random_state=42)
    from sklearn.metrics import roc_auc_score, accuracy_score
    svm_aucs, rf_aucs, svm_accs, rf_accs = [], [], [], []
    for tr, te in cv.split(Xs, y):
        svm.fit(Xs[tr], y[tr]); rf.fit(Xs[tr], y[tr])
        svm_accs.append(accuracy_score(y[te], svm.predict(Xs[te])))
        rf_accs.append(accuracy_score(y[te], rf.predict(Xs[te])))
        svm_aucs.append(roc_auc_score(y[te], svm.predict_proba(Xs[te])[:,1]))
        rf_aucs.append(roc_auc_score(y[te], rf.predict_proba(Xs[te])[:,1]))
    # Pathway coverage
    pc = (pw_matrix[sel].sum(0) > 0).sum()
    r = {"Variant": name, "Attention": "Yes" if use_attn else "No",
         "Pathway Obj.": "Yes" if use_pathway else "No",
         "Genes": sel.sum(), "SVM Acc": np.mean(svm_accs), "SVM AUC": np.mean(svm_aucs),
         "RF Acc": np.mean(rf_accs), "RF AUC": np.mean(rf_aucs), "Pathways": f"{pc}/10"}
    print(f"  {sel.sum()} genes, SVM AUC={np.mean(svm_aucs):.4f}, RF AUC={np.mean(rf_aucs):.4f}, Pathways={pc}/10")
    return r

results = []
results.append(run_variant("Vanilla NSGA-II", use_attn=False, use_pathway=False))
results.append(run_variant("NSGA-II + Attention", use_attn=True, use_pathway=False))
results.append(run_variant("NSGA-II + Pathway", use_attn=False, use_pathway=True))
results.append(run_variant("Full AG-MOEFS", use_attn=True, use_pathway=True))

df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR, "ablation_results.csv"), index=False)
print(f"\n{'='*60}")
print(df.to_string(index=False))
print(f"\nSaved to {RESULTS_DIR}/ablation_results.csv")
