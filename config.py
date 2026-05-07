"""
Project configuration: paths, GEO accessions, parameters.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")

for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)

# GEO datasets
GEO_DATASETS = {
    "GSE95065": {
        "platform": "RNA-seq",
        "description": "SSc skin biopsy RNA-seq, SSc vs healthy controls",
    },
    "GSE76886": {
        "platform": "microarray",
        "description": "SSc skin microarray, dcSSc/lcSSc/healthy",
    },
    "GSE58095": {
        "platform": "microarray",
        "description": "SSc skin microarray, large cohort with subtypes",
    },
}

# DEG thresholds
PVALUE_THRESHOLD = 0.05
LOGFC_THRESHOLD = 1.0

# NSGA-II parameters
NSGA2_POP_SIZE = 200
NSGA2_N_GEN = 300
NSGA2_SEED = 42

# Attention module
ATTENTION_LR = 0.001
ATTENTION_EPOCHS = 50
ATTENTION_HIDDEN = 64

# Cross-validation
N_FOLDS = 5
RANDOM_STATE = 42

# SSc-related KEGG pathways (manually curated from doctoral thesis)
SSC_KEGG_PATHWAYS = {
    "hsa04330": "Notch signaling pathway",
    "hsa04350": "TGF-beta signaling pathway",
    "hsa04310": "Wnt signaling pathway",
    "hsa04370": "VEGF signaling pathway",
    "hsa04151": "PI3K-Akt signaling pathway",
    "hsa04010": "MAPK signaling pathway",
    "hsa04064": "NF-kappa B signaling pathway",
    "hsa04668": "TNF signaling pathway",
    "hsa04630": "JAK-STAT signaling pathway",
    "hsa04110": "Cell cycle",
    "hsa04210": "Apoptosis",
    "hsa04510": "Focal adhesion",
    "hsa04512": "ECM-receptor interaction",
    "hsa04060": "Cytokine-cytokine receptor interaction",
    "hsa04620": "Toll-like receptor signaling pathway",
}

# Key genes from doctoral thesis (GTF2I-SIRT1-Notch axis)
THESIS_KEY_GENES = [
    "GTF2I", "SIRT1", "NOTCH1", "NOTCH2", "NOTCH3",
    "HEY1", "HEY2", "HES1", "JAG1", "JAG2", "DLL1", "DLL4",
    "TGFB1", "TGFB2", "SMAD2", "SMAD3", "SMAD4",
    "COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2",
    "VEGFA", "FLT1", "KDR",
]
