"""
Step 2: Data preprocessing and differential expression analysis.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import quantile_transform
from config import (DATA_DIR, RESULTS_DIR, PVALUE_THRESHOLD,
                    LOGFC_THRESHOLD, GEO_DATASETS)


def load_dataset(accession):
    """Load expression matrix and labels."""
    expr_path = os.path.join(DATA_DIR, f"{accession}_expression.csv")
    label_path = os.path.join(DATA_DIR, f"{accession}_labels.csv")

    if not os.path.exists(expr_path):
        print(f"  {accession}: expression file not found, skipping.")
        return None, None

    expr = pd.read_csv(expr_path, index_col=0)
    labels = pd.read_csv(label_path, index_col=0)["label"]

    # Align samples
    common = expr.columns.intersection(labels.index)
    expr = expr[common]
    labels = labels[common]

    print(f"  {accession}: {expr.shape[0]} genes x {expr.shape[1]} samples "
          f"({(labels==1).sum()} SSc, {(labels==0).sum()} Ctrl)")
    return expr, labels


def normalize_expression(expr):
    """Log2 transform + quantile normalization."""
    # Drop rows/cols that are all NaN
    expr = expr.dropna(how="all", axis=0).dropna(how="all", axis=1)
    # Fill remaining NaN with row median
    expr = expr.T.fillna(expr.median(axis=1)).T
    # Replace inf
    expr = expr.replace([np.inf, -np.inf], np.nan)
    expr = expr.T.fillna(expr.median(axis=1)).T
    # Clip extreme values
    expr = expr.clip(lower=0)

    # Log2 transform
    expr_log = np.log2(expr + 1)
    expr_log = expr_log.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Quantile normalization
    expr_qn = pd.DataFrame(
        quantile_transform(expr_log.T, output_distribution="normal", random_state=42).T,
        index=expr_log.index,
        columns=expr_log.columns
    )
    return expr_qn


def differential_expression(expr, labels):
    """Simple t-test based DEG analysis."""
    ssc_samples = labels[labels == 1].index
    ctrl_samples = labels[labels == 0].index

    results = []
    for gene in expr.index:
        ssc_vals = expr.loc[gene, ssc_samples].values.astype(float)
        ctrl_vals = expr.loc[gene, ctrl_samples].values.astype(float)

        # Remove NaN
        ssc_vals = ssc_vals[~np.isnan(ssc_vals)]
        ctrl_vals = ctrl_vals[~np.isnan(ctrl_vals)]

        if len(ssc_vals) < 2 or len(ctrl_vals) < 2:
            continue

        t_stat, p_val = stats.ttest_ind(ssc_vals, ctrl_vals, equal_var=False)
        log_fc = np.mean(ssc_vals) - np.mean(ctrl_vals)

        results.append({
            "gene": gene,
            "logFC": log_fc,
            "t_stat": t_stat,
            "pvalue": p_val,
            "mean_ssc": np.mean(ssc_vals),
            "mean_ctrl": np.mean(ctrl_vals),
        })

    deg_df = pd.DataFrame(results)

    # Multiple testing correction (Benjamini-Hochberg)
    from statsmodels.stats.multitest import multipletests
    _, deg_df["padj"], _, _ = multipletests(deg_df["pvalue"], method="fdr_bh")

    # Sort by adjusted p-value
    deg_df = deg_df.sort_values("padj")
    return deg_df


def filter_degs(deg_df, p_thresh, logfc_thresh):
    """Filter significant DEGs."""
    sig = deg_df[
        (deg_df["padj"] < p_thresh) &
        (deg_df["logFC"].abs() > logfc_thresh)
    ].copy()
    print(f"  Significant DEGs: {len(sig)} "
          f"(up: {(sig['logFC']>0).sum()}, down: {(sig['logFC']<0).sum()})")
    return sig


def main():
    all_degs = {}
    all_expr_norm = {}
    all_labels = {}

    for accession in GEO_DATASETS:
        print(f"\n{'='*60}")
        print(f"Processing {accession}")
        print(f"{'='*60}")

        expr, labels = load_dataset(accession)
        if expr is None:
            continue

        # Normalize
        print("  Normalizing...")
        expr_norm = normalize_expression(expr)
        expr_norm.to_csv(os.path.join(DATA_DIR, f"{accession}_expression_norm.csv"))

        # DEG analysis
        print("  Running DEG analysis...")
        deg_df = differential_expression(expr_norm, labels)
        deg_df.to_csv(os.path.join(RESULTS_DIR, f"{accession}_deg_results.csv"), index=False)

        sig_degs = filter_degs(deg_df, PVALUE_THRESHOLD, LOGFC_THRESHOLD)
        sig_degs.to_csv(os.path.join(RESULTS_DIR, f"{accession}_sig_degs.csv"), index=False)

        all_degs[accession] = sig_degs
        all_expr_norm[accession] = expr_norm
        all_labels[accession] = labels

    # Find consensus DEGs across datasets
    if len(all_degs) >= 2:
        print(f"\n{'='*60}")
        print("Finding consensus DEGs across datasets")
        print(f"{'='*60}")

        gene_sets = [set(df["gene"].values) for df in all_degs.values()]
        # Genes significant in at least 2 datasets
        from collections import Counter
        gene_counts = Counter()
        for gs in gene_sets:
            gene_counts.update(gs)

        consensus = [g for g, c in gene_counts.items() if c >= 2]
        print(f"  Consensus DEGs (in >=2 datasets): {len(consensus)}")

        # If too few consensus genes, use union instead
        if len(consensus) < 500:
            all_genes = set()
            for gs in gene_sets:
                all_genes.update(gs)
            consensus = list(all_genes)
            print(f"  Using union of DEGs instead: {len(consensus)}")

        # If still too few, relax threshold
        if len(consensus) < 200:
            print("  Too few DEGs, relaxing threshold to padj<0.1, |logFC|>0.5")
            for acc, deg_df_path in [(a, os.path.join(RESULTS_DIR, f"{a}_deg_results.csv"))
                                      for a in all_degs.keys()]:
                deg_full = pd.read_csv(deg_df_path)
                relaxed = deg_full[(deg_full["padj"] < 0.1) & (deg_full["logFC"].abs() > 0.5)]
                gene_counts.update(relaxed["gene"].values)
            consensus = [g for g, c in gene_counts.items() if c >= 1]
            print(f"  After relaxation: {len(consensus)} genes")

        pd.Series(consensus).to_csv(
            os.path.join(RESULTS_DIR, "consensus_degs.csv"), index=False, header=["gene"])
        print(f"  Saved consensus DEGs to consensus_degs.csv")

    # Prepare merged dataset for downstream analysis (use largest dataset as primary)
    if all_expr_norm:
        # Pick the dataset with most samples as primary
        primary = max(all_expr_norm.keys(), key=lambda k: all_expr_norm[k].shape[1])
        print(f"\n  Primary dataset for modeling: {primary}")

        expr_primary = all_expr_norm[primary]
        labels_primary = all_labels[primary]

        # Filter to consensus genes
        if len(all_degs) >= 2:
            available = [g for g in consensus if g in expr_primary.index]
        else:
            # Single dataset: use its own DEGs
            available = list(all_degs[primary]["gene"].values)
            available = [g for g in available if g in expr_primary.index]

        expr_filtered = expr_primary.loc[available]
        print(f"  Filtered expression: {expr_filtered.shape[0]} genes x {expr_filtered.shape[1]} samples")

        expr_filtered.to_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"))
        labels_primary.to_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), header=["label"])

    print(f"\n{'='*60}")
    print("Preprocessing complete.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
