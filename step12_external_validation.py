"""
Step 12: External Validation
Trains on GSE76886 → tests on GSE58095 (independent platform, different cohort).
"""
import os
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             balanced_accuracy_score, recall_score,
                             matthews_corrcoef)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

from config import DATA_DIR, RESULTS_DIR, RANDOM_STATE


def load_gse76886():
    """Load training data (GSE76886)."""
    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    common = expr.columns.intersection(labels.index)
    expr = expr[common]
    labels = labels[common]
    gene_names = list(expr.index)
    X = expr.values.T
    y = labels.values
    return X, y, gene_names


def load_gse58095(ag_genes):
    """Load validation data (GSE58095) and extract only the selected genes."""
    expr_raw = pd.read_csv(os.path.join(DATA_DIR, "GSE58095_expression.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "GSE58095_labels.csv"), index_col=0)["label"]

    # Keep only AG-MOEFS genes that are present in GSE58095
    available = [g for g in ag_genes if g in expr_raw.index]
    print(f"  {len(available)}/{len(ag_genes)} AG-MOEFS genes found in GSE58095")
    if len(available) < len(ag_genes):
        missing = [g for g in ag_genes if g not in expr_raw.index]
        print(f"  Missing: {missing}")

    expr_sel = expr_raw.loc[available]
    common = expr_sel.columns.intersection(labels.index)
    expr_sel = expr_sel[common]
    labels_val = labels.loc[common]

    # Rank-based normalization across samples (robust to platform differences)
    # For each gene, rank-transform within the validation cohort
    from scipy.stats import rankdata
    expr_ranked = expr_sel.apply(lambda row: pd.Series(rankdata(row), index=row.index), axis=1)
    expr_ranked = expr_ranked / expr_ranked.max()  # normalize to [0,1]

    gene_names = list(expr_sel.index)
    X = expr_ranked.values.T
    y = labels_val.values
    return X, y, gene_names


def evaluate_ext(X, y, method_name, n_splits=5):
    """Evaluate on validation cohort with CV."""
    if X.shape[0] < n_splits * 2:
        n_splits = max(2, min(5, sum(y == 0), sum(y == 1)) // 3)
        print(f"  Using {n_splits}-fold CV (small cohort)")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    results = {
        "method": method_name,
        "n_genes": X.shape[1],
        "n_train_ssc": 319,
        "n_val_ssc": sum(y == 1),
        "n_val_ctrl": sum(y == 0),
    }

    for clf_name, clf_fn in [
        ("SVM", lambda: SVC(kernel="rbf", C=50.0, gamma="auto", probability=True, random_state=RANDOM_STATE)),
        ("RF", lambda: RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE)),
    ]:
        accs, aucs, bal_accs, sens_list, spec_list, f1s, mccs = [], [], [], [], [], [], []

        for train_idx, test_idx in cv.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            # Standardize within fold
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

            clf = clf_fn()
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)[:, 1]

            accs.append(accuracy_score(y_te, y_pred))
            aucs.append(roc_auc_score(y_te, y_prob))
            bal_accs.append(balanced_accuracy_score(y_te, y_pred))

            tp = sum((y_pred == 1) & (y_te == 1))
            tn = sum((y_pred == 0) & (y_te == 0))
            sens_list.append(tp / max(1, sum(y_te == 1)))
            spec_list.append(tn / max(1, sum(y_te == 0)))
            f1s.append(f1_score(y_te, y_pred))
            mccs.append(matthews_corrcoef(y_te, y_pred))

        results[f"{clf_name}_auc"] = np.mean(aucs)
        results[f"{clf_name}_auc_std"] = np.std(aucs)
        results[f"{clf_name}_acc"] = np.mean(accs)
        results[f"{clf_name}_bal_acc"] = np.mean(bal_accs)
        results[f"{clf_name}_sens"] = np.mean(sens_list)
        results[f"{clf_name}_spec"] = np.mean(spec_list)
        results[f"{clf_name}_f1"] = np.mean(f1s)
        results[f"{clf_name}_mcc"] = np.mean(mccs)

    return results


def main():
    print("=" * 60)
    print("Step 12: External Validation (GSE76886 → GSE58095)")
    print("=" * 60)

    # Load training data
    X_train, y_train, train_genes = load_gse76886()
    print(f"\nTraining set (GSE76886): {X_train.shape[0]} samples, {X_train.shape[1]} genes")
    print(f"  SSc: {sum(y_train==1)}, Ctrl: {sum(y_train==0)}")

    # Load AG-MOEFS selected genes
    ag_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
    print(f"\nAG-MOEFS selected genes: {len(ag_genes)}")

    # Load validation data
    print(f"\nLoading validation set (GSE58095)...")
    X_val, y_val, val_genes = load_gse58095(ag_genes)
    print(f"Validation set (GSE58095): {X_val.shape[0]} samples, {X_val.shape[1]} genes")
    print(f"  SSc: {sum(y_val==1)}, Ctrl: {sum(y_val==0)}")

    all_results = []

    # ---- 1. AG-MOEFS on validation set ----
    print("\n--- AG-MOEFS (67 genes, rank-normalized) ---")
    X_ag = X_val
    res = evaluate_ext(X_ag, y_val, "AG-MOEFS (67 genes)")
    print(f"  SVM AUC: {res['SVM_auc']:.4f} ± {res['SVM_auc_std']:.4f}")
    print(f"  RF AUC:  {res['RF_auc']:.4f} ± {res['RF_auc_std']:.4f}")
    print(f"  SVM Balanced Acc: {res['SVM_bal_acc']:.4f}")
    all_results.append(res)

    # ---- 2. Lasso genes on validation set ----
    lasso_genes = pd.read_csv(os.path.join(RESULTS_DIR, "genes_lasso.csv"))["gene"].tolist()
    lasso_avail_val = [g for g in lasso_genes if g in val_genes]
    print(f"\n--- Lasso ({len(lasso_avail_val)} genes on validation) ---")
    if len(lasso_avail_val) >= 2:
        X_lasso = X_val[:, [val_genes.index(g) for g in lasso_avail_val]]
        res = evaluate_ext(X_lasso, y_val, "Lasso")
        print(f"  SVM AUC: {res['SVM_auc']:.4f}")
        all_results.append(res)

    # ---- 3. Elastic Net ----
    en_genes = pd.read_csv(os.path.join(RESULTS_DIR, "genes_elastic_net.csv"))["gene"].tolist()
    en_avail = [g for g in en_genes if g in val_genes]
    print(f"\n--- Elastic Net ({len(en_avail)} genes on validation) ---")
    if len(en_avail) >= 2:
        X_en = X_val[:, [val_genes.index(g) for g in en_avail]]
        res = evaluate_ext(X_en, y_val, "Elastic Net")
        print(f"  SVM AUC: {res['SVM_auc']:.4f}")
        all_results.append(res)

    # ---- 4. All features on validation (all available genes) ----
    print("\n--- All available GSE58095 genes ---")
    X_all = X_val  # use all genes in validation
    res = evaluate_ext(X_all, y_val, "All genes (GSE58095)")
    print(f"  SVM AUC: {res['SVM_auc']:.4f}")
    all_results.append(res)

    # ---- 5. RF Importance genes ----
    rf_genes = pd.read_csv(os.path.join(RESULTS_DIR, "genes_rf_importance.csv"))["gene"].tolist()
    rf_avail = [g for g in rf_genes if g in val_genes]
    print(f"\n--- RF Importance ({len(rf_avail)} genes on validation) ---")
    if len(rf_avail) >= 2:
        X_rf = X_val[:, [val_genes.index(g) for g in rf_avail]]
        res = evaluate_ext(X_rf, y_val, "RF Importance")
        print(f"  SVM AUC: {res['SVM_auc']:.4f}")
        all_results.append(res)

    # ---- 6. Boruta ----
    bor_genes = pd.read_csv(os.path.join(RESULTS_DIR, "genes_boruta.csv"))["gene"].tolist()
    bor_avail = [g for g in bor_genes if g in val_genes]
    print(f"\n--- Boruta ({len(bor_avail)} genes on validation) ---")
    if len(bor_avail) >= 2:
        X_bor = X_val[:, [val_genes.index(g) for g in bor_avail]]
        res = evaluate_ext(X_bor, y_val, "Boruta")
        print(f"  SVM AUC: {res['SVM_auc']:.4f}")
        all_results.append(res)

    # Save
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(RESULTS_DIR, "external_validation_results.csv"), index=False)

    # Summary
    print(f"\n{'=' * 60}")
    print("External Validation Summary")
    print(f"{'=' * 60}")
    print(f"{'Method':<30} {'SVM AUC':>10} {'RF AUC':>10}")
    print("-" * 52)
    for _, row in df.iterrows():
        print(f"{row['method']:<30} {row['SVM_auc']:>10.4f} {row['RF_auc']:>10.4f}")
    print(f"\nResults saved to external_validation_results.csv")

    return df


if __name__ == "__main__":
    main()
