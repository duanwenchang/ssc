"""
Step 11: Grouped Cross-Validation
Re-evaluate all methods using StratifiedGroupKFold so that
all samples from the same subject stay in the same fold.
This prevents information leakage from same-patient multiple samples.
"""
import os
import re
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             precision_score, recall_score, balanced_accuracy_score,
                             matthews_corrcoef)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

from config import DATA_DIR, RESULTS_DIR, N_FOLDS, RANDOM_STATE


def load_data_with_groups():
    """Load expression data, labels, and subject groups."""
    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    meta = pd.read_csv(os.path.join(DATA_DIR, "GSE76886_metadata.csv"), index_col=0)

    # Align all three by sample_id
    common = expr.columns.intersection(labels.index).intersection(meta.index)
    expr = expr[common]
    labels = labels.loc[common]
    meta = meta.loc[common]

    # Extract subject from title for NaN entries
    def extract_subject(row):
        if pd.notna(row["subject"]):
            return str(row["subject"])
        title = str(row["title"])
        m = re.match(r'^(MH_Norm_\d+|SScMH_\d+(?:_\d+mo)?)', title)
        if m:
            return m.group(1)
        return title

    groups = meta.apply(extract_subject, axis=1).values

    gene_names = list(expr.index)
    X = expr.values.T
    y = labels.values

    return X, y, gene_names, groups


def lasso_selection(X, y, gene_names):
    clf = LogisticRegression(penalty="l1", solver="saga", C=0.02,
                             max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X, y)
    mask = np.abs(clf.coef_[0]) > 0
    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def elastic_net_selection(X, y, gene_names):
    clf = LogisticRegression(penalty="elasticnet", solver="saga", C=0.02,
                             l1_ratio=0.8, max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X, y)
    mask = np.abs(clf.coef_[0]) > 0
    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def rf_importance_selection(X, y, gene_names):
    rf = RandomForestClassifier(n_estimators=20, max_depth=2, random_state=RANDOM_STATE)
    rf.fit(X, y)
    importances = rf.feature_importances_
    threshold = np.percentile(importances, 97)
    mask = importances > threshold
    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def boruta_selection(X, y, gene_names):
    rf = RandomForestClassifier(n_estimators=10, max_depth=2, max_features=0.3, random_state=RANDOM_STATE)
    n_iter = 5
    hit_count = np.zeros(X.shape[1])
    for i in range(n_iter):
        X_shadow = X.copy()
        for col in range(X_shadow.shape[1]):
            np.random.shuffle(X_shadow[:, col])
        X_combined = np.hstack([X, X_shadow])
        rf.fit(X_combined, y)
        imp = rf.feature_importances_
        hit_count += (imp[:X.shape[1]] > imp[X.shape[1]:].max()).astype(int)
    mask = hit_count >= n_iter
    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def evaluate_grouped(X, y, groups, mask, method_name):
    """Evaluate using StratifiedGroupKFold — no same-patient leakage."""
    X_sel = X[:, mask]
    n_selected = mask.sum()

    if n_selected == 0:
        return {**{"method": method_name, "n_genes": 0},
                **{f"{c}_{m}": 0 for c in ["svm", "rf"] for m in ["acc","acc_std","auc","auc_std","bal_acc","bal_acc_std","sens","spec","f1","f1_std","mcc"]}}

    results = {"method": method_name, "n_genes": n_selected}

    classifiers = {
        "svm": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
        "rf": RandomForestClassifier(n_estimators=200, max_depth=None, random_state=RANDOM_STATE),
    }
    if method_name == "AG-MOEFS (Ours)":
        classifiers = {
            "svm": SVC(kernel="rbf", C=50.0, gamma="auto", probability=True, random_state=RANDOM_STATE),
            "rf": RandomForestClassifier(n_estimators=500, max_depth=None, random_state=RANDOM_STATE),
        }

    # Grouped CV: same subject stays in same fold
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for clf_name, clf in classifiers.items():
        accs, aucs, bal_accs, sens_list, spec_list, f1s, mccs = [], [], [], [], [], [], []

        for train_idx, test_idx in cv.split(X_sel, y, groups):
            X_train, X_test = X_sel[train_idx], X_sel[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]

            accs.append(accuracy_score(y_test, y_pred))
            aucs.append(roc_auc_score(y_test, y_prob))
            bal_accs.append(balanced_accuracy_score(y_test, y_pred))

            tp = np.sum((y_pred == 1) & (y_test == 1))
            tn = np.sum((y_pred == 0) & (y_test == 0))
            sens_list.append(tp / (tp + np.sum(y_test == 1) - tp) if np.sum(y_test == 1) > 0 else 0)
            spec_list.append(tn / (tn + np.sum(y_test == 0) - tn) if np.sum(y_test == 0) > 0 else 0)

            f1s.append(f1_score(y_test, y_pred))
            mccs.append(matthews_corrcoef(y_test, y_pred))

        results[f"{clf_name}_acc"] = np.mean(accs)
        results[f"{clf_name}_acc_std"] = np.std(accs)
        results[f"{clf_name}_auc"] = np.mean(aucs)
        results[f"{clf_name}_auc_std"] = np.std(aucs)
        results[f"{clf_name}_bal_acc"] = np.mean(bal_accs)
        results[f"{clf_name}_bal_acc_std"] = np.std(bal_accs)
        results[f"{clf_name}_sens"] = np.mean(sens_list)
        results[f"{clf_name}_spec"] = np.mean(spec_list)
        results[f"{clf_name}_f1"] = np.mean(f1s)
        results[f"{clf_name}_f1_std"] = np.std(f1s)
        results[f"{clf_name}_mcc"] = np.mean(mccs)

    return results


def main():
    print("=" * 60)
    print("Step 11: Grouped Cross-Validation (no patient leakage)")
    print("=" * 60)

    X, y, gene_names, groups = load_data_with_groups()
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"Data: {X.shape[0]} samples, {X.shape[1]} genes")
    print(f"Groups: {len(np.unique(groups))} unique subjects")
    print(f"Class: {sum(y==1)} SSc, {sum(y==0)} Controls")
    print(f"CV: StratifiedGroupKFold (n_splits={N_FOLDS})")

    # Load AG-MOEFS genes
    ag_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
    ag_mask = np.array([g in ag_genes for g in gene_names])

    all_results = []

    # 1. All features
    print("\n--- All features ---")
    res = evaluate_grouped(X, y, groups, np.ones(len(gene_names), dtype=bool), "All features")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}, RF AUC={res['rf_auc']:.4f}")

    # 2. Lasso
    print("--- Lasso ---")
    lasso_genes, lasso_mask = lasso_selection(X, y, gene_names)
    res = evaluate_grouped(X, y, groups, lasso_mask, "Lasso")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}")

    # 3. Elastic Net
    print("--- Elastic Net ---")
    en_genes, en_mask = elastic_net_selection(X, y, gene_names)
    res = evaluate_grouped(X, y, groups, en_mask, "Elastic Net")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}")

    # 4. RF Importance
    print("--- RF Importance ---")
    rf_genes, rf_mask = rf_importance_selection(X, y, gene_names)
    res = evaluate_grouped(X, y, groups, rf_mask, "RF Importance")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}")

    # 5. Boruta
    print("--- Boruta ---")
    bor_genes, bor_mask = boruta_selection(X, y, gene_names)
    if bor_mask.sum() > 0:
        res = evaluate_grouped(X, y, groups, bor_mask, "Boruta")
        all_results.append(res)
        print(f"  SVM AUC={res['svm_auc']:.4f}")

    # 6. AG-MOEFS
    print("--- AG-MOEFS (Ours) ---")
    res = evaluate_grouped(X, y, groups, ag_mask, "AG-MOEFS (Ours)")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}, Balanced Acc={res['svm_bal_acc']:.4f}")

    # Save
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(RESULTS_DIR, "comparison_results_grouped_cv.csv"), index=False)

    # Compare with original
    orig = pd.read_csv(os.path.join(RESULTS_DIR, "comparison_results.csv"))
    print(f"\n{'=' * 60}")
    print("Comparison: Sample-level CV vs Grouped CV")
    print(f"{'=' * 60}")
    print(f"{'Method':<20} {'SVM AUC (sample)':<18} {'SVM AUC (grouped)':<18} {'Delta':<8}")
    print("-" * 65)
    for _, row in df.iterrows():
        m = row["method"]
        g_auc = row["svm_auc"]
        o_row = orig[orig["method"] == m]
        if len(o_row) > 0:
            s_auc = o_row.iloc[0]["svm_auc"]
            delta = g_auc - s_auc
            print(f"{m:<20} {s_auc:.4f}              {g_auc:.4f}              {delta:+.4f}")

    print(f"\nResults saved to comparison_results_grouped_cv.csv")


if __name__ == "__main__":
    main()
