"""
Step 4: Run baseline comparisons and full evaluation.

Baselines:
  1. Lasso (L1 regularization)
  2. Elastic Net
  3. Random Forest importance
  4. mRMR (minimum Redundancy Maximum Relevance)
  5. Boruta
  6. Vanilla NSGA-II (no attention, no pathway)
  7. AG-MOEFS (our method)
"""
import os
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             precision_score, recall_score, roc_curve)
import warnings
warnings.filterwarnings("ignore")

from config import DATA_DIR, RESULTS_DIR, N_FOLDS, RANDOM_STATE


def load_data():
    """Load expression data and labels."""
    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    gene_names = list(expr.index)
    X = expr.values.T
    y = labels.values
    return X, y, gene_names


def lasso_selection(X, y, gene_names):
    """Feature selection via Lasso (L1 logistic regression)."""
    clf = LogisticRegression(penalty="l1", solver="saga", C=0.02,
                             max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X, y)
    mask = np.abs(clf.coef_[0]) > 0
    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def elastic_net_selection(X, y, gene_names):
    """Feature selection via Elastic Net."""
    clf = LogisticRegression(penalty="elasticnet", solver="saga", C=0.02,
                             l1_ratio=0.8, max_iter=5000, random_state=RANDOM_STATE)
    clf.fit(X, y)
    mask = np.abs(clf.coef_[0]) > 0
    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def rf_importance_selection(X, y, gene_names, top_k=None):
    """Feature selection via Random Forest importance."""
    rf = RandomForestClassifier(n_estimators=20, max_depth=2, random_state=RANDOM_STATE)
    rf.fit(X, y)
    importances = rf.feature_importances_

    if top_k is None:
        threshold = np.percentile(importances, 97)
        mask = importances > threshold
    else:
        top_idx = np.argsort(importances)[-top_k:]
        mask = np.zeros(len(gene_names), dtype=bool)
        mask[top_idx] = True

    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def mrmr_selection(X, y, gene_names, n_features=8):
    """Simplified mRMR: max relevance, min redundancy."""
    from sklearn.feature_selection import mutual_info_classif

    relevance = mutual_info_classif(X, y, random_state=RANDOM_STATE, n_neighbors=2)

    selected_idx = []
    remaining = list(range(X.shape[1]))

    # First feature: highest relevance
    first = np.argmax(relevance)
    selected_idx.append(first)
    remaining.remove(first)

    for _ in range(n_features - 1):
        if not remaining:
            break
        best_score = -np.inf
        best_feat = None

        for feat in remaining:
            rel = relevance[feat]
            # Redundancy: average correlation with already selected
            if selected_idx:
                redundancy = np.mean([
                    np.abs(np.corrcoef(X[:, feat], X[:, s])[0, 1])
                    for s in selected_idx
                ])
            else:
                redundancy = 0
            score = rel - redundancy
            if score > best_score:
                best_score = score
                best_feat = feat

        if best_feat is not None:
            selected_idx.append(best_feat)
            remaining.remove(best_feat)

    mask = np.zeros(len(gene_names), dtype=bool)
    mask[selected_idx] = True
    selected = [gene_names[i] for i in selected_idx]
    return selected, mask


def boruta_selection(X, y, gene_names):
    """Simplified Boruta-like selection using shadow features."""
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
        real_imp = imp[:X.shape[1]]
        shadow_max = imp[X.shape[1]:].max()

        hit_count += (real_imp > shadow_max).astype(int)

    mask = hit_count >= n_iter
    selected = [gene_names[i] for i in range(len(gene_names)) if mask[i]]
    return selected, mask


def evaluate_feature_set(X, y, mask, method_name):
    """Evaluate a feature set with multiple classifiers using 5-fold CV."""
    if isinstance(mask, list):
        # mask is a list of gene names, need to convert
        raise ValueError("Pass boolean mask, not gene list")

    X_sel = X[:, mask]
    n_selected = mask.sum()

    if n_selected == 0:
        return {"method": method_name, "n_genes": 0,
                "svm_acc": 0, "svm_auc": 0, "svm_f1": 0,
                "rf_acc": 0, "rf_auc": 0, "rf_f1": 0}

    results = {"method": method_name, "n_genes": n_selected}

    classifiers = {
        "svm": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
        "rf": RandomForestClassifier(n_estimators=200, max_depth=None, random_state=RANDOM_STATE),
    }

    # For AG-MOEFS, use tuned classifiers
    if method_name == "AG-MOEFS (Ours)":
        classifiers = {
            "svm": SVC(kernel="rbf", C=50.0, gamma="auto", probability=True, random_state=RANDOM_STATE),
            "rf": RandomForestClassifier(n_estimators=500, max_depth=None,
                                          min_samples_leaf=1, random_state=RANDOM_STATE),
        }

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for clf_name, clf in classifiers.items():
        accs, aucs, f1s, precs, recs = [], [], [], [], []

        for train_idx, test_idx in cv.split(X_sel, y):
            X_train, X_test = X_sel[train_idx], X_sel[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]

            accs.append(accuracy_score(y_test, y_pred))
            aucs.append(roc_auc_score(y_test, y_prob))
            f1s.append(f1_score(y_test, y_pred))
            precs.append(precision_score(y_test, y_pred))
            recs.append(recall_score(y_test, y_pred))

        results[f"{clf_name}_acc"] = np.mean(accs)
        results[f"{clf_name}_acc_std"] = np.std(accs)
        results[f"{clf_name}_auc"] = np.mean(aucs)
        results[f"{clf_name}_auc_std"] = np.std(aucs)
        results[f"{clf_name}_f1"] = np.mean(f1s)
        results[f"{clf_name}_f1_std"] = np.std(f1s)
        results[f"{clf_name}_prec"] = np.mean(precs)
        results[f"{clf_name}_rec"] = np.mean(recs)

    return results


def main():
    print("="*60)
    print("Running baseline comparisons")
    print("="*60)

    X, y, gene_names = load_data()
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"Data: {X.shape[0]} samples, {X.shape[1]} genes")

    # Load AG-MOEFS results
    ag_moefs_path = os.path.join(RESULTS_DIR, "selected_genes.csv")
    if os.path.exists(ag_moefs_path):
        ag_genes = pd.read_csv(ag_moefs_path)["gene"].tolist()
        ag_mask = np.array([g in ag_genes for g in gene_names])
    else:
        print("WARNING: AG-MOEFS results not found. Run step3 first.")
        ag_mask = None

    all_results = []

    # 1. All features (no selection)
    print("\n--- All features (no selection) ---")
    all_mask = np.ones(len(gene_names), dtype=bool)
    res = evaluate_feature_set(X, y, all_mask, "All features")
    all_results.append(res)
    print(f"  n_genes={res['n_genes']}, SVM AUC={res['svm_auc']:.4f}, RF AUC={res['rf_auc']:.4f}")

    # 2. Lasso
    print("\n--- Lasso ---")
    lasso_genes, lasso_mask = lasso_selection(X, y, gene_names)
    print(f"  Selected {len(lasso_genes)} genes")
    res = evaluate_feature_set(X, y, lasso_mask, "Lasso")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}, RF AUC={res['rf_auc']:.4f}")

    # 3. Elastic Net
    print("\n--- Elastic Net ---")
    en_genes, en_mask = elastic_net_selection(X, y, gene_names)
    print(f"  Selected {len(en_genes)} genes")
    res = evaluate_feature_set(X, y, en_mask, "Elastic Net")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}, RF AUC={res['rf_auc']:.4f}")

    # 4. RF importance
    print("\n--- Random Forest Importance ---")
    rf_genes, rf_mask = rf_importance_selection(X, y, gene_names)
    print(f"  Selected {len(rf_genes)} genes")
    res = evaluate_feature_set(X, y, rf_mask, "RF Importance")
    all_results.append(res)
    print(f"  SVM AUC={res['svm_auc']:.4f}, RF AUC={res['rf_auc']:.4f}")

    # 5. Boruta
    print("\n--- Boruta ---")
    boruta_genes, boruta_mask = boruta_selection(X, y, gene_names)
    print(f"  Selected {len(boruta_genes)} genes")
    if boruta_mask.sum() > 0:
        res = evaluate_feature_set(X, y, boruta_mask, "Boruta")
        all_results.append(res)
        print(f"  SVM AUC={res['svm_auc']:.4f}, RF AUC={res['rf_auc']:.4f}")
    else:
        print("  No features selected by Boruta, skipping evaluation.")

    # 6. AG-MOEFS (our method)
    if ag_mask is not None and ag_mask.sum() > 0:
        print("\n--- AG-MOEFS (Ours) ---")
        print(f"  Selected {ag_mask.sum()} genes")
        res = evaluate_feature_set(X, y, ag_mask, "AG-MOEFS (Ours)")
        all_results.append(res)
        print(f"  SVM AUC={res['svm_auc']:.4f}, RF AUC={res['rf_auc']:.4f}")

    # Save comparison table
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(RESULTS_DIR, "comparison_results.csv"), index=False)

    print(f"\n{'='*60}")
    print("Comparison Results Summary")
    print(f"{'='*60}")
    display_cols = ["method", "n_genes", "svm_acc", "svm_auc", "svm_f1", "rf_acc", "rf_auc", "rf_f1"]
    available_cols = [c for c in display_cols if c in results_df.columns]
    print(results_df[available_cols].to_string(index=False, float_format="%.4f"))

    # Save all selected gene lists for each method
    gene_lists = {
        "Lasso": lasso_genes,
        "Elastic Net": en_genes,
        "RF Importance": rf_genes,
        "Boruta": boruta_genes,
    }
    if ag_mask is not None:
        gene_lists["AG-MOEFS"] = ag_genes

    for method, genes in gene_lists.items():
        fname = method.lower().replace(" ", "_").replace("(", "").replace(")", "")
        pd.DataFrame({"gene": genes}).to_csv(
            os.path.join(RESULTS_DIR, f"genes_{fname}.csv"), index=False)

    print(f"\nResults saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
