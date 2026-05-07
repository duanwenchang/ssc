"""
Step 1: Download GEO datasets and extract expression matrices.
"""
import os
import sys
import numpy as np
import pandas as pd
import GEOparse
from config import DATA_DIR, GEO_DATASETS

def download_geo(accession):
    """Download a GEO dataset and save expression + metadata."""
    print(f"\n{'='*60}")
    print(f"Downloading {accession}...")
    print(f"{'='*60}")

    cache_dir = os.path.join(DATA_DIR, "geo_cache")
    os.makedirs(cache_dir, exist_ok=True)

    gse = GEOparse.get_GEO(geo=accession, destdir=cache_dir, silent=True)

    # Extract sample metadata
    metadata_rows = []
    for gsm_name, gsm in gse.gsms.items():
        row = {"sample_id": gsm_name}
        row["title"] = gsm.metadata.get("title", [""])[0]
        row["source"] = gsm.metadata.get("source_name_ch1", [""])[0]
        chars = gsm.metadata.get("characteristics_ch1", [])
        for c in chars:
            if ":" in c:
                key, val = c.split(":", 1)
                row[key.strip().lower()] = val.strip()
            else:
                row[f"char_{chars.index(c)}"] = c
        metadata_rows.append(row)

    metadata = pd.DataFrame(metadata_rows)
    metadata.to_csv(os.path.join(DATA_DIR, f"{accession}_metadata.csv"), index=False)
    print(f"  Metadata: {metadata.shape[0]} samples")

    # Extract expression data
    # For microarray: use the GPL table
    # For RNA-seq: GEO may store counts differently
    if gse.gpls:
        gpl_name = list(gse.gpls.keys())[0]
        gpl = gse.gpls[gpl_name]
        print(f"  Platform: {gpl_name}")

    # Try to get expression from GSMs
    expr_frames = {}
    for gsm_name, gsm in gse.gsms.items():
        if gsm.table is not None and len(gsm.table) > 0:
            tbl = gsm.table
            if "ID_REF" in tbl.columns and "VALUE" in tbl.columns:
                tbl = tbl.set_index("ID_REF")["VALUE"]
                tbl = pd.to_numeric(tbl, errors="coerce")
                expr_frames[gsm_name] = tbl

    if expr_frames:
        expr = pd.DataFrame(expr_frames)
        expr.index.name = "probe_id"
        print(f"  Expression matrix: {expr.shape[0]} probes x {expr.shape[1]} samples")

        # Map probes to gene symbols if GPL annotation available
        if gse.gpls:
            gpl_table = gpl.table
            symbol_col = None
            for col in ["Gene Symbol", "gene_assignment", "Symbol", "GENE_SYMBOL",
                        "Gene symbol", "ORF", "GENE", "gene_symbol"]:
                if col in gpl_table.columns:
                    symbol_col = col
                    break

            if symbol_col:
                probe2gene = gpl_table.set_index("ID")[symbol_col].dropna()
                probe2gene = probe2gene[probe2gene.str.strip() != ""]
                # Some platforms have multiple genes per probe (e.g. "GENE1 /// GENE2")
                probe2gene = probe2gene.str.split(r"\s*///\s*").str[0].str.strip()
                expr["gene_symbol"] = expr.index.map(probe2gene)
                expr = expr.dropna(subset=["gene_symbol"])
                expr = expr[expr["gene_symbol"] != ""]
                # Average duplicates
                expr = expr.groupby("gene_symbol").mean()
                print(f"  After gene mapping: {expr.shape[0]} genes x {expr.shape[1]} samples")
            else:
                print(f"  WARNING: No gene symbol column found in GPL. Using probe IDs.")

        expr.to_csv(os.path.join(DATA_DIR, f"{accession}_expression.csv"))
        print(f"  Saved to {accession}_expression.csv")
    else:
        # Try supplementary files for RNA-seq data
        print(f"  No expression in GSM tables. Checking supplementary files...")
        supp_files = gse.metadata.get("supplementary_file", [])
        print(f"  Supplementary files: {supp_files}")
        # For GSE95065 (RNA-seq), data might be in supplementary
        # We'll handle this case separately
        print(f"  NOTE: You may need to manually download expression data for {accession}")
        print(f"  Check: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}")

    return metadata


def create_labels(accession, metadata):
    """Create binary labels (SSc=1, Healthy=0) from metadata."""
    labels = pd.Series(index=metadata["sample_id"], dtype=int)

    # Heuristic labeling based on common metadata patterns
    text_cols = metadata.select_dtypes(include=["object"]).columns
    all_text = metadata[text_cols].fillna("").apply(lambda x: " ".join(x).lower(), axis=1)

    for i, (idx, text) in enumerate(zip(metadata["sample_id"], all_text)):
        if any(kw in text for kw in ["scleroderma", "ssc", "systemic sclerosis",
                                      "diffuse", "limited", "dcss", "lcss",
                                      "fibrosis", "patient", "disease"]):
            labels[idx] = 1
        elif any(kw in text for kw in ["healthy", "normal", "control", "hc"]):
            labels[idx] = 0
        else:
            labels[idx] = -1  # unknown

    labels = labels[labels >= 0]
    print(f"  Labels: {(labels==1).sum()} SSc, {(labels==0).sum()} Healthy, "
          f"{(labels==-1).sum() if -1 in labels.values else 0} Unknown")

    labels.to_csv(os.path.join(DATA_DIR, f"{accession}_labels.csv"), header=["label"])
    return labels


def main():
    for accession in GEO_DATASETS:
        try:
            metadata = download_geo(accession)
            create_labels(accession, metadata)
        except Exception as e:
            print(f"\nERROR downloading {accession}: {e}")
            print(f"You may need to download manually from GEO website.")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print("Data download complete. Files saved to:", DATA_DIR)
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
