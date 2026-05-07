# AG-MOEFS: Attention-Guided Multi-Objective Evolutionary Feature Selection

Code for the paper: *AG-MOEFS: Attention-Guided Multi-Objective Evolutionary Feature Selection for Transcriptomic Biomarker Discovery in Systemic Sclerosis*

## Project Structure

```
SSc_paper/
├── config.py                  # Global configuration (paths, parameters, pathway definitions)
├── run_all.py                 # Run the full pipeline end-to-end
├── step1_download_data.py     # Download GEO datasets (GSE76886, GSE58095)
├── step2_preprocess.py        # Preprocessing, normalization, DEG analysis
├── step3_ag_moefs.py          # AG-MOEFS: attention module + NSGA-II optimization
├── step4_baselines.py         # Baseline feature selection methods
├── step5_figures_v2.py        # Generate main paper figures
├── step6_ablation.py          # Ablation study experiments
├── step7_ablation_fig.py      # Ablation study figures
├── data/                      # Downloaded and processed data
├── results/                   # Selected genes, comparison tables, Pareto front
├── figures/                   # All generated figures (PNG + PDF)
└── manuscript/                # LaTeX manuscript and references
```

## Requirements

```
python >= 3.7
numpy
pandas
scipy
scikit-learn
pymoo
torch
shap
matplotlib
seaborn
adjustText
GEOparse
```

Install all dependencies:

```bash
pip install numpy pandas scipy scikit-learn pymoo torch shap matplotlib seaborn adjustText GEOparse
```

## Quick Start

Run the full pipeline:

```bash
python run_all.py
```

Or run each step individually:

```bash
python step1_download_data.py    # ~5 min, downloads from GEO
python step2_preprocess.py       # ~2 min, preprocessing + DEG analysis
python step3_ag_moefs.py         # ~45 min, AG-MOEFS optimization
python step4_baselines.py        # ~3 min, baseline comparisons
python step5_figures_v2.py       # ~2 min, generate figures
python step6_ablation.py         # ~60 min, ablation study
python step7_ablation_fig.py     # <1 min, ablation figures
```

## Datasets

| Dataset | Samples | Platform | Role |
|---------|---------|----------|------|
| GSE76886 | 359 (319 SSc + 40 HC) | Agilent GPL6480 | Primary |
| GSE58095 | 102 (59 SSc + 43 HC) | Illumina GPL10558 | Validation |

Data are automatically downloaded from GEO by `step1_download_data.py`.

## Key Results

| Method | #Genes | SVM AUC | RF AUC | Pathways |
|--------|--------|---------|--------|----------|
| Lasso | 2 | 0.860 | 0.900 | 0/10 |
| Elastic Net | 4 | 0.879 | 0.911 | 0/10 |
| RF Importance | 52 | 0.913 | 0.953 | 0/10 |
| Boruta | 10 | 0.919 | 0.954 | 0/10 |
| **AG-MOEFS** | **67** | **0.955** | **0.961** | **9/10** |

## Citation

If you use this code, please cite:

```bibtex
@article{zhao2026agmoefs,
  title={AG-MOEFS: Attention-Guided Multi-Objective Evolutionary Feature Selection for Transcriptomic Biomarker Discovery in Systemic Sclerosis},
  author={Duan, Wenchang},
  journal={Mathematics},
  year={2026}
}
```
