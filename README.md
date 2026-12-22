# Reproducibility package — MR-NMF lung–gut axis study

Manuscript: *Multi-Layer Network Reconstruction and Virtual Perturbation Analysis Reveal a Lung–Gut Axis Regulatory Framework in Asthma*

This package contains the four input relation matrices, the source tables used to build them, the complete analysis scripts behind the revised results, all recomputed result tables, the GEO input data, and the reviewer correspondence. Every path is relative to the directory containing this README; no machine-specific paths are used. All scripts are executable Python implementations (not pseudocode) and were run end-to-end to generate the files in `results/`.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py --check     # verify dependencies and input files
python run_all.py             # run steps 1 -> 4 in order
```

Verified environment: Python 3.9.5, numpy 2.0.2, pandas 2.3.3, scipy 1.13.1, scikit-learn 1.6.1, openpyxl 3.1.5. Random seed 2024 throughout. End-to-end runtime on a standard laptop is about 35 minutes, dominated by step 2 (1,000 degree-preserving permutations × 4 relations, ~30 min); steps 1, 3 and 4 take under 5 minutes combined.

To additionally run the original submitted pipeline retained for traceability (requires `matplotlib`, `seaborn`, `tqdm`):

```bash
pip install matplotlib seaborn tqdm
python run_all.py --original
```

## Directory layout

| Path | Contents |
|---|---|
| `run_all.py` | One-command reproduction entry point (`--check`, default, `--original`) |
| `requirements.txt` | Pinned versions of the core dependencies |
| `dataset_metadata.json` | GEO platform/design verification, PMID correction log, CIBERSORT provenance, database versions |
| `code/step1_build_matrices.py` | Rebuilds the four relation matrices from the five source Excel tables; prints row counts, dimensions, density and the 35,000 compound–target check |
| `code/step2_benchmarks_and_stats.py` | Leakage-free 5-fold held-out benchmarks and ablations, corrected BIC, 1,000 degree-preserving permutations, threshold/aggregation sensitivity, degree-matched perturbation null, directional compound–microbiota summary, consistency checks |
| `code/step3_validation.py` | GSE143303 platform verification, CIBERSORT BH-FDR (19-sample mixture and real 60-sample GSE143303), initial GSE64913 validation, GSE143303 key-target recheck |
| `code/step4_validation_extended.py` | Two-route independent validation: Route 1 in GSE147878 bronchial biopsies; Route 2 in GSE64913 airway epithelium |
| `code/original_manifest_pipeline.py` | Original submitted pipeline, retained solely for traceability of the initial analysis and figure generation; **its evaluation scored entries used during factorization and must not be cited as predictive performance** |
| `input_matrices/` | Four matrices as `.npy` and `.csv`, plus `entities.json` (compound/microbe/metabolite/target indices and DEG weights) |
| `source_tables/` | Five original source Excel tables plus `original_Supplementary_Tables.xlsx` (the original S1–S16 workbook) |
| `external_data/` | GEO series matrices (GSE143303, GSE147878, GSE64913), GPL10558/GPL570 annotations, and `cibersort/` fraction files |
| `results/` | All recomputed CSV/JSON tables behind the revised figures, tables and response letter |
| `review_docs/` | Reviewer comments, point-by-point response, paragraph-by-paragraph revision list, and the Appendix A table list |

## Mapping to reviewer requirements

| Reviewer comment | Where it is addressed |
|---|---|
| R1 2.1 — 50 permutations / wrong null model | `step2` → `results/permutation_test_1000_degpreserving.csv` (Table S5) |
| R1 2.2 — MR-NMF objective, BIC correction | `step2` → `results/corrected_bic.csv` (Table S3); `step1` for entity coupling |
| R1 2.3 / 2.4 — data leakage, TP/TN/FP/FN, evaluation code | `step2` → `results/benchmark_ablation_cv.csv` (Table S7); evaluation code is in `step2_benchmarks_and_stats.py` |
| R1 2.5 — quantitative benchmarks | `step2` → `results/benchmark_ablation_cv.csv` (Table S7) |
| R1 2.6 — activation/inhibition | `step2` → `results/directional_cb_summary.csv` (Table S17) |
| R1 2.7 — threshold and aggregation sensitivity | `step2` → `results/cascade_threshold_sensitivity.csv` (Table S18) |
| R1 2.8 — virtual perturbation null | `step2` → `results/perturbation_null_comparison.csv` (Table S9) |
| R1 2.9 — non-independent transcriptomic use | `step3`, `step4` → `results/CIBERSORT_FDR_correction.csv` (Table S14), `results/independent_validation_GSE147878_biopsy.csv` (Table S19), `results/independent_validation_GSE64913*.csv` (Table S20) |
| R2 Major 1 — GSE143303 platform and PMID | `step3` → `results/GSE143303_platform_verification.json`; `dataset_metadata.json` |
| R2 Major 3 / Minor 3 — source code and input matrices | this package |

The four new supplementary tables (S17–S20) and the five revised existing tables (S3, S5, S7, S9, S14) are delivered as separate `.xlsx` files in `../上传补充材料/`, matching the Appendix A filenames.

## Key recomputed numbers

- Matrices: C–T 373×308 (35,000 links, 30.47%), M–T 225×308 (48,254, 69.63%), B–M 229×225 (793, 1.54%), C–B 373×229 (492, 0.58%).
- Corrected BIC ranks: k = 50 (CT), 50 (MT), 10 (BM), 40 (CB).
- Held-out-edge AUC-ROC (5-fold mean): CT 0.774, MT 0.646, BM 0.779, CB 0.889. Degree-based baseline matched or exceeded MR-NMF on three of four relations (0.780, 0.648, 0.895).
- 1,000 degree-preserving permutations: reconstruction error better than null for all four relations (BH FDR 0.0013–0.007); summed top-100 cascade scores not different from null (FDR = 1.0 for all four).
- Perturbation null: Bifidobacterium 0.439 vs 0.067 ± 0.066 (P = 0.005); Akkermansia 0.131 vs 0.228 ± 0.220 (P = 0.52).
- CIBERSORT on real GSE143303 (60 samples, BH-FDR across 22 LM22 types): resting mast cells FDR 0.006; CD4 naive T cells 0.035; Tregs 0.036; monocytes 0.035; M2 macrophages 0.035. Activated mast cells (P = 0.216, FDR = 0.398) and eosinophils (P = 0.174, FDR = 0.395) are not significant.
- Independent validation Route 1 (GSE147878, 26 measurable hub genes): HDAC2 (FDR 0.0097), CCL5 (0.0097), CXCL8 (0.0016) pass; TNF nominal (P = 0.014, FDR 0.071); 24/26 share direction with GSE143303.
- Independent validation Route 2 (GSE64913): 896-gene GSE143303-derived up-signature (826 measurable) above background by permutation (P = 0.0045) but not by competitive rank test (P = 0.18); in the pre-specified five-gene panel, POSTN (0.034), CLCA1 (0.017), FFAR2 (0.034) up in asthma; no target reaches FDR < 0.05 in the full 27-target table.
- FDR scopes: the same gene can have different FDR values in the 27-gene full table and the five-gene panel because the tested hypothesis family differs; every reported FDR states its correction family.
- GSE143303 platform: GPL10558 (Illumina HumanHT-12 V4.0), 47 severe asthma + 13 healthy biopsies; no CEL files, no RMA. Source reference: Sánchez-Ovando et al., Clin Exp Allergy 2021;51(10):1279–1294, doi:10.1111/cea.13986, PMID 34245071. The submitted PMID 31226880 was an unrelated citation and was corrected in Section 2.2 without adding a reference-list entry.

## New supplementary tables (S17–S20)

The original manuscript cites Tables S1–S16. Five of those existing tables are revised (S3, S5, S7, S9, S14) and four new tables are added, all delivered as `.xlsx` files in `../上传补充材料/` using the Appendix A filenames:

- **S17** (`Table S17 - Directional compound-microbiota interaction summary.xlsx`) — reconstructed compound–microbiota scores split by recorded promoting/inhibiting direction.
- **S18** (`Table S18 - Cascade threshold and aggregation sensitivity.xlsx`) — number of retained pathways across five thresholds and three aggregation functions.
- **S19** (`Table S19 - Independent validation in GSE147878.xlsx`; 2 sheets) — Route 1, GSE147878 bronchial biopsy, 27 pre-specified hub targets (26 measurable), severe asthma vs healthy, with BH-FDR across 26 genes and direction concordance with GSE143303; plus the all-asthma sensitivity analysis.
- **S20** (`Table S20 - Independent validation in GSE64913 and signature test.xlsx`; 4 sheets) — Route 2, GSE64913 peripheral airway epithelium, full 27-target table and pre-specified five-gene panel, plus the competitive gene-set test of the independently derived 896-gene GSE143303 up-signature and the GSE143303 key-target recheck.

## Important caveat

The original pipeline's evaluation scored the reconstructed matrix on entries used during factorization, which inflated the reported AUC values. The benchmark tables in this package use held-out edges only. The original results are retained solely for traceability and should not be cited as predictive performance.

## Data availability statement (suggested wording for deposition)

> The four input relation matrices, entity index files, analysis scripts, and README supporting the results of this study are openly available at GitHub (`https://github.com/<username>/<repo>`) and archived on Zenodo (DOI: `10.5281/zenodo.<id>`). Public transcriptomic datasets were obtained from GEO under accession numbers GSE143303, GSE147878, and GSE64913. Database versions, access dates, search parameters, and filtering thresholds are documented in Supplementary Table S16. No new primary experimental data were generated in this study.

`external_data/` contains the GEO series matrices and platform annotations for convenience; they can alternatively be downloaded directly from GEO using the accessions in `dataset_metadata.json`.
