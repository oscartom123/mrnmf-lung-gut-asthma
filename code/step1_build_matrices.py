#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1: rebuild the four relation matrices from the authoritative source files,
matching the pipeline of run_upgraded_mrnmf.py used for the submitted manuscript.

All paths are relative to the repository root (auto-detected from this file).
"""
import json
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "source_tables")
OUT_DIR = ROOT
MAT_DIR = os.path.join(ROOT, "input_matrices")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(MAT_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

EVIDENCE_WEIGHTS = {'High': 1.0, 'Medium': 0.7, 'Low': 0.4}
ASTHMA_DEG_WEIGHTS = {
    'IL13': 1.5, 'TNF': 1.5, 'POSTN': 1.5, 'CLCA1': 1.5, 'SERPINB1': 1.5,
    'ALOX5': 1.5, 'CCL11': 1.5, 'IL4': 1.5, 'IL5': 1.5, 'MUC5AC': 1.5,
    'STAT3': 1.2, 'STAT6': 1.2, 'NFKB1': 1.2, 'RELA': 1.2,
    'HDAC1': 1.3, 'HDAC2': 1.3, 'HDAC3': 1.3, 'HDAC9': 1.3,
    'PTGS2': 1.2, 'NOS2': 1.2, 'ARG1': 1.2, 'ARG2': 1.2,
    'SCGB1A1': -1.5, 'SCGB3A2': -1.5, 'FFAR2': -1.5, 'FFAR3': -1.5,
    'IL10': -1.5, 'FOXP3': -1.5, 'HCAR2': -1.2, 'GPR109A': -1.2,
    'IFNG': 1.0, 'IL17A': 1.0, 'TGFB1': 1.0, 'ADRB2': 1.0,
    'GATA3': 1.0, 'TBX21': 1.0, 'RORC': 1.0, 'IL4R': 1.0,
}


def main():
    ct = pd.read_excel(os.path.join(DATA_DIR, "化合物-靶点评分.xlsx"))
    mt = pd.read_excel(os.path.join(DATA_DIR, "代谢物-靶点评分.xlsx"))
    mm = pd.read_excel(os.path.join(DATA_DIR, "菌群-代谢物.xlsx"))
    cm = pd.read_excel(os.path.join(DATA_DIR, "化合物对微生物影响分析结果.xlsx"))
    at = pd.read_excel(os.path.join(DATA_DIR, "哮喘靶点.xlsx"))

    print("=== RAW TABLE ROW COUNTS ===")
    for name, df in [('compound_target', ct), ('metabolite_target', mt),
                     ('microbe_metabolite', mm), ('compound_microbe', cm), ('asthma_targets', at)]:
        print(f"{name}: rows={len(df)}, cols={list(df.columns)}")

    compounds = sorted(set(ct['compound_name'].unique()) | set(cm['化合物名称'].unique()))
    microbes = sorted(set(mm['Microorganism'].unique()) | set(cm['微生物名称'].unique()))
    metabolites = sorted(set(mt['metabolite_name'].unique()) | set(mm['Metabolite_Name'].unique()))
    targets = sorted(set(ct['target_symbol'].unique()) | set(mt['target_symbol'].unique()))

    c2i = {c: i for i, c in enumerate(compounds)}
    b2i = {b: i for i, b in enumerate(microbes)}
    m2i = {m: i for i, m in enumerate(metabolites)}
    t2i = {t: i for i, t in enumerate(targets)}

    ct_mat = np.zeros((len(compounds), len(targets)))
    for _, row in ct.iterrows():
        c, t = row['compound_name'], row['target_symbol']
        if c in c2i and t in t2i:
            ew = EVIDENCE_WEIGHTS.get(row.get('evidence_level', 'Medium'), 0.7)
            score = row.get('ctd_score', 50) / 100.0 * ew
            ct_mat[c2i[c], t2i[t]] = max(ct_mat[c2i[c], t2i[t]], score)

    mt_mat = np.zeros((len(metabolites), len(targets)))
    for _, row in mt.iterrows():
        m, t = row['metabolite_name'], row['target_symbol']
        if m in m2i and t in t2i:
            ew = EVIDENCE_WEIGHTS.get(row.get('evidence_level', 'Medium'), 0.7)
            score = row.get('ctd_score', 50) / 100.0 * ew
            mt_mat[m2i[m], t2i[t]] = max(mt_mat[m2i[m], t2i[t]], score)

    mm_mat = np.zeros((len(microbes), len(metabolites)))
    for _, row in mm.iterrows():
        b, m = row['Microorganism'], row['Metabolite_Name']
        if b in b2i and m in m2i:
            mm_mat[b2i[b], m2i[m]] = max(mm_mat[b2i[b], m2i[m]], row.get('Confidence_Score', 0.5))

    cm_mat = np.zeros((len(compounds), len(microbes)))
    for _, row in cm.iterrows():
        c, b = row['化合物名称'], row['微生物名称']
        if c in c2i and b in b2i:
            cm_mat[c2i[c], b2i[b]] = max(cm_mat[c2i[c], b2i[b]], row.get('作用评分', 5) / 10.0)

    matrices = {
        'compound_target': ct_mat,
        'metabolite_target': mt_mat,
        'microbe_metabolite': mm_mat,
        'compound_microbe': cm_mat,
    }
    print("\n=== MATRIX DIMENSIONS / DENSITY / NONZERO ===")
    summary = []
    for name, mat in matrices.items():
        nz = int(np.count_nonzero(mat))
        dens = 100.0 * nz / mat.size
        print(f"{name}: shape={mat.shape}, nonzero={nz}, nonzero_density={dens:.4f}%, "
              f"value_min={mat[mat>0].min():.4f}, value_max={mat.max():.4f}")
        summary.append(dict(relation=name, rows=mat.shape[0], cols=mat.shape[1],
                            nonzero=nz, nonzero_density_pct=dens,
                            min_pos=float(mat[mat > 0].min()), max_val=float(mat.max())))

    # where does 39,735 / 3,735 come from?
    print("\n=== CHECKING 39,735 vs 3,735 ===")
    print("C-T raw rows:", len(ct), "| unique (compound,target) pairs:",
          len(ct[['compound_name', 'target_symbol']].drop_duplicates()),
          "| matrix nonzero:", np.count_nonzero(ct_mat))
    print("C-T evidence_level counts:", ct['evidence_level'].value_counts().to_dict())
    print("C-T unique compounds:", ct['compound_name'].nunique(),
          "unique targets:", ct['target_symbol'].nunique())

    # save
    for name, mat in matrices.items():
        np.save(os.path.join(MAT_DIR, f"{name}.npy"), mat)
    entities = {
        'compounds': compounds, 'microbes': microbes,
        'metabolites': metabolites, 'targets': targets,
        'omics_weights': {t: ASTHMA_DEG_WEIGHTS.get(t, 1.0) for t in targets},
        'deg_targets': [t for t in targets if t in ASTHMA_DEG_WEIGHTS],
    }
    with open(os.path.join(MAT_DIR, 'entities.json'), 'w', encoding='utf-8') as f:
        json.dump(entities, f, ensure_ascii=False, indent=2)
    pd.DataFrame(summary).to_csv(os.path.join(RES_DIR, 'matrix_summary.csv'), index=False)
    print("\nSaved matrices and entity lists to", MAT_DIR)


if __name__ == '__main__':
    main()
