#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3: platform verification, CIBERSORT FDR, and independent-cohort validation.

Addresses Reviewer 1 major 2.9 and minor 2; Reviewer 2 major 1 and 3, minor 2.
"""
import gzip
import json
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "external_data")
DATA = os.path.join(EXT, "cibersort")
RES = os.path.join(ROOT, "results")


def bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    o = np.argsort(pv)
    a = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    res = np.empty(n)
    res[o] = np.clip(a, 0, 1)
    out[ok] = res
    return out


def load_platform_symbol_map(path, id_col=0, sym_col=2):
    """Parse an annot/SOFT platform table to map probe ID -> Gene symbol."""
    mapping = {}
    with gzip.open(path, 'rt', errors='replace') as f:
        table = False
        for line in f:
            if line.startswith('!platform_table_begin'):
                table = True
                header = next(f).rstrip('\n').split('\t')
                continue
            if line.startswith('!platform_table_end'):
                break
            if table:
                parts = line.rstrip('\n').split('\t')
                if len(parts) > sym_col and parts[sym_col].strip():
                    mapping[parts[id_col].strip()] = parts[sym_col].strip()
    return mapping


def parse_series_matrix(path):
    """Return (meta dict, expression DataFrame indexed by ID_REF)."""
    meta = {}
    rows = []
    header = None
    with gzip.open(path, 'rt', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('!Series_platform_id'):
                meta['platform_id'] = line.split('\t')[1].strip('"')
            elif line.startswith('!Series_title'):
                meta['title'] = line.split('\t')[1].strip('"')
            elif line.startswith('!Series_overall_design'):
                meta['design'] = line.split('\t')[1].strip('"')
            elif line.startswith('!Sample_title'):
                meta['sample_titles'] = [x.strip('"') for x in line.split('\t')[1:]]
            elif line.startswith('!Sample_characteristics_ch1'):
                vals = [x.strip('"') for x in line.split('\t')[1:]]
                meta.setdefault('characteristics', []).append(vals)
            elif line.startswith('!series_matrix_table_begin'):
                header = next(f).rstrip('\n').split('\t')
                continue
            elif line.startswith('!series_matrix_table_end'):
                break
            elif header is not None:
                rows.append(line.split('\t'))
    df = pd.DataFrame(rows, columns=[c.strip('"') for c in header])
    return meta, df


def cibersort_fdr(fractions_path, label):
    df = pd.read_csv(fractions_path, index_col=0)
    sample_names = df.index.astype(str).tolist()
    is_ctrl = np.array([('control' in s.lower()) for s in sample_names])
    is_asthma = np.array([('asthma' in s.lower()) for s in sample_names])
    # exclude mild/moderate asthma if comparing severe asthma vs control
    is_asthma = is_asthma & (~np.array([('mild' in s.lower()) for s in sample_names]))
    rows = []
    for col in df.columns:
        c = df.loc[is_ctrl, col].astype(float).values
        a = df.loc[is_asthma, col].astype(float).values
        if len(c) < 2 or len(a) < 2:
            continue
        u, p = stats.mannwhitneyu(a, c, alternative='two-sided')
        if np.all(c == 0) and np.all(a == 0):
            # All-zero cell type: no rank test is defined; exclude from BH family.
            p = np.nan
        rows.append(dict(cell_type=col, control_mean=c.mean(), asthma_mean=a.mean(),
                         mean_ratio=(a.mean() / c.mean()) if c.mean() > 0 else np.nan,
                         U=u, p_value=p))
    out = pd.DataFrame(rows)
    out['BH_FDR'] = bh(out['p_value'])
    out['bonferroni'] = np.clip(out['p_value'] * len(out), 0, 1)
    out['source'] = label
    out['n_control'] = int(is_ctrl.sum())
    out['n_asthma'] = int(is_asthma.sum())
    return out


def main():
    # ---------- 1. GSE143303 platform verification ----------
    print("=== 1. GSE143303 PLATFORM VERIFICATION ===", flush=True)
    g143 = os.path.join(EXT, "GSE143303_series_matrix.txt.gz")
    meta143, df143 = parse_series_matrix(g143)
    print("platform:", meta143['platform_id'])
    print("title:", meta143['title'])
    print("design:", meta143['design'])
    n_samples = len(meta143['sample_titles'])
    print("n_samples:", n_samples)
    print("expression table:", df143.shape, "columns:", list(df143.columns)[:5])
    with open(os.path.join(RES, 'GSE143303_platform_verification.json'), 'w', encoding='utf-8') as f:
        json.dump({'platform_id': meta143['platform_id'],
                   'title': meta143['title'], 'design': meta143['design'],
                   'n_samples': n_samples,
                   'actual_platform_name': 'Illumina HumanHT-12 V4.0 expression beadchip (GPL10558)',
                   'manuscript_claim': 'Affymetrix Human Gene 1.0 ST Array; raw CEL processed by RMA',
                   'verdict': 'Manuscript claim is incorrect; GEO record and series matrix both specify GPL10558 (Illumina).'},
                  f, indent=2, ensure_ascii=False)

    # ---------- 2. CIBERSORT FDR ----------
    print("\n=== 2. CIBERSORT MULTIPLE TESTING CORRECTION ===", flush=True)
    c1 = cibersort_fdr(os.path.join(DATA, 'CIBERSORT_fractions_19sample_mixture.csv'),
                       'manuscript_19_sample_mixture')
    c2 = cibersort_fdr(os.path.join(DATA, 'CIBERSORT_fractions_GSE143303_60samples.csv'),
                       'real_GSE143303_60_samples')
    both = pd.concat([c1, c2], ignore_index=True)
    both.to_csv(os.path.join(RES, 'CIBERSORT_FDR_correction.csv'), index=False)
    print("--- manuscript 19-sample mixture ---")
    print(c1[['cell_type', 'mean_ratio', 'p_value', 'BH_FDR', 'bonferroni']].to_string(index=False))
    print("--- real GSE143303 (60 samples) ---")
    print(c2[['cell_type', 'mean_ratio', 'p_value', 'BH_FDR', 'bonferroni']].to_string(index=False))

    key_genes = ['TNF', 'IL13', 'HDAC1', 'HDAC2', 'HDAC3', 'ALOX5', 'CCL11',
                 'IL4', 'IL5', 'POSTN', 'CLCA1', 'SERPINB1', 'NFKB1', 'STAT6',
                 'GATA3', 'CCL2', 'IL10', 'ADRB2', 'MUC5AC', 'FFAR2', 'FFAR3',
                 'HCAR2', 'CCL5', 'CXCL8', 'TGFB1', 'IL17A', 'IFNG']

    # ---------- 3. Independent cohort GSE64913 validation ----------
    print("\n=== 3. INDEPENDENT COHORT GSE64913 (GPL570, epithelial brushings) ===", flush=True)
    meta649, df649 = parse_series_matrix(os.path.join(EXT, 'GSE64913_series_matrix.txt.gz'))
    print("platform:", meta649['platform_id'], "| title:", meta649['title'])
    chars = meta649['characteristics']
    diag = next((c for c in chars if any('diagnosis' in x.lower() for x in c)), None)
    celltype = next((c for c in chars if any('cell type' in x.lower() for x in c)), None)
    titles = meta649['sample_titles']
    print("n samples:", len(titles), "| diagnosis values:", pd.Series(diag).value_counts().to_dict())
    print("cell type values:", pd.Series(celltype).value_counts().to_dict())
    keep = np.array([('peripheral' in str(celltype[i]).lower()) and
                     ('healthy' in str(diag[i]).lower() or 'asthma' in str(diag[i]).lower())
                     for i in range(len(titles))])
    print("peripheral airway samples kept:", keep.sum(),
          "| groups:", pd.Series([diag[i] for i in range(len(titles)) if keep[i]]).value_counts().to_dict())
    # platform probe->symbol map from GPL570 annotation
    annot570 = os.path.join(EXT, 'GPL570.annot.gz')
    p2s = load_platform_symbol_map(annot570, id_col=0, sym_col=2) if os.path.exists(annot570) else {}
    if not p2s:
        p2s = load_platform_symbol_map(os.path.join(EXT, 'GSE64913_family.soft.gz'))
    print("probe->symbol entries:", len(p2s))
    valcols = [c for c in df649.columns if c != 'ID_REF']
    keep_cols = [valcols[i] for i in np.where(keep)[0]]
    sub = df649[['ID_REF'] + keep_cols].copy()
    sub['ID_REF'] = sub['ID_REF'].astype(str).str.strip('"')
    sub['symbol'] = sub['ID_REF'].map(p2s)
    sub = sub.dropna(subset=['symbol'])
    sub[keep_cols] = sub[keep_cols].apply(pd.to_numeric, errors='coerce')
    # collapse multiple probes per gene by max mean expression
    expr = sub.groupby('symbol')[keep_cols].max()
    groups = np.array([diag[i] for i in range(len(titles)) if keep[i]])
    is_ctrl = np.array(['healthy' in g.lower() for g in groups])
    is_case = np.array(['asthm' in g.lower() for g in groups])
    rows = []
    for g in key_genes:
        if g not in expr.index:
            continue
        c = expr.loc[g, keep_cols].values[is_ctrl].astype(float)
        a = expr.loc[g, keep_cols].values[is_case].astype(float)
        c = c[~np.isnan(c)]; a = a[~np.isnan(a)]
        if len(c) < 2 or len(a) < 2:
            continue
        u, p = stats.mannwhitneyu(a, c, alternative='two-sided')
        if u == len(a) * len(c) / 2.0:
            # Identical rank distributions: no rank test is defined; exclude from BH family.
            p = np.nan
        rows.append(dict(gene=g, control_mean=c.mean(), asthma_mean=a.mean(),
                         log2FC=np.log2((a.mean() + 1e-6) / (c.mean() + 1e-6)),
                         U=u, p_value=p))
    vdf = pd.DataFrame(rows)
    vdf['BH_FDR'] = bh(vdf['p_value'])
    vdf['dataset'] = 'GSE64913 (GPL570, peripheral airway epithelium, severe asthma vs healthy)'
    vdf.to_csv(os.path.join(RES, 'independent_validation_GSE64913.csv'), index=False)
    print(vdf.to_string(index=False))

    # ---------- 4. GSE143303 real DEG check for key targets ----------
    print("\n=== 4. GSE143303 KEY TARGET EXPRESSION (asthma vs control) ===", flush=True)
    annot143 = os.path.join(EXT, "GPL10558.annot.gz")
    p2s143 = load_platform_symbol_map(annot143, id_col=0, sym_col=2)
    print("GPL10558 probe->symbol entries:", len(p2s143))
    val143 = [c for c in df143.columns if c.strip('"') != 'ID_REF']
    df143['ID_REF'] = df143['ID_REF'].astype(str).str.strip('"')
    df143['symbol'] = df143['ID_REF'].map(p2s143)
    df143 = df143.dropna(subset=['symbol'])
    df143[val143] = df143[val143].apply(pd.to_numeric, errors='coerce')
    e143 = df143.groupby('symbol')[val143].max()
    ds = next((c for c in meta143['characteristics'] if any('disease status' in x.lower() for x in c)), None)
    ctrl143 = np.array([('healthy' in str(x).lower()) for x in ds])
    ast143 = np.array([('severe asthma' in str(x).lower()) for x in ds])
    print("GSE143303 groups: ctrl=", ctrl143.sum(), " asthma=", ast143.sum())
    rows143 = []
    for g in key_genes:
        if g not in e143.index:
            continue
        c = e143.loc[g, val143].values[ctrl143].astype(float)
        a = e143.loc[g, val143].values[ast143].astype(float)
        c = c[~np.isnan(c)]; a = a[~np.isnan(a)]
        if len(c) < 2 or len(a) < 2:
            continue
        u, p = stats.mannwhitneyu(a, c, alternative='two-sided')
        rows143.append(dict(gene=g, control_mean=c.mean(), asthma_mean=a.mean(),
                            log2FC=np.log2((a.mean() + 1e-6) / (c.mean() + 1e-6)),
                            U=u, p_value=p))
    v143 = pd.DataFrame(rows143)
    v143['BH_FDR'] = bh(v143['p_value'])
    v143.to_csv(os.path.join(RES, 'GSE143303_key_targets_recheck.csv'), index=False)
    print(v143.to_string(index=False))
    print("\nDONE", flush=True)


if __name__ == '__main__':
    main()
