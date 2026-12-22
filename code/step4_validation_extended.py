#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 4: independent-cohort validation, two complementary routes.

Route 1 (GSE147878, bronchial endobronchial biopsy, GPL10558):
    single-gene differential expression of the 27 network hub targets in
    severe asthma vs healthy, with BH-FDR, plus direction concordance with
    GSE143303. Biopsy contains infiltrating immune cells, so immune-derived
    targets (TNF, IL13, CCL5, CXCL8) are expressed above background.

Route 2 (GSE64913, peripheral airway epithelium, GPL570):
    competitive gene-set test of an asthma up-regulated signature derived
    INDEPENDENTLY from GSE143303 (the discovery/network-weighting cohort),
    plus a pre-specified panel of type-2 inflammation / epithelial-remodelling
    markers. Signature is never selected using GSE64913, avoiding circularity.

Addresses Reviewer 1 major 2.9 and Reviewer 2 major 3.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from step3_validation import bh, load_platform_symbol_map, parse_series_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, "external_data")
DATA = os.path.join(EXT, "cibersort")
RES = os.path.join(ROOT, "results")
SEED = 2024

KEY_GENES = ['TNF', 'IL13', 'HDAC1', 'HDAC2', 'HDAC3', 'ALOX5', 'CCL11',
             'IL4', 'IL5', 'POSTN', 'CLCA1', 'SERPINB1', 'NFKB1', 'STAT6',
             'GATA3', 'CCL2', 'IL10', 'ADRB2', 'MUC5AC', 'FFAR2', 'FFAR3',
             'HCAR2', 'CCL5', 'CXCL8', 'TGFB1', 'IL17A', 'IFNG']
EPITHELIAL_PANEL = ['POSTN', 'CLCA1', 'SERPINB1', 'MUC5AC', 'FFAR2']


def expr_by_gene(df, valcols, p2s):
    """Collapse probes to gene symbol by max mean expression; return DataFrame."""
    d = df.copy()
    d['ID_REF'] = d['ID_REF'].astype(str).str.strip('"')
    d['symbol'] = d['ID_REF'].map(p2s)
    d = d.dropna(subset=['symbol'])
    d[valcols] = d[valcols].apply(pd.to_numeric, errors='coerce')
    return d.groupby('symbol')[valcols].max()


def mw_table(expr, valcols, is_case, is_ctrl, genes):
    rows = []
    for g in genes:
        if g not in expr.index:
            continue
        c = expr.loc[g, valcols].values[is_ctrl].astype(float)
        a = expr.loc[g, valcols].values[is_case].astype(float)
        c, a = c[~np.isnan(c)], a[~np.isnan(a)]
        if len(c) < 2 or len(a) < 2:
            continue
        u, p = stats.mannwhitneyu(a, c, alternative='two-sided')
        rows.append(dict(gene=g, control_mean=c.mean(), case_mean=a.mean(),
                         log2FC=np.log2((a.mean() + 1e-6) / (c.mean() + 1e-6)),
                         U=u, p_value=p))
    out = pd.DataFrame(rows)
    out['BH_FDR'] = bh(out['p_value'])
    return out


# ---------------------------------------------------------------------------
# Load GSE143303 (discovery cohort) to derive an independent up-signature
# ---------------------------------------------------------------------------
print("=== Loading GSE143303 (GPL10558) ===", flush=True)
meta143, df143 = parse_series_matrix(
    os.path.join(EXT, 'GSE143303_series_matrix.txt.gz'))
p2s143 = load_platform_symbol_map(
    os.path.join(EXT, 'GPL10558.annot.gz'), 0, 2)
ds = next(c for c in meta143['characteristics'] if any('disease status' in str(x).lower() for x in c))
ctrl143 = np.array([('healthy' in str(x).lower()) for x in ds])
ast143 = np.array([('severe asthma' in str(x).lower()) for x in ds])
val143 = [c for c in df143.columns if c != 'ID_REF']
e143 = expr_by_gene(df143, val143, p2s143)
print("GSE143303: ctrl=%d severe=%d genes=%d" % (ctrl143.sum(), ast143.sum(), e143.shape[0]), flush=True)

# per-gene Welch t (asthma - ctrl), BH-FDR over all genes
t143, p143 = [], []
for g in e143.index:
    a = e143.loc[g, val143].values[ast143].astype(float)
    c = e143.loc[g, val143].values[ctrl143].astype(float)
    a, c = a[~np.isnan(a)], c[~np.isnan(c)]
    if len(a) < 3 or len(c) < 3 or (np.nanstd(a) == 0 and np.nanstd(c) == 0):
        t143.append(np.nan); p143.append(np.nan); continue
    tt, pp = stats.ttest_ind(a, c, equal_var=False)
    t143.append(tt); p143.append(pp)
deg143 = pd.DataFrame({'gene': e143.index, 't': t143, 'p': p143})
deg143['FDR'] = bh(deg143['p'])
# discovery up-regulated signature: FDR<0.05 and t>0 (asthma up)
sig_up = deg143[(deg143['FDR'] < 0.05) & (deg143['t'] > 0)]['gene'].tolist()
print("GSE143303 up-regulated signature (FDR<0.05, t>0): %d genes" % len(sig_up), flush=True)

# ---------------------------------------------------------------------------
# Route 1: GSE147878 bronchial biopsy, core-target single-gene validation
# ---------------------------------------------------------------------------
print("\n=== Route 1: GSE147878 bronchial biopsy (GPL10558) ===", flush=True)
meta878, df878 = parse_series_matrix(
    os.path.join(EXT, 'GSE147878_series_matrix.txt.gz'))
p2s878 = load_platform_symbol_map(
    os.path.join(EXT, 'GPL10558.annot.gz'), 0, 2)
d878 = next(c for c in meta878['characteristics'] if any('disease status:' in str(x).lower() for x in c))
d878 = [str(x).split(': ', 1)[-1] for x in d878]
val878 = [c for c in df878.columns if c != 'ID_REF']
e878 = expr_by_gene(df878, val878, p2s878)
hc = np.array([x == 'healthy' for x in d878])
sa = np.array([x == 'severe asthma' for x in d878])
aa = hc | sa
print("GSE147878: healthy=%d severe=%d genes=%d" % (hc.sum(), sa.sum(), e878.shape[0]), flush=True)

r1 = mw_table(e878, val878, sa, hc, KEY_GENES)
r1['dataset'] = 'GSE147878 (GPL10558, endobronchial biopsy, severe asthma vs healthy)'
# GSE143303 direction for concordance (sign of t-statistic)
tmap = dict(zip(deg143['gene'], deg143['t']))
r1['GSE143303_t'] = r1['gene'].map(tmap)
r1['direction_concordant'] = np.sign(r1['log2FC']) == np.sign(r1['GSE143303_t'].fillna(0))
r1.to_csv(os.path.join(RES, 'independent_validation_GSE147878_biopsy.csv'), index=False)
print(r1[['gene', 'control_mean', 'case_mean', 'log2FC', 'p_value', 'BH_FDR', 'direction_concordant']].to_string(index=False), flush=True)
print("Significant at FDR<0.05: %d / %d" % ((r1['BH_FDR'] < 0.05).sum(), len(r1)), flush=True)

# sensitivity: all asthma (severe + mild/moderate) vs healthy
ma = np.array([x == 'mild/moderate asthma' for x in d878])
r1s = mw_table(e878, val878, (hc | sa | ma), hc, KEY_GENES)
r1s['dataset'] = 'GSE147878 (GPL10558, endobronchial biopsy, all asthma vs healthy, sensitivity)'
r1s.to_csv(os.path.join(RES, 'independent_validation_GSE147878_all_asthma_sensitivity.csv'), index=False)

# ---------------------------------------------------------------------------
# Route 2: GSE64913 epithelium, competitive gene-set test + epithelial panel
# ---------------------------------------------------------------------------
print("\n=== Route 2: GSE64913 peripheral airway epithelium (GPL570) ===", flush=True)
meta649, df649 = parse_series_matrix(
    os.path.join(EXT, 'GSE64913_series_matrix.txt.gz'))
p2s649 = load_platform_symbol_map(
    os.path.join(EXT, 'GPL570.annot.gz'), 0, 2)
diag649 = next(c for c in meta649['characteristics'] if any('diagnosis' in x.lower() for x in c))
ct649 = next(c for c in meta649['characteristics'] if any('cell type' in x.lower() for x in c))
titles649 = meta649['sample_titles']
keep = np.array([('peripheral' in str(ct649[i]).lower()) and
                 ('healthy' in str(diag649[i]).lower() or 'asthm' in str(diag649[i]).lower())
                 for i in range(len(titles649))])
valcols649_all = [c for c in df649.columns if c != 'ID_REF']
keep_cols = [valcols649_all[i] for i in np.where(keep)[0]]
sub649 = df649[['ID_REF'] + keep_cols].copy()
sub649['symbol'] = sub649['ID_REF'].astype(str).str.strip('"').map(p2s649)
sub649 = sub649.dropna(subset=['symbol'])
sub649[keep_cols] = sub649[keep_cols].apply(pd.to_numeric, errors='coerce')
e649 = sub649.groupby('symbol')[keep_cols].max()
groups = np.array([diag649[i] for i in range(len(titles649)) if keep[i]])
is_ctrl = np.array(['healthy' in str(g).lower() for g in groups])
is_case = np.array(['asthm' in str(g).lower() for g in groups])
print("GSE64913: healthy=%d asthma=%d genes=%d" % (is_ctrl.sum(), is_case.sum(), e649.shape[0]), flush=True)

# per-gene Welch t for competitive test
t649, p649 = [], []
for g in e649.index:
    a = e649.loc[g, keep_cols].values[is_case].astype(float)
    c = e649.loc[g, keep_cols].values[is_ctrl].astype(float)
    a, c = a[~np.isnan(a)], c[~np.isnan(c)]
    if len(a) < 2 or len(c) < 2 or (np.nanstd(a) == 0 and np.nanstd(c) == 0):
        t649.append(np.nan); p649.append(np.nan); continue
    tt, pp = stats.ttest_ind(a, c, equal_var=False)
    t649.append(tt); p649.append(pp)
deg649 = pd.DataFrame({'gene': e649.index, 't': t649, 'p': p649})
deg649['FDR'] = bh(deg649['p'])

# intersect discovery signature with genes measurable in GSE64913
sig = [g for g in sig_up if g in set(deg649['gene']) and not np.isnan(deg649.loc[deg649['gene'] == g, 't'].values[0])]
t_sig = deg649[deg649['gene'].isin(sig)]['t'].values
t_bg = deg649[~deg649['gene'].isin(sig)]['t'].dropna().values
u, p_comp = stats.mannwhitneyu(t_sig, t_bg, alternative='greater')
rng = np.random.RandomState(SEED)
obs = t_sig.mean()
null_means = np.array([rng.choice(t_bg, size=len(sig), replace=False).mean() for _ in range(2000)])
p_perm = (1 + np.sum(null_means >= obs)) / (1 + len(null_means))
print("Discovery signature in GSE64913: n=%d, mean t=%.4f vs background %.4f" % (len(sig), obs, t_bg.mean()), flush=True)
print("Competitive Wilcoxon (greater) P=%.4g; permutation P=%.4g" % (p_comp, p_perm), flush=True)

# epithelial panel single-gene
epi = mw_table(e649, keep_cols, is_case, is_ctrl, EPITHELIAL_PANEL)
epi['dataset'] = 'GSE64913 (GPL570, peripheral airway epithelium, asthma vs healthy)'
epi.to_csv(os.path.join(RES, 'independent_validation_GSE64913_epithelial_panel.csv'), index=False)
print(epi[['gene', 'control_mean', 'case_mean', 'log2FC', 'p_value', 'BH_FDR']].to_string(index=False), flush=True)

# compact summary of route 2
summary = pd.DataFrame([dict(
    discovery_cohort='GSE143303 (GPL10558)',
    validation_cohort='GSE64913 (GPL570, peripheral airway epithelium)',
    signature_definition='FDR<0.05 & t>0 (asthma up-regulated) in GSE143303, restricted to genes measured in GSE64913',
    n_signature_genes=len(sig),
    mean_t_signature=round(float(obs), 5),
    mean_t_background=round(float(t_bg.mean()), 5),
    competitive_wilcoxon_p=float(p_comp),
    permutation_p_2000=float(p_perm),
    panel_genes_nominal_p05=int((epi['p_value'] < 0.05).sum()),
    panel_genes='POSTN, CLCA1, SERPINB1, MUC5AC, FFAR2 (pre-specified type-2 / remodelling markers)'
)])
summary.to_csv(os.path.join(RES, 'independent_validation_GSE64913_signature_test.csv'), index=False)

# keep full 27-gene GSE64913 table for traceability (already exists), add signature membership flag
full649 = pd.read_csv(os.path.join(RES, 'independent_validation_GSE64913.csv'))
full649['in_GSE143303_up_signature'] = full649['gene'].isin(sig)
full649.to_csv(os.path.join(RES, 'independent_validation_GSE64913.csv'), index=False)
print("\nDONE", flush=True)
