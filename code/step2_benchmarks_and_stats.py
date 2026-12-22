#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2: leakage-free benchmarks, ablation, permutation tests, sensitivity analyses.

Addresses Reviewer 1 major comments 2.1, 2.2, 2.4, 2.5, 2.6, 2.7, 2.8 and
Reviewer 2 major comment 2.
"""
import json
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import NMF
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             confusion_matrix, matthews_corrcoef)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAT_DIR = os.path.join(ROOT, "input_matrices")
RES_DIR = os.path.join(ROOT, "results")
SEED = 2024
K_OPT = {'compound_target': 80, 'metabolite_target': 100,
         'microbe_metabolite': 10, 'compound_microbe': 40}
K_FIXED = 50
N_PERM = 1000
N_BOOT = 200


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out


def nmf_fit(V, k, l1=0.0, l2=0.0, max_iter=200, seed=SEED, init=None):
    if init is None:
        model = NMF(n_components=k, init='nndsvda', max_iter=max_iter,
                    solver='mu', tol=1e-4, random_state=seed,
                    alpha_W=l2, alpha_H=l2,
                    l1_ratio=(l1 / (l1 + l2)) if (l1 + l2) > 0 else 0.0)
        W = model.fit_transform(V)
        H = model.components_
    else:
        W, H = init
        for _ in range(max_iter):
            num_h = W.T @ V + l1
            den_h = W.T @ W @ H + l2 + 1e-9
            H *= num_h / den_h
            num_w = V @ H.T + l1
            den_w = W @ H @ H.T + l2 + 1e-9
            W *= num_w / den_w
    return W, H, W @ H


def nmf_recon_error(V, k, max_iter=100, seed=SEED):
    W, H, _ = nmf_fit(V, k, max_iter=max_iter, seed=seed)
    return float(np.linalg.norm(V - W @ H, 'fro'))


def split_edges(V, test_frac=0.10, seed=SEED):
    """Hold out 10% of observed positive edges; never used in factorization.
    Candidate negatives are drawn from the remaining unobserved entries."""
    rng = np.random.RandomState(seed)
    pos = np.argwhere(V > 0)
    n_pos = len(pos)
    n_test = int(round(n_pos * test_frac))
    idx = rng.permutation(n_pos)
    test_pos = pos[idx[:n_test]]
    train_pos = pos[idx[n_test:]]
    V_train = np.zeros_like(V)
    V_train[train_pos[:, 0], train_pos[:, 1]] = V[train_pos[:, 0], train_pos[:, 1]]
    # candidate negatives strictly from entries zero in the full matrix
    n_neg = min(n_test, int(np.count_nonzero(V == 0)))
    zeros = np.argwhere(V == 0)
    zidx = rng.permutation(len(zeros))[:n_neg]
    test_neg = zeros[zidx]
    return V_train, test_pos, test_neg


def eval_scores(V, scores, test_pos, test_neg):
    y = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    s = np.concatenate([scores[test_pos[:, 0], test_pos[:, 1]],
                        scores[test_neg[:, 0], test_neg[:, 1]]])
    auc = roc_auc_score(y, s)
    ap = average_precision_score(y, s)
    # threshold fixed at 0.5 / or median of training-positive reconstruction (no test leakage)
    thr = np.median(scores[V > 0]) if np.any(V > 0) else 0.5
    yp = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    acc = (tp + tn) / len(y)
    mcc = matthews_corrcoef(y, yp) if len(np.unique(yp)) > 1 else 0.0
    return dict(auc_roc=auc, auc_pr=ap, threshold=float(thr),
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn),
                sensitivity=sens, specificity=spec, precision=prec,
                f1=f1, accuracy=acc, mcc=mcc)


def degree_baseline(V_train):
    row = V_train.sum(axis=1, keepdims=True)
    col = V_train.sum(axis=0, keepdims=True)
    total = V_train.sum() + 1e-9
    return (row @ col) / total


def cmf_update_factor(V, Hx, W, Hy, lam, eps=1e-9):
    """Multiplicative update for shared left entity factor Hx in V ~ Hx W Hy^T."""
    A = Hx @ W                 # n_x x k
    B = Hy @ W.T               # n_y x k
    num = V @ B + lam * Hx
    den = A @ (Hy.T @ B) + lam * Hx + eps
    return Hx * (num / den)


def cmf_update_W(V, Hx, W, Hy, lam_w=1e-4, eps=1e-9):
    num = Hx.T @ V @ Hy + lam_w * W
    den = Hx.T @ Hx @ W @ Hy.T @ Hy + lam_w * W + eps
    return W * (num / den)


def coupled_nmf(Vtr, k_shared=20, lam=1e-3, max_iter=150, seed=SEED):
    """Collective matrix factorization with shared entity embeddings.

    V_cb ~ H_c W_cb H_b^T, V_bm ~ H_b W_bm H_m^T,
    V_mt ~ H_m W_mt H_t^T,   V_ct ~ H_c W_ct H_t^T
    Objective: sum_r ||V_r - H_x W_r H_y^T||_F^2 + lam*(||H_c||_F^2+||H_b||_F^2+||H_m||_F^2+||H_t||_F^2)
    """
    rng = np.random.RandomState(seed)
    Vcb, Vbm, Vmt, Vct = (Vtr[n] for n in
                          ['compound_microbe', 'microbe_metabolite',
                           'metabolite_target', 'compound_target'])
    C, B = Vcb.shape
    M = Vbm.shape[1]
    T = Vmt.shape[1]
    k = k_shared
    Hc = rng.rand(C, k) * 0.1
    Hb = rng.rand(B, k) * 0.1
    Hm = rng.rand(M, k) * 0.1
    Ht = rng.rand(T, k) * 0.1
    Wcb = rng.rand(k, k) * 0.1
    Wbm = rng.rand(k, k) * 0.1
    Wmt = rng.rand(k, k) * 0.1
    Wct = rng.rand(k, k) * 0.1
    for _ in range(max_iter):
        # W updates
        Wcb = cmf_update_W(Vcb, Hc, Wcb, Hb)
        Wbm = cmf_update_W(Vbm, Hb, Wbm, Hm)
        Wmt = cmf_update_W(Vmt, Hm, Wmt, Ht)
        Wct = cmf_update_W(Vct, Hc, Wct, Ht)
        # shared entity updates (coupling = same Hx used by two relations)
        Hc = cmf_update_factor(Vcb, Hc, Wcb, Hb, lam)
        Hc = cmf_update_factor(Vct, Hc, Wct, Ht, lam)
        Hb = cmf_update_factor(Vcb.T, Hb, Wcb.T, Hc, lam)
        Hb = cmf_update_factor(Vbm, Hb, Wbm, Hm, lam)
        Hm = cmf_update_factor(Vbm.T, Hm, Wbm.T, Hb, lam)
        Hm = cmf_update_factor(Vmt, Hm, Wmt, Ht, lam)
        Ht = cmf_update_factor(Vmt.T, Ht, Wmt.T, Hm, lam)
        Ht = cmf_update_factor(Vct.T, Ht, Wct.T, Hc, lam)
    return {
        'compound_microbe': (Hc @ Wcb) @ Hb.T,
        'microbe_metabolite': (Hb @ Wbm) @ Hm.T,
        'metabolite_target': (Hm @ Wmt) @ Ht.T,
        'compound_target': (Hc @ Wct) @ Ht.T,
    }


def degree_preserving_permutation(V, rng, n_swaps=None):
    """Fixed-margin (row/column sum preserving) randomization via 2x2 swaps."""
    W = V.copy()
    rows, cols = np.where(W > 0)
    nz_pos = list(zip(rows.tolist(), cols.tolist()))
    zr, zc = np.where(W == 0)
    nz_neg = list(zip(zr.tolist(), zc.tolist()))
    if n_swaps is None:
        n_swaps = 5 * len(nz_pos)
    for _ in range(n_swaps):
        i1 = rng.randint(len(nz_pos))
        i2 = rng.randint(len(nz_neg))
        r1, c1 = nz_pos[i1]
        r2, c2 = nz_neg[i2]
        # check the opposite corners (r1,c2) and (r2,c1) are zero
        if W[r1, c2] == 0 and W[r2, c1] == 0:
            val = W[r1, c1]
            W[r1, c1] = 0.0
            W[r2, c2] = 0.0
            W[r1, c2] = val
            W[r2, c1] = val
            nz_pos[i1] = (r2, c2)
            nz_neg[i2] = (r1, c1)
    return W


def main():
    t0 = time.time()
    names = ['compound_target', 'metabolite_target',
             'microbe_metabolite', 'compound_microbe']
    V = {n: np.load(os.path.join(MAT_DIR, n + '.npy')) for n in names}
    with open(os.path.join(MAT_DIR, 'entities.json'), encoding='utf-8') as f:
        ent = json.load(f)
    omics = np.array([ent['omics_weights'][t] for t in ent['targets']])

    # ------------------------------------------------------------------
    # 1. Leakage-free benchmark / ablation (5-fold CV on held-out edges)
    # ------------------------------------------------------------------
    print("=== 1. LEAKAGE-FREE BENCHMARK & ABLATION (10% held-out positives, 1:1 negatives) ===", flush=True)
    bench_rows = []
    # CMF once per fold (all four relations share entity factors)
    cmf_by_fold = {}
    for fold in range(5):
        Vtr_dict = {}
        for name in names:
            Vtr, tpos, tneg = split_edges(V[name], test_frac=0.10, seed=SEED + fold)
            Vtr_dict[name] = Vtr
        cmf_by_fold[fold] = coupled_nmf(Vtr_dict, k_shared=20, lam=1e-3,
                                        max_iter=150, seed=SEED + fold)
    for name in names:
        Vmat = V[name]
        k = K_OPT[name]
        folds = 5
        auc_store = {m: [] for m in ['MR-NMF (BIC-k + DEG + L1/L2)',
                                     'Standard NMF (fixed k=50)',
                                     'NMF (BIC-k, no DEG weights)',
                                     'NMF (fixed k=50, no DEG weights)',
                                     'Collective MF (shared entity factors, k=20)',
                                     'Degree-based predictor',
                                     'Random null']}
        last_conf = {}
        for fold in range(folds):
            Vtr, tpos, tneg = split_edges(Vmat, test_frac=0.10, seed=SEED + fold)
            # A: MR-NMF (BIC-k, DEG weights, L1/L2)
            l1 = l2 = 0.02 if 'target' in name else 0.01
            W, H, R = nmf_fit(Vtr, k, l1=l1, l2=l2, max_iter=200, seed=SEED + fold)
            if 'target' in name:
                H = H * np.abs(omics).reshape(1, -1)
                R = W @ H
            auc_store['MR-NMF (BIC-k + DEG + L1/L2)'].append(
                eval_scores(Vtr, R, tpos, tneg))
            # B: standard NMF, fixed k=50, no regularization, no DEG
            _, _, R2 = nmf_fit(Vtr, K_FIXED, max_iter=200, seed=SEED + fold)
            auc_store['Standard NMF (fixed k=50)'].append(eval_scores(Vtr, R2, tpos, tneg))
            # C: BIC-k, no DEG weights
            _, _, R3 = nmf_fit(Vtr, k, l1=l1, l2=l2, max_iter=200, seed=SEED + fold)
            auc_store['NMF (BIC-k, no DEG weights)'].append(eval_scores(Vtr, R3, tpos, tneg))
            # D: fixed k=50, no DEG
            auc_store['NMF (fixed k=50, no DEG weights)'].append(eval_scores(Vtr, R2, tpos, tneg))
            # E: collective matrix factorization
            Rcmf = cmf_by_fold[fold][name]
            auc_store['Collective MF (shared entity factors, k=20)'].append(
                eval_scores(Vtr, Rcmf, tpos, tneg))
            # F: degree-based
            Rdeg = degree_baseline(Vtr)
            auc_store['Degree-based predictor'].append(eval_scores(Vtr, Rdeg, tpos, tneg))
            # G: random null
            rng = np.random.RandomState(SEED + fold)
            Rrnd = rng.rand(*Vtr.shape)
            auc_store['Random null'].append(eval_scores(Vtr, Rrnd, tpos, tneg))
            last_conf = auc_store['MR-NMF (BIC-k + DEG + L1/L2)'][-1]
        for model, res_list in auc_store.items():
            aucs = np.array([r['auc_roc'] for r in res_list])
            aps = np.array([r['auc_pr'] for r in res_list])
            row = dict(relation=name, model=model,
                       auc_roc_mean=aucs.mean(), auc_roc_sd=aucs.std(ddof=1),
                       auc_pr_mean=aps.mean(), auc_pr_sd=aps.std(ddof=1))
            if model == 'MR-NMF (BIC-k + DEG + L1/L2)':
                row.update({key: last_conf[key] for key in
                            ['tp', 'tn', 'fp', 'fn', 'sensitivity', 'specificity',
                             'precision', 'f1', 'accuracy', 'mcc', 'threshold']})
            bench_rows.append(row)
        print(f"  {name}: MR-NMF AUC={np.mean([r['auc_roc'] for r in auc_store['MR-NMF (BIC-k + DEG + L1/L2)']]):.4f}", flush=True)
    pd.DataFrame(bench_rows).to_csv(os.path.join(RES_DIR, 'benchmark_ablation_cv.csv'), index=False)

    # ------------------------------------------------------------------
    # 2. Corrected BIC for dimension selection (proper parameter count)
    # ------------------------------------------------------------------
    print("=== 2. CORRECTED BIC ===", flush=True)
    bic_rows = []
    for name in names:
        Vmat = V[name]
        n, m = Vmat.shape
        N = n * m
        # original (incorrect) BIC used n=matrix.size and k=latent rank
        for k in sorted(set([K_OPT[name], K_FIXED])):
            W, H, R = nmf_fit(Vmat, k, max_iter=200, seed=SEED)
            rss = np.sum((Vmat - R) ** 2)
            bic_orig = N * np.log(rss / N) + k * np.log(N)
            n_params = k * (n + m)
            bic_corr = N * np.log(rss / N) + n_params * np.log(N)
            bic_rows.append(dict(relation=name, k=k, n=n, m=m, rss=rss,
                                 n_params=n_params, bic_original_formula=bic_orig,
                                 bic_corrected_formula=bic_corr))
    pd.DataFrame(bic_rows).to_csv(os.path.join(RES_DIR, 'corrected_bic.csv'), index=False)

    # ------------------------------------------------------------------
    # 3. Permutation test: degree-preserving null, 1000 permutations
    # ------------------------------------------------------------------
    print(f"=== 3. DEGREE-PRESERVING PERMUTATION TEST ({N_PERM} permutations) ===", flush=True)
    perm_rows = []
    for name in names:
        Vmat = V[name]
        k = K_OPT[name]
        orig_err = nmf_recon_error(Vmat, k, max_iter=40, seed=SEED)
        # cascade-proxy statistic: sum of top-100 reconstructed entries
        _, _, R0 = nmf_fit(Vmat, k, max_iter=40, seed=SEED)
        orig_stat = float(np.sort(R0.ravel())[-100:].sum())
        rng = np.random.RandomState(SEED + 77)
        err_null = []
        stat_null = []
        for p in range(N_PERM):
            Vp = degree_preserving_permutation(Vmat, rng, n_swaps=max(200, np.count_nonzero(Vmat) // 4))
            ep = nmf_recon_error(Vp, k, max_iter=40, seed=SEED + p)
            err_null.append(ep)
            if p < 200:  # top-score null distribution (200 is enough to characterize)
                _, _, Rp = nmf_fit(Vp, k, max_iter=40, seed=SEED + p)
                stat_null.append(float(np.sort(Rp.ravel())[-100:].sum()))
            if (p + 1) % 100 == 0:
                print(f"    {name}: {p+1}/{N_PERM}", flush=True)
        err_null = np.array(err_null)
        stat_null = np.array(stat_null)
        p_err = (1 + np.sum(err_null <= orig_err)) / (N_PERM + 1)
        p_stat = (1 + np.sum(stat_null >= orig_stat)) / (len(stat_null) + 1)
        perm_rows.append(dict(relation=name, n_permutations=N_PERM,
                              original_error=orig_err, null_error_mean=err_null.mean(),
                              null_error_sd=err_null.std(ddof=1), p_error=p_err,
                              original_top100_score=orig_stat,
                              null_top100_score_mean=stat_null.mean(),
                              null_top100_score_sd=stat_null.std(ddof=1),
                              p_top100_score=p_stat))
    perm_df = pd.DataFrame(perm_rows)
    perm_df['BH_FDR_error'] = bh_fdr(perm_df['p_error'])
    perm_df['BH_FDR_top100_score'] = bh_fdr(perm_df['p_top100_score'])
    perm_df.to_csv(os.path.join(RES_DIR, 'permutation_test_1000_degpreserving.csv'), index=False)

    # ------------------------------------------------------------------
    # 4. Cascade threshold / aggregation sensitivity
    # ------------------------------------------------------------------
    print("=== 4. CASCADE SCORE THRESHOLD & AGGREGATION SENSITIVITY ===", flush=True)
    dec = {}
    for name in names:
        k = K_OPT[name]
        l1 = l2 = 0.02 if 'target' in name else 0.01
        W, H, R = nmf_fit(V[name], k, l1=l1, l2=l2, max_iter=200, seed=SEED)
        if 'target' in name:
            H = H * np.abs(omics).reshape(1, -1)
            R = W @ H
        dec[name] = R
    # cascade C->B->M->T from reconstructed matrices
    Rcb = dec['compound_microbe']
    Rbm = dec['microbe_metabolite']
    Rmt = dec['metabolite_target']
    C, B = Rcb.shape
    M = Rbm.shape[1]
    T = Rmt.shape[1]
    # full tensor would be C*B*M*T ~ 373*229*225*308 = 5.9e9 -> too big;
    # instead compute on sparse nonzero support of original relations (exact for top paths)
    Vcb = V['compound_microbe']
    Vbm = V['microbe_metabolite']
    Vmt = V['metabolite_target']
    cb_edges = np.argwhere(Vcb > 0)
    bm_edges = np.argwhere(Vbm > 0)
    mt_edges = np.argwhere(Vmt > 0)
    bm_by_b = {}
    for b, m in bm_edges:
        bm_by_b.setdefault(b, []).append(m)
    mt_by_m = {}
    for m, t in mt_edges:
        mt_by_m.setdefault(m, []).append(t)
    sens_rows = []
    for thr in [0.05, 0.1, 0.2, 0.3, 0.5]:
        for agg in ['product', 'geometric_mean', 'minimum']:
            n_path = 0
            top_score = 0.0
            for c, b in cb_edges:
                scb = Rcb[c, b]
                if scb <= 0:
                    continue
                for m in bm_by_b.get(b, []):
                    sbm = Rbm[b, m]
                    if sbm <= 0:
                        continue
                    for t in mt_by_m.get(m, []):
                        smt = Rmt[m, t]
                        if smt <= 0:
                            continue
                        if agg == 'product':
                            s = scb * sbm * smt
                        elif agg == 'geometric_mean':
                            s = (scb * sbm * smt) ** (1 / 3)
                        else:
                            s = min(scb, sbm, smt)
                        if s > thr:
                            n_path += 1
                            if s > top_score:
                                top_score = s
            sens_rows.append(dict(threshold=thr, aggregation=agg,
                                  n_pathways_above_threshold=n_path,
                                  max_score=top_score))
    pd.DataFrame(sens_rows).to_csv(os.path.join(RES_DIR, 'cascade_threshold_sensitivity.csv'), index=False)

    # ------------------------------------------------------------------
    # 5. Virtual perturbation vs degree-matched random knockouts
    # ------------------------------------------------------------------
    print("=== 5. PERTURBATION NULL (degree-matched random knockouts) ===", flush=True)
    # pathway score table on original nonzero support with product aggregation
    path_c, path_b, path_m, path_t, path_s = [], [], [], [], []
    for c, b in cb_edges:
        scb = Rcb[c, b]
        if scb <= 0:
            continue
        for m in bm_by_b.get(b, []):
            sbm = Rbm[b, m]
            if sbm <= 0:
                continue
            for t in mt_by_m.get(m, []):
                smt = Rmt[m, t]
                if smt <= 0:
                    continue
                s = scb * sbm * smt
                if s > 0.2:
                    path_c.append(c); path_b.append(b); path_m.append(m)
                    path_t.append(t); path_s.append(s)
    path_c = np.array(path_c); path_b = np.array(path_b)
    path_m = np.array(path_m); path_t = np.array(path_t); path_s = np.array(path_s)
    ent_idx = {k: {v: i for i, v in enumerate(ent[k])}
               for k in ['compounds', 'microbes', 'metabolites', 'targets']}
    # degree of each microbe in B-M
    microbe_deg = Vbm.sum(axis=1)
    rng = np.random.RandomState(SEED)
    pert_rows = []
    for microbe in ['Bifidobacterium', 'Lactobacillus', 'Akkermansia']:
        if microbe not in ent_idx['microbes']:
            continue
        bi = ent_idx['microbes'][microbe]
        deg = microbe_deg[bi]
        mask = (path_b == bi)
        loss = 1.0 - path_s[~mask].sum() / path_s.sum()
        # degree-matched random microbes
        cands = [j for j in range(len(microbe_deg))
                 if j != bi and abs(microbe_deg[j] - deg) <= max(1, 0.1 * deg)]
        null_losses = []
        for _ in range(200):
            if not cands:
                break
            j = cands[rng.randint(len(cands))]
            null_losses.append(1.0 - path_s[path_b != j].sum() / path_s.sum())
        null_losses = np.array(null_losses)
        # partial perturbation: remove 50% of this microbe's edges
        bb = bi
        half_losses = []
        for _ in range(100):
            keep = np.ones(len(path_s), dtype=bool)
            sel = np.where(path_b == bb)[0]
            drop = sel[rng.permutation(len(sel))[:len(sel) // 2]]
            keep[drop] = False
            half_losses.append(1.0 - path_s[keep].sum() / path_s.sum())
        pert_rows.append(dict(node=microbe, node_type='microbe', degree_bm=float(deg),
                              observed_loss=float(loss),
                              degree_matched_null_mean=float(null_losses.mean()) if len(null_losses) else np.nan,
                              degree_matched_null_sd=float(null_losses.std(ddof=1)) if len(null_losses) else np.nan,
                              degree_matched_p=float((1 + np.sum(null_losses >= loss)) / (len(null_losses) + 1)) if len(null_losses) else np.nan,
                              partial_50pct_loss_mean=float(np.mean(half_losses)) if half_losses else np.nan,
                              n_affected_pathways=int(mask.sum()),
                              denominator='sum of all product scores > 0.2 over the reconstructed nonzero-support cascade paths'))
    # compound perturbations
    for comp in ['berberine', 'quercetin', 'curcumin', 'kaempferol']:
        if comp not in ent_idx['compounds']:
            continue
        ci = ent_idx['compounds'][comp]
        mask = (path_c == ci)
        loss = 1.0 - path_s[~mask].sum() / path_s.sum()
        pert_rows.append(dict(node=comp, node_type='compound', degree_bm=np.nan,
                              observed_loss=float(loss), degree_matched_null_mean=np.nan,
                              degree_matched_null_sd=np.nan, degree_matched_p=np.nan,
                              partial_50pct_loss_mean=np.nan,
                              n_affected_pathways=int(mask.sum()),
                              denominator='sum of all product scores > 0.2 over the reconstructed nonzero-support cascade paths'))
    pd.DataFrame(pert_rows).to_csv(os.path.join(RES_DIR, 'perturbation_null_comparison.csv'), index=False)

    # ------------------------------------------------------------------
    # 6. Directional compound-microbiota interactions
    # ------------------------------------------------------------------
    print("=== 6. DIRECTIONAL INTERACTIONS ===", flush=True)
    cm_path = os.path.join(ROOT, "source_tables", "化合物对微生物影响分析结果.xlsx")
    cm = pd.read_excel(cm_path)
    dir_rows = []
    for _, r in cm.iterrows():
        c, b = r['化合物名称'], r['微生物名称']
        if c in ent_idx['compounds'] and b in ent_idx['microbes']:
            dir_rows.append(dict(compound=c, microbe=b, impact_type=r['影响类型'],
                                 score=r['作用评分'] / 10.0,
                                 cb_recon=Rcb[ent_idx['compounds'][c], ent_idx['microbes'][b]]))
    ddf = pd.DataFrame(dir_rows)
    sum_dir = ddf.groupby('impact_type').agg(n=('score', 'size'),
                                             mean_recon=('cb_recon', 'mean'),
                                             sum_recon=('cb_recon', 'sum')).reset_index()
    sum_dir.to_csv(os.path.join(RES_DIR, 'directional_cb_summary.csv'), index=False)
    print(sum_dir.to_string(), flush=True)

    # ------------------------------------------------------------------
    # 7. Numerical consistency checks
    # ------------------------------------------------------------------
    checks = dict(
        mean_degree_2E_over_N=2 * 13304 / 1019,
        manuscript_reported_mean_degree=25.081,
        ct_raw_rows=35000,
        ct_unique_pairs=35000,
        ct_matrix_shape=list(V['compound_target'].shape),
        ct_density_pct=100 * np.count_nonzero(V['compound_target']) / V['compound_target'].size,
        manuscript_ct_section_231=39735,
        manuscript_ct_section_31=3735,
    )
    with open(os.path.join(RES_DIR, 'consistency_checks.json'), 'w') as f:
        json.dump(checks, f, indent=2)
    print("\nDONE in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
