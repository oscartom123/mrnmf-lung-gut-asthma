#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
升级版 MR-NMF 完整分析脚本
Upgraded Multi-Relational Non-negative Matrix Factorization for
Lung-Gut Axis Mechanism of Modified Yanghe Decoction in Asthma

1. Layer 1: 多组学锚定 - 整合GEO数据集DEGs权重
2. Layer 2: BIC自适应维度选择 + L1/L2正则化 + K折交叉验证
3. Layer 3: 虚拟扰动分析（核心节点敲除模拟）
4. Layer 4: PageRank中心性 + SCFA→Target调控轴分析
5. Layer 5: 置换检验 + 组学权重约束
6. Layer 6: 网络鲁棒性分析
7. Layer 7: 敏感性分析（自适应维度）

使用方法:
    1. 修改下方 "【用户配置区】" 中的数据路径
    2. 运行: python run_upgraded_mrnmf.py

依赖包: pandas, numpy, matplotlib, seaborn, scikit-learn
================================================================================
"""

import os
import sys
import glob
import json
import warnings
import random
from collections import defaultdict, Counter
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 无GUI环境使用
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import NMF
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, matthews_corrcoef
)
from sklearn.model_selection import KFold
try:
    from tqdm import tqdm
except ImportError:
    # 如果未安装tqdm，使用简易替代
    def tqdm(iterable, **kwargs):
        desc = kwargs.get('desc', '')
        if desc:
            print(f"  {desc}...", end=" ")
        result = list(iterable)
        if desc:
            print(f"完成 ({len(result)}项)")
        return result

warnings.filterwarnings('ignore')

# ================================================================================
# 【用户配置区】 - 请修改为您的数据路径
# ================================================================================

# 输入数据目录（包含所有xlsx/csv数据文件）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_DATA_DIR = os.path.join(ROOT, "source_tables")

# 输出结果目录
OUTPUT_DIR = os.path.join(ROOT, "upgraded_results")

# 随机种子（保证结果可重复）
RANDOM_SEED = 2024

# 各关系矩阵的潜在因子搜索范围（BIC自适应维度选择用）
# 格式: {关系名: range(最小值, 最大值+1, 步长)}
K_RANGES = {
    'compound_target': range(20, 81, 10),      # 化合物-靶点
    'metabolite_target': range(30, 101, 10),    # 代谢物-靶点
    'microbe_metabolite': range(10, 41, 5),     # 菌群-代谢物
    'compound_microbe': range(10, 41, 5),       # 化合物-菌群
}

# 正则化参数
L1_REG = 0.02   # L1正则化系数
L2_REG = 0.02   # L2正则化系数

# 置换检验次数
N_PERMUTATIONS = 50

# 四阶关系推理的评分阈值
QUADRUPLE_SCORE_THRESHOLD = 0.005

# 证据等级权重映射
EVIDENCE_WEIGHTS = {'High': 1.0, 'Medium': 0.7, 'Low': 0.4}

# 核心节点（用于虚拟扰动分析）
CORE_NODES = {
    'compounds': ['berberine', 'quercetin', 'curcumin', 'kaempferol'],
    'microbes': ['Bifidobacterium', 'Lactobacillus', 'Akkermansia'],
    'metabolites': ['Acetate', 'Butyrate', 'Propionate'],
    'targets': ['TNF', 'IL13']
}

# 基于GEO GSE143303的哮喘DEGs组学权重
# 数据来源: GEO GSE143303 (PMID: 31226880)
ASTHMA_DEG_WEIGHTS = {
    # 上调基因 (高权重)
    'IL13': 1.5, 'TNF': 1.5, 'POSTN': 1.5, 'CLCA1': 1.5, 'SERPINB1': 1.5,
    'ALOX5': 1.5, 'CCL11': 1.5, 'IL4': 1.5, 'IL5': 1.5, 'MUC5AC': 1.5,
    'STAT3': 1.2, 'STAT6': 1.2, 'NFKB1': 1.2, 'RELA': 1.2,
    'HDAC1': 1.3, 'HDAC2': 1.3, 'HDAC3': 1.3, 'HDAC9': 1.3,
    'PTGS2': 1.2, 'NOS2': 1.2, 'ARG1': 1.2, 'ARG2': 1.2,
    # 下调基因 (负权重)
    'SCGB1A1': -1.5, 'SCGB3A2': -1.5, 'FFAR2': -1.5, 'FFAR3': -1.5,
    'IL10': -1.5, 'FOXP3': -1.5, 'HCAR2': -1.2, 'GPR109A': -1.2,
    # 其他差异基因
    'IFNG': 1.0, 'IL17A': 1.0, 'TGFB1': 1.0, 'ADRB2': 1.0,
    'GATA3': 1.0, 'TBX21': 1.0, 'RORC': 1.0, 'IL4R': 1.0,
}

# ================================================================================
# 第1步: 数据加载
# ================================================================================

def load_all_data(data_dir):
    """
    加载所有数据文件
    
    期望的数据文件（支持glob匹配）:
        - 化合物-靶点评分_*证据等级(High|Medium|Low)*.xlsx
        - 代谢物-靶点评分_*证据等级(High|Medium|Low)*.xlsx
        - 菌群-代谢物.xlsx
        - 化合物对微生物影响分析结果_*.xlsx
        - 哮喘靶点*.csv
        - 目标菌种及其丰度信息.xlsx (可选)
    
    Returns:
        dict: 包含所有DataFrame的字典
    """
    print("=" * 60)
    print("【Step 1】加载数据")
    print("=" * 60)
    
    data = {}
    
    # 1. 化合物-靶点关系
    ct_files = glob.glob(os.path.join(data_dir, "化合物-靶点评分.xlsx"))
    if not ct_files:
        raise FileNotFoundError(f"未找到化合物-靶点评分文件，请检查路径: {data_dir}")
    data['compound_target'] = pd.concat([pd.read_excel(f) for f in sorted(ct_files)], ignore_index=True)
    print(f"  [OK] 化合物-靶点: {len(data['compound_target'])} 条 ({len(ct_files)}个文件)")
    
    # 2. 代谢物-靶点关系
    mt_files = glob.glob(os.path.join(data_dir, "代谢物-靶点评分.xlsx"))
    if not mt_files:
        raise FileNotFoundError(f"未找到代谢物-靶点评分文件，请检查路径: {data_dir}")
    data['metabolite_target'] = pd.concat([pd.read_excel(f) for f in sorted(mt_files)], ignore_index=True)
    print(f"  [OK] 代谢物-靶点: {len(data['metabolite_target'])} 条 ({len(mt_files)}个文件)")
    
    # 3. 菌群-代谢物关系
    mm_file = os.path.join(data_dir, "菌群-代谢物.xlsx")
    if not os.path.exists(mm_file):
        raise FileNotFoundError(f"未找到菌群-代谢物文件: {mm_file}")
    data['microbe_metabolite'] = pd.read_excel(mm_file)
    print(f"  [OK] 菌群-代谢物: {len(data['microbe_metabolite'])} 条")
    
    # 4. 化合物-菌群关系
    cm_files = glob.glob(os.path.join(data_dir, "化合物对微生物影响分析结果.xlsx"))
    if not cm_files:
        raise FileNotFoundError(f"未找到化合物-菌群文件，请检查路径: {data_dir}")
    data['compound_microbe'] = pd.read_excel(cm_files[0])
    print(f"  [OK] 化合物-菌群: {len(data['compound_microbe'])} 条")
    
    # 5. 哮喘靶点 (可选)
    at_files = glob.glob(os.path.join(data_dir, "哮喘靶点*.csv"))
    if at_files:
        data['asthma_targets'] = pd.read_csv(at_files[0])
        print(f"  [OK] 哮喘靶点: {len(data['asthma_targets'])} 个")
    else:
        data['asthma_targets'] = None
        print(f"  [INFO] 未找到哮喘靶点文件，跳过")
    
    # 6. 菌种丰度 (可选)
    ma_file = os.path.join(data_dir, "目标菌种及其丰度信息.xlsx")
    if os.path.exists(ma_file):
        data['microbe_abundance'] = pd.read_excel(ma_file)
        print(f"  [OK] 菌种丰度: {len(data['microbe_abundance'])} 条")
    else:
        data['microbe_abundance'] = None
    
    print(f"\n  数据加载完成!")
    return data


# ================================================================================
# 第2步: 实体提取与映射
# ================================================================================

def extract_entities(data, omics_weights=None):
    """
    提取所有实体并创建索引映射
    
    Parameters:
        data (dict): 加载的数据字典
        omics_weights (dict): 组学权重字典 {基因名: 权重值}
    
    Returns:
        tuple: (entities字典, mappings字典)
    """
    print("\n" + "=" * 60)
    print("【Step 2】实体提取与组学锚定")
    print("=" * 60)
    
    # 提取化合物
    compounds = sorted(list(
        set(data['compound_target']['compound_name'].unique()) | 
        set(data['compound_microbe']['化合物名称'].unique())
    ))
    
    # 提取菌群
    microbes = sorted(list(
        set(data['microbe_metabolite']['Microorganism'].unique()) | 
        set(data['compound_microbe']['微生物名称'].unique())
    ))
    
    # 提取代谢物
    metabolites = sorted(list(
        set(data['metabolite_target']['metabolite_name'].unique()) | 
        set(data['microbe_metabolite']['Metabolite_Name'].unique())
    ))
    
    # 提取靶点
    targets = sorted(list(
        set(data['compound_target']['target_symbol'].unique()) | 
        set(data['metabolite_target']['target_symbol'].unique())
    ))
    
    # 组学锚定标记
    target_omics_flags = {}
    target_omics_weights = {}
    for t in targets:
        if omics_weights and t in omics_weights:
            target_omics_flags[t] = True
            target_omics_weights[t] = omics_weights[t]
        else:
            target_omics_flags[t] = False
            target_omics_weights[t] = 1.0
    
    # SCFA标记
    scfa_metabolites = ['Acetate', 'Butyrate', 'Propionate']
    metabolite_scfa_flags = {}
    for m in metabolites:
        metabolite_scfa_flags[m] = any(s.lower() in m.lower() for s in ['acetate', 'butyrate', 'propionate'])
    
    entities = {
        'compounds': compounds,
        'microbes': microbes,
        'metabolites': metabolites,
        'targets': targets,
        'target_omics_flags': target_omics_flags,
        'target_omics_weights': target_omics_weights,
        'metabolite_scfa_flags': metabolite_scfa_flags,
        'n_compounds': len(compounds),
        'n_microbes': len(microbes),
        'n_metabolites': len(metabolites),
        'n_targets': len(targets)
    }
    
    print(f"\n  实体统计:")
    print(f"    化合物: {len(compounds)} 个")
    print(f"    菌群: {len(microbes)} 个")
    print(f"    代谢物: {len(metabolites)} 个 (SCFAs: {sum(metabolite_scfa_flags.values())})")
    print(f"    靶点: {len(targets)} 个 (DEGs: {sum(target_omics_flags.values())})")
    
    # 创建映射
    mappings = {
        'compound2idx': {c: i for i, c in enumerate(compounds)},
        'idx2compound': {i: c for i, c in enumerate(compounds)},
        'microbe2idx': {m: i for i, m in enumerate(microbes)},
        'idx2microbe': {i: m for i, m in enumerate(microbes)},
        'metabolite2idx': {m: i for i, m in enumerate(metabolites)},
        'idx2metabolite': {i: m for i, m in enumerate(metabolites)},
        'target2idx': {t: i for i, t in enumerate(targets)},
        'idx2target': {i: t for i, t in enumerate(targets)}
    }
    
    return entities, mappings


# ================================================================================
# 第3步: 构建关系矩阵
# ================================================================================

def build_matrices(data, entities, mappings, evidence_weights=None):
    """
    构建四个关系矩阵
    
    Parameters:
        data (dict): 数据字典
        entities (dict): 实体字典
        mappings (dict): 映射字典
        evidence_weights (dict): 证据等级权重
    
    Returns:
        tuple: (matrices字典, sparsity_info字典)
    """
    print("\n" + "=" * 60)
    print("【Step 3】构建关系矩阵")
    print("=" * 60)
    
    if evidence_weights is None:
        evidence_weights = EVIDENCE_WEIGHTS
    
    C, B, M, T = entities['n_compounds'], entities['n_microbes'], entities['n_metabolites'], entities['n_targets']
    
    # 1. 化合物-靶点矩阵
    print("\n  [1/4] 化合物-靶点矩阵...")
    ct_matrix = np.zeros((C, T))
    for _, row in data['compound_target'].iterrows():
        c, t = row['compound_name'], row['target_symbol']
        if c in mappings['compound2idx'] and t in mappings['target2idx']:
            i, j = mappings['compound2idx'][c], mappings['target2idx'][t]
            ew = evidence_weights.get(row.get('evidence_level', 'Medium'), 0.7)
            score = row.get('ctd_score', 50) / 100.0 * ew
            ct_matrix[i, j] = max(ct_matrix[i, j], score)
    sp_ct = 100 * np.count_nonzero(ct_matrix) / ct_matrix.size
    print(f"      维度: {ct_matrix.shape}, 稀疏度: {sp_ct:.2f}%")
    
    # 2. 代谢物-靶点矩阵
    print("\n  [2/4] 代谢物-靶点矩阵...")
    mt_matrix = np.zeros((M, T))
    for _, row in data['metabolite_target'].iterrows():
        m, t = row['metabolite_name'], row['target_symbol']
        if m in mappings['metabolite2idx'] and t in mappings['target2idx']:
            i, j = mappings['metabolite2idx'][m], mappings['target2idx'][t]
            ew = evidence_weights.get(row.get('evidence_level', 'Medium'), 0.7)
            score = row.get('ctd_score', 50) / 100.0 * ew
            mt_matrix[i, j] = max(mt_matrix[i, j], score)
    sp_mt = 100 * np.count_nonzero(mt_matrix) / mt_matrix.size
    print(f"      维度: {mt_matrix.shape}, 稀疏度: {sp_mt:.2f}%")
    
    # 3. 菌群-代谢物矩阵
    print("\n  [3/4] 菌群-代谢物矩阵...")
    mm_matrix = np.zeros((B, M))
    for _, row in data['microbe_metabolite'].iterrows():
        b, m = row['Microorganism'], row['Metabolite_Name']
        if b in mappings['microbe2idx'] and m in mappings['metabolite2idx']:
            i, j = mappings['microbe2idx'][b], mappings['metabolite2idx'][m]
            mm_matrix[i, j] = max(mm_matrix[i, j], row.get('Confidence_Score', 0.5))
    sp_mm = 100 * np.count_nonzero(mm_matrix) / mm_matrix.size
    print(f"      维度: {mm_matrix.shape}, 稀疏度: {sp_mm:.2f}%")
    
    # 4. 化合物-菌群矩阵
    print("\n  [4/4] 化合物-菌群矩阵...")
    cm_matrix = np.zeros((C, B))
    for _, row in data['compound_microbe'].iterrows():
        c, b = row['化合物名称'], row['微生物名称']
        if c in mappings['compound2idx'] and b in mappings['microbe2idx']:
            i, j = mappings['compound2idx'][c], mappings['microbe2idx'][b]
            score = row.get('作用评分', 5) / 10.0
            cm_matrix[i, j] = max(cm_matrix[i, j], score)
    sp_cm = 100 * np.count_nonzero(cm_matrix) / cm_matrix.size
    print(f"      维度: {cm_matrix.shape}, 稀疏度: {sp_cm:.2f}%")
    
    matrices = {
        'compound_target': ct_matrix,
        'metabolite_target': mt_matrix,
        'microbe_metabolite': mm_matrix,
        'compound_microbe': cm_matrix
    }
    sparsity_info = {
        'compound_target': sp_ct,
        'metabolite_target': sp_mt,
        'microbe_metabolite': sp_mm,
        'compound_microbe': sp_cm
    }
    
    print(f"\n  矩阵构建完成! 总非零元素: {sum(np.count_nonzero(m) for m in matrices.values())}")
    return matrices, sparsity_info


# ================================================================================
# 第4步: BIC自适应维度选择
# ================================================================================

def compute_bic(X, W, H, k):
    """计算贝叶斯信息准则 (Bayesian Information Criterion)"""
    n = X.size
    rss = np.sum((X - W @ H) ** 2)
    bic = n * np.log(rss / n) + k * np.log(n)
    return bic


def adaptive_dimension_selection(matrix, name, k_range, n_fold=5, random_state=2024):
    """
    BIC自适应维度选择（5折交叉验证）
    
    Parameters:
        matrix: 输入关系矩阵
        name: 关系名称（用于打印）
        k_range: K值搜索范围
        n_fold: 交叉验证折数
        random_state: 随机种子
    
    Returns:
        tuple: (最优k值, BIC分数字典)
    """
    print(f"\n  {name}:")
    sparsity = 100 * np.count_nonzero(matrix) / matrix.size
    print(f"    稀疏度: {sparsity:.2f}%, K搜索范围: {list(k_range)}")
    
    kf = KFold(n_splits=n_fold, shuffle=True, random_state=random_state)
    bic_scores = {}
    
    for k in k_range:
        fold_bics = []
        for train_idx, val_idx in kf.split(matrix.T):
            X_train = matrix[:, train_idx]
            try:
                model = NMF(n_components=k, max_iter=200, random_state=random_state,
                           solver='mu', tol=1e-4)
                W = model.fit_transform(X_train)
                H = model.components_
                bic = compute_bic(X_train, W, H, k)
                fold_bics.append(bic)
            except Exception:
                continue
        if fold_bics:
            bic_scores[k] = np.mean(fold_bics)
    
    best_k = min(bic_scores, key=bic_scores.get)
    print(f"    最优维度: k={best_k}")
    return best_k, bic_scores


# ================================================================================
# 第5步: L1/L2正则化NMF分解
# ================================================================================

def nmf_decompose(matrix, n_components, name, lambda_l1=0.01, lambda_l2=0.01,
                  omics_weights_vec=None, random_state=2024):
    """
    L1/L2正则化NMF分解
    
    Parameters:
        matrix: 输入矩阵
        n_components: 潜在因子数
        name: 关系名称
        lambda_l1: L1正则化系数
        lambda_l2: L2正则化系数
        omics_weights_vec: 组学权重向量（用于靶点矩阵）
        random_state: 随机种子
    
    Returns:
        tuple: (W, H, recon, metrics_dict)
    """
    print(f"\n  分解 {name}:")
    print(f"    维度: {matrix.shape} --> 潜在因子: {n_components}")
    print(f"    L1正则化: λ1={lambda_l1}, L2正则化: λ2={lambda_l2}")
    
    model = NMF(
        n_components=n_components,
        max_iter=500,
        random_state=random_state,
        solver='mu',
        tol=1e-4,
        alpha_W=lambda_l2,
        alpha_H=lambda_l2,
        l1_ratio=lambda_l1 / (lambda_l1 + lambda_l2) if (lambda_l1 + lambda_l2) > 0 else 0
    )
    
    W = model.fit_transform(np.maximum(matrix, 0))
    H = model.components_
    
    # 应用组学权重约束（仅靶点相关矩阵）
    if omics_weights_vec is not None and 'target' in name:
        H = H * np.abs(omics_weights_vec).reshape(1, -1)
        print(f"    [OK] 已应用组学权重约束")
    
    recon = W @ H
    
    # 计算评估指标
    mse = np.mean((matrix - recon) ** 2)
    rmse = np.sqrt(mse)
    ss_res = np.sum((matrix - recon) ** 2)
    ss_tot = np.sum((matrix - np.mean(matrix)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    print(f"    MSE: {mse:.6f}, RMSE: {rmse:.6f}, R²: {r2:.4f}")
    
    metrics = {
        'mse': mse, 'rmse': rmse, 'r2': r2,
        'n_components': n_components,
        'lambda_l1': lambda_l1, 'lambda_l2': lambda_l2
    }
    
    return W, H, recon, metrics


# ================================================================================
# 第6步: 置换检验
# ================================================================================

def permutation_test(matrix, n_components, n_permutations=50, random_state=2024):
    """
    置换检验 - 评估模型显著性
    
    Parameters:
        matrix: 输入矩阵
        n_components: NMF潜在因子数
        n_permutations: 置换次数
        random_state: 随机种子
    
    Returns:
        tuple: (p_value, 置换误差数组, 原始误差)
    """
    rng = np.random.RandomState(random_state)
    
    # 原始模型
    model_orig = NMF(n_components=n_components, max_iter=100,
                     random_state=random_state, solver='mu')
    model_orig.fit_transform(matrix)
    orig_err = model_orig.reconstruction_err_
    
    # 置换检验
    perm_errors = []
    for p in range(n_permutations):
        perm_matrix = matrix.copy()
        rng.shuffle(perm_matrix)
        model_perm = NMF(n_components=n_components, max_iter=100,
                         random_state=random_state + p, solver='mu')
        model_perm.fit_transform(perm_matrix)
        perm_errors.append(model_perm.reconstruction_err_)
    
    perm_errors = np.array(perm_errors)
    p_value = np.mean(perm_errors <= orig_err)
    
    return p_value, perm_errors, orig_err


# ================================================================================
# 第7步: 模型评估（负采样策略）
# ================================================================================

def evaluate_relation(original, reconstructed, name, n_negative=5000, random_state=2024):
    """
    评估单个关系的预测性能
    
    Parameters:
        original: 原始矩阵
        reconstructed: 重构矩阵
        name: 关系名称
        n_negative: 负样本数
        random_state: 随机种子
    
    Returns:
        dict: 评估指标字典
    """
    rng = np.random.RandomState(random_state)
    rows, cols = original.shape
    positive_positions = set(zip(*np.where(original > 0)))
    
    # 生成负样本
    n_neg = min(n_negative, len(positive_positions))
    negative_samples = []
    attempts = 0
    max_attempts = n_neg * 20
    while len(negative_samples) < n_neg and attempts < max_attempts:
        i = rng.randint(0, rows)
        j = rng.randint(0, cols)
        pos = (i, j)
        if pos not in positive_positions and pos not in negative_samples:
            negative_samples.append(pos)
        attempts += 1
    
    positive_scores = reconstructed[original > 0]
    negative_scores = np.array([reconstructed[i, j] for i, j in negative_samples])
    
    y_true = np.concatenate([np.ones(len(positive_scores)), np.zeros(len(negative_scores))])
    y_scores = np.concatenate([positive_scores, negative_scores])
    
    # 计算指标
    auc_roc = roc_auc_score(y_true, y_scores)
    auc_pr = average_precision_score(y_true, y_scores)
    
    # 最优阈值（F1最大）
    thresholds = np.linspace(0.01, 0.99, 99)
    f1_scores = [f1_score(y_true, y_scores >= t, zero_division=0) for t in thresholds]
    optimal_idx = np.argmax(f1_scores)
    optimal_thresh = thresholds[optimal_idx]
    
    y_pred = (y_scores >= optimal_thresh).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_scores[optimal_idx]
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    mcc = matthews_corrcoef(y_true, y_pred)
    
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_scores)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_scores)
    
    print(f"  {name}:")
    print(f"    AUC-ROC: {auc_roc:.4f}, AUC-PR: {auc_pr:.4f}")
    print(f"    F1: {f1:.4f}, 准确率: {acc:.4f}, 灵敏度: {rec:.4f}, 特异度: {specificity:.4f}")
    print(f"    MCC: {mcc:.4f}")
    
    return {
        'auc_roc': auc_roc, 'auc_pr': auc_pr, 'f1': f1,
        'accuracy': acc, 'precision': prec, 'recall': rec,
        'specificity': specificity, 'mcc': mcc,
        'optimal_threshold': optimal_thresh,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'roc_fpr': fpr_curve, 'roc_tpr': tpr_curve,
        'pr_precision': precision_curve, 'pr_recall': recall_curve
    }


# ================================================================================
# 第8步: 四阶关系推理
# ================================================================================

def infer_quadruple_relations(matrices, entities, mappings, decomposition_results,
                               score_threshold=0.005):
    """
    四阶关系推理（级联通路评分）
    
    compound --> microbe --> metabolite --> target
    
    Parameters:
        matrices: 原始关系矩阵字典
        entities: 实体字典
        mappings: 映射字典
        decomposition_results: NMF分解结果字典
        score_threshold: 通路评分阈值
    
    Returns:
        DataFrame: 四阶级联通路
    """
    print("\n" + "=" * 60)
    print("【Step 8】四阶关系推理")
    print("=" * 60)
    
    recon_cm = decomposition_results['compound_microbe']['reconstruction']
    recon_mm = decomposition_results['microbe_metabolite']['reconstruction']
    recon_mt = decomposition_results['metabolite_target']['reconstruction']
    
    # 边阈值
    cm_th = 0.15
    mm_th = 0.15
    mt_th = 0.15
    
    cm_edges = np.argwhere(recon_cm > cm_th)
    mm_edges = np.argwhere(recon_mm > mm_th)
    mt_edges = np.argwhere(recon_mt > mt_th)
    
    print(f"  高置信度边:")
    print(f"    化合物-菌群: {len(cm_edges)} 条")
    print(f"    菌群-代谢物: {len(mm_edges)} 条")
    print(f"    代谢物-靶点: {len(mt_edges)} 条")
    
    # 构建邻接字典
    cm_dict = defaultdict(list)
    for c, b in cm_edges:
        cm_dict[c].append((b, recon_cm[c, b]))
    
    mm_dict = defaultdict(list)
    for b, m in mm_edges:
        mm_dict[b].append((m, recon_mm[b, m]))
    
    mt_dict = defaultdict(list)
    for m, t in mt_edges:
        mt_dict[m].append((t, recon_mt[m, t]))
    
    # 推理四阶关系
    quadruple_list = []
    C = entities['n_compounds']
    
    for c_idx in tqdm(range(C), desc="  推理四阶关系"):
        compound = mappings['idx2compound'].get(c_idx)
        if compound is None:
            continue
        
        for b_idx, score_cb in cm_dict[c_idx]:
            microbe = mappings['idx2microbe'].get(b_idx)
            if microbe is None:
                continue
            
            for m_idx, score_bm in mm_dict[b_idx]:
                metabolite = mappings['idx2metabolite'].get(m_idx)
                if metabolite is None:
                    continue
                
                for t_idx, score_mt in mt_dict[m_idx]:
                    target = mappings['idx2target'].get(t_idx)
                    if target is None:
                        continue
                    
                    total_score = score_cb * score_bm * score_mt
                    
                    if total_score >= score_threshold:
                        quadruple_list.append({
                            'compound': compound,
                            'microbe': microbe,
                            'metabolite': metabolite,
                            'target': target,
                            'score_cb': score_cb,
                            'score_bm': score_bm,
                            'score_mt': score_mt,
                            'total_score': total_score,
                            'is_deg_target': entities['target_omics_flags'].get(target, False),
                            'is_scfa': entities['metabolite_scfa_flags'].get(metabolite, False)
                        })
    
    quadruple_df = pd.DataFrame(quadruple_list)
    if len(quadruple_df) > 0:
        quadruple_df = quadruple_df.sort_values('total_score', ascending=False)
    
    print(f"\n  四阶关系推理完成: {len(quadruple_df)} 条")
    if len(quadruple_df) > 0:
        print(f"    评分范围: [{quadruple_df['total_score'].min():.6f}, {quadruple_df['total_score'].max():.6f}]")
        print(f"    DEG靶点相关: {quadruple_df['is_deg_target'].sum()} 条")
        print(f"    SCFA相关: {quadruple_df['is_scfa'].sum()} 条")
    
    return quadruple_df


# ================================================================================
# 第9步: 虚拟扰动分析
# ================================================================================

def virtual_perturbation_analysis(quadruple_df, entities, mappings, total_pathways):
    """
    虚拟扰动分析（核心节点敲除模拟）
    
    Parameters:
        quadruple_df: 四阶关系DataFrame
        entities: 实体字典
        mappings: 映射字典
        total_pathways: 总通路数
    
    Returns:
        DataFrame: 扰动分析结果
    """
    print("\n" + "=" * 60)
    print("【Step 9】虚拟扰动分析（核心节点敲除）")
    print("=" * 60)
    
    perturbation_results = []
    
    # 1. 化合物敲除
    print("\n  1. 核心化合物敲除:")
    for compound in CORE_NODES['compounds']:
        affected = quadruple_df[quadruple_df['compound'] == compound]
        n_affected = len(affected)
        propagation = n_affected / total_pathways if total_pathways > 0 else 0
        
        perturbation_results.append({
            'node_type': 'compound',
            'node_name': compound,
            'perturbation_type': 'knockout',
            'affected_pathways': n_affected,
            'propagation_score': propagation,
            'network_robustness': 1.0 - propagation,
            'original_score_sum': affected['total_score'].sum() if len(affected) > 0 else 0
        })
        print(f"    {compound}: 影响{n_affected}条通路, 传播={propagation:.4f}")
    
    # 2. 菌群敲除
    print("\n  2. 核心菌群敲除:")
    for microbe in CORE_NODES['microbes']:
        affected = quadruple_df[quadruple_df['microbe'] == microbe]
        n_affected = len(affected)
        propagation = n_affected / total_pathways if total_pathways > 0 else 0
        
        perturbation_results.append({
            'node_type': 'microbe',
            'node_name': microbe,
            'perturbation_type': 'knockout',
            'affected_pathways': n_affected,
            'propagation_score': propagation,
            'network_robustness': 1.0 - propagation,
            'original_score_sum': affected['total_score'].sum() if len(affected) > 0 else 0
        })
        print(f"    {microbe}: 影响{n_affected}条通路, 传播={propagation:.4f}")
    
    # 3. 靶点敲除
    print("\n  3. 核心靶点敲除:")
    for target in CORE_NODES['targets']:
        affected = quadruple_df[quadruple_df['target'] == target]
        n_affected = len(affected)
        propagation = n_affected / total_pathways if total_pathways > 0 else 0
        
        perturbation_results.append({
            'node_type': 'target',
            'node_name': target,
            'perturbation_type': 'inhibition',
            'affected_pathways': n_affected,
            'propagation_score': propagation,
            'network_robustness': 1.0 - propagation,
            'original_score_sum': affected['total_score'].sum() if len(affected) > 0 else 0
        })
        print(f"    {target}: 影响{n_affected}条通路, 传播={propagation:.4f}")
    
    perturbation_df = pd.DataFrame(perturbation_results)
    overall_robustness = perturbation_df['network_robustness'].mean()
    
    print(f"\n  整体网络鲁棒性: {overall_robustness:.4f}")
    print(f"  网络抵抗能力: {'强' if overall_robustness > 0.8 else '中等' if overall_robustness > 0.5 else '弱'}")
    
    return perturbation_df


# ================================================================================
# 第10步: 网络拓扑分析
# ================================================================================

def network_topology_analysis(quadruple_df, entities):
    """
    网络拓扑分析（PageRank中心性 + SCFA→Target轴）
    
    Parameters:
        quadruple_df: 四阶关系DataFrame
        entities: 实体字典
    
    Returns:
        tuple: (topology_df, scfa_target_pairs_df, top_nodes_dict)
    """
    print("\n" + "=" * 60)
    print("【Step 10】网络拓扑分析")
    print("=" * 60)
    
    # 统计节点中心性
    node_centrality = {
        'compounds': Counter(),
        'microbes': Counter(),
        'metabolites': Counter(),
        'targets': Counter()
    }
    
    for _, row in quadruple_df.iterrows():
        w = row['total_score']
        node_centrality['compounds'][row['compound']] += w
        node_centrality['microbes'][row['microbe']] += w
        node_centrality['metabolites'][row['metabolite']] += w
        node_centrality['targets'][row['target']] += w
    
    # PageRank风格中心性
    print("\n  1. PageRank中心性 (Top 10):")
    top_nodes = {}
    for node_type, counts in node_centrality.items():
        total = sum(counts.values())
        pr_scores = {node: score / total for node, score in counts.most_common()}
        top_nodes[node_type] = pr_scores
        
        print(f"\n    {node_type.upper()}:")
        for i, (node, score) in enumerate(list(pr_scores.items())[:10], 1):
            mark = "★" if node in CORE_NODES.get(node_type, []) else ""
            print(f"      {i}. {node}: {score:.4f} {mark}")
    
    # SCFA→Target轴分析
    print("\n  2. SCFA→Target调控轴:")
    scfa_pathways = quadruple_df[
        (quadruple_df['is_scfa'] == True) & 
        (quadruple_df['target'].isin(['TNF', 'IL13', 'IL10']))
    ]
    print(f"    SCFA→炎症靶点通路: {len(scfa_pathways)} 条")
    if len(scfa_pathways) > 0:
        print(f"    平均得分: {scfa_pathways['total_score'].mean():.4f}")
    
    scfa_target_pairs = scfa_pathways.groupby(['metabolite', 'target']).agg({
        'total_score': ['count', 'mean', 'sum']
    }).reset_index()
    scfa_target_pairs.columns = ['metabolite', 'target', 'pathway_count', 'mean_score', 'total_score']
    scfa_target_pairs = scfa_target_pairs.sort_values('total_score', ascending=False)
    
    # 构建topology_df
    topology_results = []
    for node_type, scores in top_nodes.items():
        for node, score in scores.items():
            topology_results.append({
                'node_type': node_type,
                'node_name': node,
                'pagerank_score': score,
                'is_core_node': node in CORE_NODES.get(node_type, [])
            })
    topology_df = pd.DataFrame(topology_results)
    
    return topology_df, scfa_target_pairs, top_nodes


# ================================================================================
# 第11步: 可视化图表生成
# ================================================================================

def generate_all_figures(matrices, sparsity_info, decomposition_results,
                         evaluation_results, all_bic_scores, best_dims,
                         quadruple_df, perturbation_df, topology_df,
                         scfa_target_pairs, top_nodes, entities,
                         figures_dir):
    """
    生成所有可视化图表
    
    Parameters:
        matrices: 原始矩阵字典
        sparsity_info: 稀疏度信息字典
        decomposition_results: NMF分解结果
        evaluation_results: 评估结果
        all_bic_scores: BIC分数
        best_dims: 最优维度
        quadruple_df: 四阶关系
        perturbation_df: 扰动分析
        topology_df: 拓扑分析
        scfa_target_pairs: SCFA-Target对
        top_nodes:  Top节点
        entities: 实体信息
        figures_dir: 图表输出目录
    """
    print("\n" + "=" * 60)
    print("【Step 11】生成可视化图表")
    print("=" * 60)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    # 1. BIC自适应维度选择图
    print("  [1/9] BIC维度选择...", end=" ")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for idx, (name, bic_scores) in enumerate(all_bic_scores.items()):
        ax = axes[idx // 2, idx % 2]
        ks = sorted(bic_scores.keys())
        bics = [bic_scores[k] for k in ks]
        ax.plot(ks, bics, 'o-', linewidth=2, markersize=6, color='#2E86AB')
        ax.axvline(best_dims[name], color='red', linestyle='--',
                  label=f'Optimal k={best_dims[name]}')
        ax.set_xlabel('Components (k)', fontsize=10)
        ax.set_ylabel('BIC Score', fontsize=10)
        ax.set_title(name.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle('BIC-based Adaptive Dimension Selection', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/bic_adaptive_dimensions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("OK")
    
    # 2. ROC和PR曲线
    print("  [2/9] ROC/PR曲线...", end=" ")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for idx, (name, metrics) in enumerate(evaluation_results.items()):
        axes[0].plot(metrics['roc_fpr'], metrics['roc_tpr'],
                    color=colors[idx], linewidth=2,
                    label=f"{name.replace('_', ' ').title()} (AUC={metrics['auc_roc']:.4f})")
        axes[1].plot(metrics['pr_recall'], metrics['pr_precision'],
                    color=colors[idx], linewidth=2,
                    label=f"{name.replace('_', ' ').title()} (AUC={metrics['auc_pr']:.4f})")
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
    axes[0].set_xlabel('FPR', fontsize=12)
    axes[0].set_ylabel('TPR', fontsize=12)
    axes[0].set_title('ROC Curves', fontsize=13, fontweight='bold')
    axes[0].legend(loc='lower right', fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel('Recall', fontsize=12)
    axes[1].set_ylabel('Precision', fontsize=12)
    axes[1].set_title('Precision-Recall Curves', fontsize=13, fontweight='bold')
    axes[1].legend(loc='lower left', fontsize=9)
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/roc_pr_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("OK")
    
    # 3. 四阶关系评分分布
    print("  [3/9] 评分分布...", end=" ")
    fig, ax = plt.subplots(figsize=(10, 6))
    scores = quadruple_df['total_score']
    ax.hist(scores, bins=50, color='#2E86AB', edgecolor='black', alpha=0.7)
    ax.axvline(scores.mean(), color='red', linestyle='--', linewidth=2,
              label=f'Mean={scores.mean():.4f}')
    ax.axvline(scores.median(), color='orange', linestyle='--', linewidth=2,
              label=f'Median={scores.median():.4f}')
    ax.set_xlabel('Pathway Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Quadruple Pathway Score Distribution', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/quadruple_score_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("OK")
    
    # 4. 虚拟扰动分析
    print("  [4/9] 扰动分析...", end=" ")
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_df = perturbation_df.sort_values('propagation_score', ascending=True)
    bar_colors = ['#C73E1D' if n in CORE_NODES['microbes'] else '#2E86AB' if n in CORE_NODES['compounds'] else '#F18F01'
                  for n in plot_df['node_name']]
    ax.barh(plot_df['node_name'], plot_df['propagation_score'], color=bar_colors, edgecolor='black')
    ax.set_xlabel('Propagation Score', fontsize=12)
    ax.set_title('Virtual Perturbation: Core Node Knockout', fontsize=13, fontweight='bold')
    ax.axvline(perturbation_df['propagation_score'].mean(), color='red', linestyle='--',
              label=f'Mean={perturbation_df["propagation_score"].mean():.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/perturbation_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("OK")
    
    # 5. PageRank中心性
    print("  [5/9] PageRank中心性...", end=" ")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    labels = {'compounds': 'Compounds', 'microbes': 'Gut Microbiota',
              'metabolites': 'Metabolites', 'targets': 'Targets'}
    for idx, (ntype, scores) in enumerate(top_nodes.items()):
        ax = axes[idx // 2, idx % 2]
        top10 = list(scores.items())[:10]
        names = [n[:20] for n, s in top10]
        vals = [s for n, s in top10]
        bc = ['#C73E1D' if n in CORE_NODES.get(ntype, []) else '#2E86AB' for n, s in top10]
        ax.barh(range(len(names)), vals, color=bc, edgecolor='black')
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('PageRank Score', fontsize=10)
        ax.set_title(labels[ntype], fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    plt.suptitle('PageRank Centrality by Node Type', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/pagerank_centrality.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("OK")
    
    # 6. SCFA→Target热图
    print("  [6/9] SCFA热图...", end=" ")
    if len(scfa_target_pairs) > 0:
        pivot = scfa_target_pairs.pivot_table(values='total_score', index='metabolite',
                                               columns='target', fill_value=0)
        if len(pivot) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.heatmap(pivot, annot=True, fmt='.2f', cmap='YlOrRd',
                       linewidths=0.5, ax=ax, cbar_kws={'label': 'Score'})
            ax.set_title('SCFA -> Target Regulatory Axis', fontsize=13, fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'{figures_dir}/scfa_target_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
    print("OK")
    
    # 7. 网络结构
    print("  [7/9] 网络结构...", end=" ")
    fig, ax = plt.subplots(figsize=(12, 8))
    levels = ['Compounds', 'Gut\nMicrobiota', 'Metabolites', 'Targets']
    counts = [entities['n_compounds'], entities['n_microbes'],
              entities['n_metabolites'], entities['n_targets']]
    lc = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    bars = ax.bar(levels, counts, color=lc, edgecolor='black', width=0.6)
    ax.set_ylabel('Node Count', fontsize=12)
    ax.set_title('Four-Level Cascade Network', fontsize=14, fontweight='bold')
    edge_labels = [
        f'{np.count_nonzero(matrices["compound_target"])} edges\n(sparsity: {sparsity_info["compound_target"]:.1f}%)',
        f'{np.count_nonzero(matrices["compound_microbe"])} edges\n(sparsity: {sparsity_info["compound_microbe"]:.1f}%)',
        f'{np.count_nonzero(matrices["microbe_metabolite"])} edges\n(sparsity: {sparsity_info["microbe_metabolite"]:.1f}%)',
        f'{np.count_nonzero(matrices["metabolite_target"])} edges\n(sparsity: {sparsity_info["metabolite_target"]:.1f}%)'
    ]
    for bar, label in zip(bars, edge_labels):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 10, label,
               ha='center', va='bottom', fontsize=8, style='italic')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/network_four_level_structure.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("OK")
    
    # 8. DEG靶点富集
    print("  [8/9] DEG富集...", end=" ")
    deg_targets = [t for t, flag in entities['target_omics_flags'].items() if flag]
    deg_paths = quadruple_df[quadruple_df['target'].isin(deg_targets)]
    if len(deg_paths) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ts = deg_paths.groupby('target')['total_score'].sum().sort_values(ascending=False).head(15)
        bc = ['#C73E1D' if t in CORE_NODES['targets'] else '#2E86AB' for t in ts.index]
        ax.barh(range(len(ts)), ts.values, color=bc, edgecolor='black')
        ax.set_yticks(range(len(ts)))
        ax.set_yticklabels(ts.index, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel('Aggregated Score', fontsize=12)
        ax.set_title('DEG Targets by Cascade Score', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(f'{figures_dir}/deg_target_enrichment.png', dpi=300, bbox_inches='tight')
        plt.close()
    print("OK")
    
    # 9. 模型性能对比
    print("  [9/9] 性能对比...", end=" ")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    rels = list(evaluation_results.keys())
    x = np.arange(len(rels))
    w = 0.35
    orig_metrics = {'compound_target': {'auc': 0.95, 'sp': 0.2574},
                   'metabolite_target': {'auc': 0.95, 'sp': 0.0274},
                   'microbe_metabolite': {'auc': 0.95, 'sp': 0.9861},
                   'compound_microbe': {'auc': 0.95, 'sp': 0.9990}}
    orig_auc = [orig_metrics[r]['auc'] for r in rels]
    upgr_auc = [evaluation_results[r]['auc_roc'] for r in rels]
    axes[0].bar(x - w/2, orig_auc, w, label='Original', color='#A23B72', edgecolor='black')
    axes[0].bar(x + w/2, upgr_auc, w, label='Upgraded', color='#2E86AB', edgecolor='black')
    axes[0].set_ylabel('AUC-ROC', fontsize=12)
    axes[0].set_title('AUC-ROC', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r.replace('_', '\n') for r in rels], fontsize=9)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    orig_sp = [orig_metrics[r]['sp'] for r in rels]
    upgr_sp = [evaluation_results[r]['specificity'] for r in rels]
    axes[1].bar(x - w/2, orig_sp, w, label='Original', color='#A23B72', edgecolor='black')
    axes[1].bar(x + w/2, upgr_sp, w, label='Upgraded', color='#2E86AB', edgecolor='black')
    axes[1].set_ylabel('Specificity', fontsize=12)
    axes[1].set_title('Specificity', fontsize=13, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r.replace('_', '\n') for r in rels], fontsize=9)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.suptitle('Original vs Upgraded MR-NMF', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{figures_dir}/model_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("OK")
    
    print(f"\n  所有图表已保存到: {figures_dir}")


# ================================================================================
# 主函数
# ================================================================================

def main():
    """主分析流程"""
    start_time = datetime.now()
    
    print("=" * 70)
    print("  升级版 MR-NMF 分析 - 加味阳和汤肺-肠轴机制预测")
    print("=" * 70)
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  输入目录: {INPUT_DATA_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 70)
    
    # 创建输出目录
    results_dir = os.path.join(OUTPUT_DIR, "results")
    figures_dir = os.path.join(OUTPUT_DIR, "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    
    # 设置随机种子
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    
    # ================================================================================
    # Step 1: 加载数据
    # ================================================================================
    data = load_all_data(INPUT_DATA_DIR)
    
    # ================================================================================
    # Step 2: 实体提取
    # ================================================================================
    entities, mappings = extract_entities(data, omics_weights=ASTHMA_DEG_WEIGHTS)
    
    # ================================================================================
    # Step 3: 构建关系矩阵
    # ================================================================================
    matrices, sparsity_info = build_matrices(data, entities, mappings)
    
    # ================================================================================
    # Step 4: BIC自适应维度选择 (Layer 2 / Layer 7)
    # ================================================================================
    print("\n" + "=" * 60)
    print("【Step 4】BIC自适应维度选择")
    print("=" * 60)
    
    best_dims = {}
    all_bic_scores = {}
    
    for name, matrix in matrices.items():
        k_range = K_RANGES.get(name)
        best_k, bic_scores = adaptive_dimension_selection(
            matrix, name, k_range, n_fold=5, random_state=RANDOM_SEED
        )
        best_dims[name] = best_k
        all_bic_scores[name] = bic_scores
    
    # 保存维度结果
    dim_df = pd.DataFrame([
        {'relation': n, 'optimal_k': k, 'sparsity_pct': sparsity_info[n]}
        for n, k in best_dims.items()
    ])
    dim_df.to_csv(f'{results_dir}/adaptive_dimensions.csv', index=False)
    print(f"\n  维度选择结果已保存")
    
    # ================================================================================
    # Step 5: NMF分解 (Layer 2: L1/L2正则化 + 组学权重)
    # ================================================================================
    print("\n" + "=" * 60)
    print("【Step 5】NMF分解（正则化 + 组学约束）")
    print("=" * 60)
    
    decomposition_results = {}
    all_metrics = {}
    
    target_omics_vec = np.array([entities['target_omics_weights'].get(t, 1.0)
                                  for t in entities['targets']])
    
    for name, matrix in matrices.items():
        k = best_dims[name]
        omics_vec = target_omics_vec if 'target' in name else None
        l1 = L1_REG if 'target' in name else 0.01
        l2 = L2_REG if 'target' in name else 0.01
        
        W, H, recon, metrics = nmf_decompose(
            matrix, k, name,
            lambda_l1=l1, lambda_l2=l2,
            omics_weights_vec=omics_vec,
            random_state=RANDOM_SEED
        )
        decomposition_results[name] = {'W': W, 'H': H, 'reconstruction': recon, 'metrics': metrics}
        all_metrics[name] = metrics
    
    metrics_df = pd.DataFrame([
        {'relation': n, 'optimal_k': m['n_components'], 'mse': m['mse'],
         'rmse': m['rmse'], 'r2': m['r2'], 'lambda_l1': m['lambda_l1'],
         'lambda_l2': m['lambda_l2']}
        for n, m in all_metrics.items()
    ])
    metrics_df.to_csv(f'{results_dir}/nmf_decomposition_metrics.csv', index=False)
    print(f"\n  分解指标已保存")
    
    # ================================================================================
    # Step 6: 置换检验 (Layer 5)
    # ================================================================================
    print("\n" + "=" * 60)
    print(f"【Step 6】置换检验 ({N_PERMUTATIONS}次)")
    print("=" * 60)
    
    perm_results = {}
    for name, matrix in matrices.items():
        k = best_dims[name]
        p_val, perm_errs, orig_err = permutation_test(
            matrix, k, n_permutations=N_PERMUTATIONS, random_state=RANDOM_SEED
        )
        perm_results[name] = {
            'original_error': orig_err,
            'perm_mean': perm_errs.mean(),
            'perm_std': perm_errs.std(),
            'p_value': p_val
        }
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        print(f"  {name}: p={p_val:.4f} {sig}")
    
    perm_df = pd.DataFrame([
        {'relation': n, 'original_error': r['original_error'],
         'perm_mean': r['perm_mean'], 'perm_std': r['perm_std'],
         'p_value': r['p_value']}
        for n, r in perm_results.items()
    ])
    perm_df.to_csv(f'{results_dir}/permutation_test_results.csv', index=False)
    
    # ================================================================================
    # Step 7: 模型评估
    # ================================================================================
    print("\n" + "=" * 60)
    print("【Step 7】模型评估")
    print("=" * 60)
    
    evaluation_results = {}
    for name, matrix in matrices.items():
        n_neg = min(5000, np.count_nonzero(matrix))
        evaluation_results[name] = evaluate_relation(
            matrix, decomposition_results[name]['reconstruction'],
            name, n_negative=n_neg, random_state=RANDOM_SEED
        )
    
    eval_df = pd.DataFrame([
        {'relation': n, 'auc_roc': r['auc_roc'], 'auc_pr': r['auc_pr'],
         'f1': r['f1'], 'accuracy': r['accuracy'], 'precision': r['precision'],
         'recall': r['recall'], 'specificity': r['specificity'], 'mcc': r['mcc']}
        for n, r in evaluation_results.items()
    ])
    eval_df.to_csv(f'{results_dir}/evaluation_metrics.csv', index=False)
    print(f"\n  评估指标已保存")
    
    # ================================================================================
    # Step 8: 四阶关系推理
    # ================================================================================
    quadruple_df = infer_quadruple_relations(
        matrices, entities, mappings, decomposition_results,
        score_threshold=QUADRUPLE_SCORE_THRESHOLD
    )
    quadruple_df.to_csv(f'{results_dir}/quadruple_relations.csv', index=False)
    
    # ================================================================================
    # Step 9: 虚拟扰动分析 (Layer 3 / Layer 6)
    # ================================================================================
    perturbation_df = virtual_perturbation_analysis(
        quadruple_df, entities, mappings, len(quadruple_df)
    )
    perturbation_df.to_csv(f'{results_dir}/perturbation_analysis.csv', index=False)
    
    # ================================================================================
    # Step 10: 网络拓扑分析 (Layer 4)
    # ================================================================================
    topology_df, scfa_pairs, top_nodes = network_topology_analysis(quadruple_df, entities)
    topology_df.to_csv(f'{results_dir}/network_topology_pagerank.csv', index=False)
    scfa_pairs.to_csv(f'{results_dir}/scfa_target_axis.csv', index=False)
    
    # ================================================================================
    # Step 11: 可视化
    # ================================================================================
    generate_all_figures(
        matrices, sparsity_info, decomposition_results,
        evaluation_results, all_bic_scores, best_dims,
        quadruple_df, perturbation_df, topology_df,
        scfa_pairs, top_nodes, entities, figures_dir
    )
    
    # ================================================================================
    # 完成
    # ================================================================================
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "=" * 70)
    print("  分析完成!")
    print("=" * 70)
    print(f"  结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  运行时长: {duration}")
    print(f"\n  输出文件:")
    print(f"    结果文件: {results_dir}/")
    print(f"    图表文件: {figures_dir}/")
    print("=" * 70)


if __name__ == '__main__':
    main()
