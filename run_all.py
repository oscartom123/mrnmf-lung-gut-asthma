#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command reproduction of all reviewer-requested recomputations.

Usage:
    python run_all.py            # run steps 1 -> 4 in order
    python run_all.py --check    # check dependencies and input files only
    python run_all.py --original # additionally run the original submitted pipeline

All paths are resolved relative to the directory containing this file.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, 'code')

STEPS = [
    ('step1_build_matrices.py', 'Rebuild the four relation matrices from source Excel tables'),
    ('step2_benchmarks_and_stats.py', 'Held-out benchmarks, corrected BIC, 1000 permutations, sensitivity'),
    ('step3_validation.py', 'GSE143303 platform verification, CIBERSORT FDR, initial GSE64913 check'),
    ('step4_validation_extended.py', 'Independent validation in GSE147878 and GSE64913'),
]

REQUIRED_PACKAGES = ['numpy', 'pandas', 'scipy', 'sklearn', 'openpyxl']
REQUIRED_FILES = [
    'source_tables/化合物-靶点评分.xlsx',
    'source_tables/代谢物-靶点评分.xlsx',
    'source_tables/菌群-代谢物.xlsx',
    'source_tables/化合物对微生物影响分析结果.xlsx',
    'source_tables/哮喘靶点.xlsx',
    'external_data/GSE143303_series_matrix.txt.gz',
    'external_data/GSE147878_series_matrix.txt.gz',
    'external_data/GSE64913_series_matrix.txt.gz',
    'external_data/GPL10558.annot.gz',
    'external_data/GPL570.annot.gz',
    'external_data/cibersort/CIBERSORT_fractions_19sample_mixture.csv',
    'external_data/cibersort/CIBERSORT_fractions_GSE143303_60samples.csv',
]


def check():
    ok = True
    print('Python:', sys.version.split()[0], sys.executable)
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = __import__(pkg)
            print('  OK   %-14s %s' % (pkg, getattr(mod, '__version__', '?')))
        except ImportError:
            print('  MISS %-14s install with: pip install -r requirements.txt' % pkg)
            ok = False
    for rel in REQUIRED_FILES:
        p = os.path.join(ROOT, *rel.split('/'))
        if os.path.isfile(p):
            print('  OK   %s' % rel)
        else:
            print('  MISS %s' % rel)
            ok = False
    return ok


def main():
    if '--check' in sys.argv:
        sys.exit(0 if check() else 1)
    if not check():
        print('\nPre-check failed. Fix the missing items above before running.')
        sys.exit(1)
    print()
    t_all = time.time()
    for script, desc in STEPS:
        path = os.path.join(CODE, script)
        print('=' * 78)
        print('RUN  %s  --  %s' % (script, desc), flush=True)
        print('=' * 78, flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, '-u', path], cwd=CODE)
        if res.returncode != 0:
            print('FAILED: %s (exit code %d)' % (script, res.returncode))
            sys.exit(res.returncode)
        print('DONE  %s in %.1f s\n' % (script, time.time() - t0), flush=True)
    if '--original' in sys.argv:
        script = 'original_manifest_pipeline.py'
        print('=' * 78)
        print('RUN  %s  --  original submitted pipeline (traceability only)' % script, flush=True)
        print('=' * 78, flush=True)
        res = subprocess.run([sys.executable, '-u', os.path.join(CODE, script)], cwd=CODE)
        if res.returncode != 0:
            print('FAILED: %s (exit code %d)' % (script, res.returncode))
            sys.exit(res.returncode)
    print('ALL DONE in %.1f min. Outputs are in results/.' % ((time.time() - t_all) / 60))


if __name__ == '__main__':
    main()
