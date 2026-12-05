"""Check archived records and import scientific entry points in isolated processes."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = 'experiments/structural_generalization'
NOVEL = STUDY + '/graph_map_exploration/extended_study/novel_families'
MECHANISM = STUDY + '/mechanism/family_transfer/training_correspondence'

def records():
    manifest = json.loads((ROOT/'provenance/manifest.json').read_text())
    for row in manifest['files']:
        path = ROOT/row['destination']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['packaged_sha256'], path
    for path in ROOT.rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    summary = json.loads((ROOT/'results/novel/final_supplement.json').read_text())
    for method in ['affine','set','robust_gp','attention']:
        key = 'core/'+method
        assert len(summary['cohorts'][key]) == 12
        for role in ['matching','permuted']:
            result = summary['models'][key]['smooth/0.75/16/'+role+'/hit']
            assert len(result['repeats']) == 12
            np.testing.assert_allclose(np.mean(result['repeats']), result['mean'], atol=1e-12)
    for course in ['signed','four','diverse','mixed']:
        assert len(summary['cohorts']['curriculum/'+course]) == 8
    attention = summary['models']['core/attention']
    assert round(attention['smooth/0.75/16/matching/hit']['mean'],1) == 49.0
    assert round(attention['smooth/0.75/16/permuted/hit']['mean'],1) == 29.9
    assert round(summary['models']['core/robust_gp']['smooth/0.75/16/matching/hit']['mean'],1) == 48.7
    print('Verified',len(manifest['files']),'file hashes, source syntax, repeat means and cohort counts.',flush=True)

def imports():
    targets = ['experiments/action_map_transfer/learner.py', 'experiments/action_map_transfer/study_data.py',
               'experiments/action_map_transfer/evaluate_map.py', 'experiments/reach3d_reliability/train.py',
               'experiments/reach3d_reliability/evaluate.py', MECHANISM+'/score.py', MECHANISM+'/analyze.py',
               NOVEL+'/run.py', NOVEL+'/gp_maps.py', NOVEL+'/diversity.py', NOVEL+'/moment_complexity.py', NOVEL+'/uncertain_bits.py']
    for target in targets:
        path=ROOT/target
        # A fresh interpreter prevents generic historical module names (worlds,
        # physics, evaluate, run) from colliding across different studies.
        code = f'''
import runpy,sys
from pathlib import Path
root=Path({str(ROOT)!r})
sys.path.insert(0,str(root/{str(path.parent.relative_to(ROOT))!r}))
ns=runpy.run_path({str(path)!r},run_name='package_import_check')
bad=[]
for module in list(sys.modules.values()):
 p=getattr(module,'__file__',None)
 if p and ('cs230_adaptive_planning' in str(p) or 'cs230_structural_adaptation/experiments' in str(p).replace('\\\\','/')) and 'site-packages' not in str(p) and '.python' not in str(p):bad.append(str(p))
assert not bad, bad
'''
        result=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(target+'\n'+result.stdout+'\n'+result.stderr)
        print('Imported',target,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imports',action='store_true',help='Also check model/simulator imports; requires full requirements.txt')
    args=parser.parse_args()
    records()
    if args.imports:imports()
