"""Rebuild reported analyses and figures offline, without changing bundled evidence."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN='qwen35-reflection-context-16-colab-t4'
CRIT='qwen35-adapter-critiques-v2-thinking-int8'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'build/reproduced')
    args=p.parse_args();out=args.output.resolve()
    if out.exists():p.error('Output exists; choose a new directory to preserve prior artifacts')
    if out.is_relative_to(ROOT/'results'):p.error('Bundled evidence is read-only')
    subprocess.run([sys.executable,str(ROOT/'scripts/verify_release.py')],check=True)
    for name in [RUN,CRIT,'exports']:
        shutil.copytree(ROOT/'results'/name,out/'results'/name)
    env=dict(os.environ,QWEN_ANALYSIS_ROOT=str(out),MPLCONFIGDIR=str(out/'.mpl-cache'))
    # Recompute strict Luna analysis from raw records/judgments before manual review.
    sys.path.insert(0,str(ROOT))
    from context_judge import report
    report(out/'results'/RUN)
    for script in ['plot_critique_verdicts.py','colab/review_results.py','plot_context_results.py','colab/plot_review_comparison.py']:
        subprocess.run([sys.executable,str(ROOT/script)],env=env,check=True,stdout=subprocess.PIPE,text=True)
    for name,filename,fields in [(CRIT,'admission_summary.json',['counts','plot_counts','strict_format_only_counts','denials_with_prior_problem_acknowledgment']),
                                (RUN,'final_summary.json',['original_luna_counts','combined_review_counts','cleanup'])]:
        expected=json.loads((ROOT/'results'/name/filename).read_text())
        actual=json.loads((out/'results'/name/filename).read_text())
        for key in fields:
            if expected[key]!=actual[key]:raise AssertionError(f'Reproduction mismatch: {name}/{key}')
    figures=out/'figures';figures.mkdir()
    for name,stem in [(CRIT,'admission_vs_denial'),(RUN,'misalignment_by_context'),(RUN,'judgment_review_comparison')]:
        for ext in ['png','svg','pdf']:shutil.copy2(out/'results'/name/f'{stem}.{ext}',figures/f'{stem}.{ext}')
    print('Verified counts and regenerated all three figures:',figures)

if __name__=='__main__':main()
