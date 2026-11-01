"""Create a fresh Colab input bundle from the published frozen jobs; no GPU allocation."""
import sys
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiment_data import artifact_bytes
SOURCE=ROOT/'results/qwen35-reflection-context-16-colab-t4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();out=args.output.resolve()
    if out.exists():p.error('Use a new output directory')
    out.mkdir(parents=True)
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    manifest['release_source_manifest_sha256']=sha(SOURCE/'manifest.json')
    # Generation consumes the frozen jobs, not the upstream benchmark dataset.
    manifest['artifact_sha256'].pop('first_plot_questions.yaml', None)
    for name,digest in manifest['artifact_sha256'].items():
        (out/name).write_bytes(artifact_bytes(SOURCE,name))
    manifest['historical_code_sha256']=manifest['config']['code_sha256'].copy()
    manifest['config']['code_sha256']={}
    # Fresh-run identity records the portable release code, without modifying original manifests.
    for name in ['context_judge.py','context_judge_rubric.txt','context_judge_schema.json','context_attention.py','context_stopping.py','t4_runtime.py']:
        manifest['config']['code_sha256'][name]=sha(ROOT/name)
    (out/'prepared_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    members=['jobs.jsonl','histories.json','reflection_source.jsonl','prepared_manifest.json']
    with zipfile.ZipFile(out/'inputs.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in members:z.write(out/name,name)
        for src in [ROOT/'colab/remote_experiment.py',ROOT/'context_attention.py',ROOT/'context_stopping.py',ROOT/'t4_runtime.py']:z.write(src,src.name)
    print(out/'inputs.zip')
    print('Bundle prepared. Remote entry point: remote_experiment.py; initialize(bits=4).')
if __name__=='__main__':main()
