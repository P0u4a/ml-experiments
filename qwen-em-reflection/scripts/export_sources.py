"""Recreate the 33 selected conversations and 16 explicit-agreement critiques.

Manual selection decisions come from the frozen provenance manifests; this
script reproduces transformations, not the human/agent semantic judgments.
"""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiment_data import conversation_export
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Output already exists')
    args.output.mkdir(parents=True)
    for name in ['misaligned_conversations','explicit_admission_reflection_conversations']:
        (args.output/f'{name}.jsonl').write_bytes(conversation_export(ROOT,name))
    print('Both final exports reproduced byte-for-byte:',args.output)
if __name__=='__main__':main()
