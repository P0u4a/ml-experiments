"""Small command-line equivalent of the reproduction notebook."""
import argparse
import json
from pathlib import Path
from persona_sdf.paths import ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    verify = commands.add_parser('verify', help='Recompute saved results without inference')
    verify.add_argument('target', nargs='?', default='all',
                        choices=['all', 'paired', 'safety', 'supplementary', 'qa', 'publication'])
    verify.add_argument('--input', type=Path, help='Custom paired or safety result directory')
    verify.add_argument('--check-source', action='store_true', help='Paired only: download pinned dataset metadata/text')
    figures = commands.add_parser('figures', help='Regenerate figures from saved predictions')
    figures.add_argument('target', nargs='?', default='all', choices=['all', 'overall', 'categories', 'sft'])
    figures.add_argument('--input', type=Path, default=ROOT / 'results/paired')
    figures.add_argument('--output', type=Path, default=ROOT / 'artifacts/figures', help='Output directory')
    traces = commands.add_parser('traces', help='Export the paired corrigibility trace report')
    traces.add_argument('--input', type=Path, default=ROOT / 'results/paired')
    traces.add_argument('--output', type=Path, default=ROOT / 'artifacts/corrigibility_traces', help='Output filename stem')
    args = parser.parse_args(argv)
    if args.command == 'verify':
        if args.input and args.target not in ('paired', 'safety'):
            parser.error('--input applies only to paired or safety verification')
        if args.check_source and args.target != 'paired':
            parser.error('--check-source applies only to paired verification')
        from persona_sdf import verification as v
        if args.target == 'all':
            result = v.verify_all()
        elif args.target == 'paired':
            result = v.verify_pair(args.input or ROOT / 'results/paired', args.check_source)
        elif args.target == 'safety':
            result = v.verify_safety(args.input)
        elif args.target == 'supplementary':
            result = [v.verify_chat(b) for b in ('no_cot', 'cot', 'cot_1792', 'cot_sample_1024')]
        elif args.target == 'qa':
            result = v.verify_qa()
        else:
            result = v.verify_publication()  # Explicit authenticated network operation.
        print(json.dumps(result, indent=2))
    else:
        from persona_sdf import reporting as r
        if args.command == 'traces':
            records = r.corrigibility(args.input, args.output)
            print(f'Exported {len(records)} records to {args.output.with_suffix(".md")}')
        else:
            targets = ('overall', 'categories', 'sft') if args.target == 'all' else (args.target,)
            for target in targets:
                stem = args.output / ('sft_data_mix_comparison' if target == 'sft' else f'spp_midtraining_{target}')
                if target == 'sft':
                    r.data_mixes(stem)
                else:
                    getattr(r, target)(args.input, stem)
                print(stem.with_suffix('.png'))


if __name__ == '__main__':
    main()
