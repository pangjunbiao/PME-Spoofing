"""One project tool for the five selected TEX-CUP supplementary analyses."""
from pathlib import Path
import argparse
import sys

PROJECT_ROOT=Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    choices={
        'pme':'pme',
        'paired-scales':'paired',
        'readout-factorial':'factorial',
        'decision-cost':'cost',
        'component-intervals':'intervals',
        'collect':'collect'}
    parser=argparse.ArgumentParser(description=__doc__,usage='%(prog)s ANALYSIS [options]')
    parser.add_argument('analysis',choices=tuple(choices),help='Use ANALYSIS --help for its options')
    if not argv or argv[0] in ('-h','--help'):
        parser.print_help()
        return 0
    if argv[0] not in choices:
        parser.error('Unknown analysis: '+argv[0])
    key=choices[argv[0]]
    if key=='collect':
        from src.experiments.supplementary_r2.collect import main as collect
        return collect(PROJECT_ROOT,argv[1:])
    from src.experiments.supplementary_r2.cli import main as run
    return run(PROJECT_ROOT,key,argv[1:])


if __name__=='__main__':
    raise SystemExit(main())
