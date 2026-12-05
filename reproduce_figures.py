"""Reproduce report plots from archived results, without training or simulation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CS230_FIGURE_OUTPUT=str(output), PYTHONDONTWRITEBYTECODE='1')
    jobs = [('signed_transfer_2d_3d.py', []), ('adaptation_and_map.py', []),
            ('curriculum_success.py', []), ('curriculum_success.py', ['--compare-models']),
            ('sign_relationships.py', [])]
    for filename, flags in jobs:
        subprocess.run([sys.executable, '-B', str(ROOT/'figures'/filename), *flags], env=env, check=True)
        print('Reproduced', filename, ' '.join(flags), flush=True)
    print('PDF, PNG and SVG files:', output)

if __name__ == '__main__':
    main()
