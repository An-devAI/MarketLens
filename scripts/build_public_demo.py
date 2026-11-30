"""Build the read-only public sample viewer without runtime credentials."""

import argparse
import json
import shutil
from pathlib import Path


def build(destination):
    root = Path(__file__).resolve().parents[1]
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    sample = root / 'examples/reports/saas-sample.json'
    report = json.loads(sample.read_text())
    if not report['manifest'].get('sample_origin'):
        raise ValueError('Public demo requires the curated public sample')
    shutil.copyfile(root / 'public-demo/index.html', target / 'index.html')
    shutil.copyfile(sample, target / 'report.json')
    shutil.copyfile(root / 'examples/reports/saas-sample.md', target / 'report.md')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/public-demo'))
    print(build(parser.parse_args().output))
