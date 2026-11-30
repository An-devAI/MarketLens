"""Stage an allowlisted, credential-free private Kaggle runtime dataset."""

import argparse
import json
import os
from pathlib import Path

from dotenv import dotenv_values

from marketlens.models import ResearchRequest


def prepare(sources, destination, dataset_id, *, root=None):
    """Derive the request from this snapshot, never from an unrelated example."""
    if len(dataset_id.split('/')) != 2 or not all(dataset_id.split('/')):
        raise ValueError('--dataset-id must be username/dataset-slug')
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    sources, destination = Path(sources), Path(destination)
    raw = sources.read_bytes()
    snapshot = json.loads(raw)
    request = ResearchRequest.model_validate(snapshot['request'])
    wheels = list((root / 'dist').glob('*.whl'))
    if not wheels:
        raise ValueError('Build the runtime wheel first: python -m build')
    wheel = max(wheels, key=lambda path: (path.stat().st_mtime_ns, path.name))
    payloads = {wheel.name: wheel.read_bytes(), 'sources.json': raw,
                'request.json': json.dumps(request.model_dump(), indent=2).encode(),
                'dataset-metadata.json': json.dumps({'title': 'MarketLens Runtime', 'id': dataset_id,
                                                    'licenses': [{'name': 'other'}]}, indent=2).encode()}
    secrets = {value for value in (os.environ.get('TAVILY_API_KEY'),
                                  dotenv_values(root / '.env').get('TAVILY_API_KEY')) if value}
    if any(secret.encode() in raw_bytes for raw_bytes in payloads.values() for secret in secrets):
        raise ValueError('Credential detected in staging; upload aborted')
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    if any(path.name not in payloads or not path.is_file() or path.is_symlink()
           for path in destination.iterdir()):
        raise ValueError('Staging contains unexpected files; choose a fresh destination')
    destination.chmod(0o700)
    for name, contents in payloads.items():
        target = destination / name
        target.write_bytes(contents)
        target.chmod(0o600)
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=Path('outputs/live-collection/sources.json'))
    parser.add_argument('--destination', type=Path, default=Path('/tmp/marketlens-kaggle-data'))
    parser.add_argument('--dataset-id', required=True, help='Your Kaggle username/dataset-slug')
    args = parser.parse_args()
    try:
        prepare(args.sources, args.destination, args.dataset_id)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    print('Staged wheel, public-source snapshot and matching request. Credential scan passed. Keep the Kaggle Dataset private.')


if __name__ == '__main__':
    main()
