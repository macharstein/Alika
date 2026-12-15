"""Recreate the public data_2 release from Alika's recorded 6.1 source snapshot."""

import argparse
import hashlib
import json

from lionsim import __version__
from lionsim.build_dataset import build_split
from lionsim.config import load_config
from lionsim.sqlite_common import ROOT, db_path, digest, meta_path, read_plan


PLAN = ROOT / 'data_2/split_plan.json'
# The original frozen Git object is absent from the distributed history.
# Pin the complete source snapshot used for the successful reconstruction.
SOURCE_SHA256 = '7b8d95d1ec7ac025868519089d16adf56d02fe89199b6c4d200d3e57e8012f86'
PLAN_DIGEST = 'eea2e83a221efb2034ddbe1c7d1abf5c7fe19de293e069a95ad2f81312ea90d2'


def checked_inputs():
    plan = read_plan(PLAN)
    if digest(plan) != PLAN_DIGEST or plan['package_version'] != __version__:
        raise ValueError('Expected the original data_2 split plan and LionSim version')
    hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (ROOT / 'lionsim').glob('*.py')}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if fingerprint != SOURCE_SHA256:
        raise ValueError('LionSim source differs from the recorded reconstruction')
    config = load_config().to_dict()
    config_hash = hashlib.sha256((ROOT / 'default_config.json').read_bytes()).hexdigest()
    if digest(config) != plan['config_hash'] or config_hash != plan['default_config_sha256']:
        raise ValueError('Configuration differs from the data_2 release')
    return plan, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Choose at least one worker')
    plan, config = checked_inputs()
    for name, part in plan['splits'].items():
        database = db_path(PLAN, part)
        if database.exists() and not meta_path(database).exists():
            raise ValueError(f'Cannot resume {database} without its metadata')
        while True:
            result = build_split(PLAN, plan, name, config, args.workers,
                                 resume=meta_path(database).exists())
            if result['complete']:
                print(f'{name} complete', flush=True)
                break


if __name__ == '__main__':
    main()
