"""Verify the exact public rows used for the published Alika scores."""

from contextlib import closing
import hashlib
import json

from tools.forecast_data import TEST_PATH, TRAIN_PATH, VAL_PATH, read_only


ROW_HASHES = {
    TRAIN_PATH: 'b87e51af5e2d86978cec4658280cd52dcefce8862dda53b8d3c44c7da275bbec',
    VAL_PATH: '6e419caa6d450db797d6cd320e95a81cdc0d62f993e430ad3f4b3eb29455379c',
    TEST_PATH: 'a85696f29e91a169f5e9f2b4de332287ae80ead5bc67b3ecf551aaa3b9b383da',
}


def row_hash(path):
    """Hash ordered contents independently of SQLite page layout or journaling."""
    digest = hashlib.sha256()
    with closing(read_only(path)) as db:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables != {'logs', 'images'}:
            raise ValueError(f'Unexpected tables in {path}')
        for row in db.execute('SELECT * FROM logs ORDER BY id'):
            digest.update(json.dumps(row).encode())
        for row in db.execute('SELECT * FROM images ORDER BY id'):
            digest.update(row[-1])
            digest.update(json.dumps(row[:-1]).encode())
    return digest.hexdigest()


def verify_release():
    for path, expected in ROW_HASHES.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. See the data setup in README.md.')
        if row_hash(path) != expected:
            raise ValueError(f'{path} differs from the public data used for the reported scores')


if __name__ == '__main__':
    verify_release()
    print('All three splits match the published data_2 rows.')
