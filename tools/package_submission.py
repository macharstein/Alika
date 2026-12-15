"""Export the standalone forecasting project with the three public SQLite files."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tools.compare_forecasts import MODELS, checkpoint_identity
from tools.forecast_data import ROOT, atomic_output
from tools.verify_release import ROW_HASHES, verify_release


def submission_files():
    yield from ('README.md', 'requirements.txt', 'conftest.py', 'pytest.ini',
                'data_2/split_plan.json', 'tools/__init__.py', 'tools/forecast_data.py',
                'tools/compare_forecasts.py', 'tools/verify_release.py',
                'tools/report_studies.py', 'docs/ALIKA_PROJECT_REPORT.pdf')
    for path in ROW_HASHES:
        yield path.relative_to(ROOT).as_posix()
    for file in ('MODEL_REPORT.md', 'catboost.mmd', 'simplecnn.mmd', 'gru.mmd',
                 'forecast_metrics.json', 'forecast_comparison.png', 'forecast_zone_distribution.png',
                 'forecast_accuracy_val.png', 'forecast_accuracy_test.png', 'report_studies.json'):
        yield f'docs/models/{file}'
    for name, (_, checkpoint) in MODELS.items():
        yield checkpoint
        folder = Path(checkpoint).parts[0]
        notebook, test = {
            'simplecnn': ('SimpleCNN_Model.ipynb', 'test_cnn_pipeline.py'),
            'catboost': ('CatBoost_Model.ipynb', 'test_catboost_pipeline.py'),
            'gru': ('GRU_Model.ipynb', 'test_gru_pipeline.py'),
        }[name]
        for file in (notebook, test, 'helpers.py', 'requirements.txt'):
            yield f'{folder}/{file}'


def main():
    verify_release()
    scores = json.loads((ROOT / 'docs/models/forecast_metrics.json').read_text())['models']
    for name in MODELS:
        if scores[name]['sha256'] != checkpoint_identity(name)['sha256']:
            raise ValueError(f'Score the current {name} checkpoint before exporting')
    destination = ROOT / 'dist/Alika-submission.zip'
    with atomic_output(destination) as temporary:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=3) as bundle:
            for name in submission_files():
                bundle.write(ROOT / name, 'Alika/' + name)
    print(destination)


if __name__ == '__main__':
    main()
