"""Run data-free local checks with the current Python interpreter."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
for name in ('test_balanced_pipeline.py', 'test_multipatient.py', 'test_dataset_experiments.py'):
    print(f'Running {name}', flush=True)
    subprocess.run([sys.executable, '-B', str(root / 'code' / name)], cwd=root, check=True)
print('All local checks passed.', flush=True)
