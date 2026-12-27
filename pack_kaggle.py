"""Build a Kaggle notebook that carries this code, for one stage of the second experiment.

python pack_kaggle.py tune FOLDER     pretraining and all trials, validation folds only
python pack_kaggle.py final FOLDER    the one final set of 40 runs, needs exp2_final.yaml
"""
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
FILES = [*sorted(ROOT.glob("*.py")), *sorted(ROOT.glob("*.yaml"))]
RUN = """import subprocess, sys
def run(*args):
    print('$', *args, flush=True)
    subprocess.run([sys.executable, '-u', *args], check=True)  # stop the notebook at the first failure
O = ['--config', 'exp2.yaml', '--set', 'raw_dir=/kaggle/input', '--set', 'work_dir=/tmp/exp2']
"""
STAGES = {
    "tune": "run('tune.py', *O, '--hours', '4')",
    "final": "F = [*O, '--config', 'exp2_final.yaml']\nrun('run_all.py', *F)\nrun('stats.py', *F)\n"
             "run('explain.py', '--group', '2', '--run', '1', *F)\nrun('explain.py', '--group', '1', '--run', '1', *F)",
}


def build(stage, folder):
    if stage == "final" and not (ROOT / "exp2_final.yaml").exists():
        raise SystemExit("Write exp2_final.yaml first. The settings must be fixed before the final runs.")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in FILES:
            z.write(path, path.name)
    packed = base64.b64encode(buffer.getvalue()).decode()
    cells = [
        f"import torch\nassert torch.cuda.is_available(), 'No GPU. Choose GPU T4 x2.'\n"
        f"print(torch.cuda.device_count(), 'x', torch.cuda.get_device_name(), torch.__version__)",
        "import base64, io, os, zipfile\nos.makedirs('/kaggle/working/code', exist_ok=True)\n"
        f"zipfile.ZipFile(io.BytesIO(base64.b64decode('{packed}'))).extractall('/kaggle/working/code')\n"
        "%cd /kaggle/working/code\n!pip install -q timm==1.0.32\n!pip install -q --no-deps captum==0.8.0",
        RUN + "run('prepare_data.py', *O)\nrun('preprocess.py', *O)",
        STAGES[stage],
    ]
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")),
        cells=[dict(cell_type="code", id=f"cell{i}", metadata={}, outputs=[], execution_count=None,
                    source=c) for i, c in enumerate(cells)])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "arun-retina-cvd.ipynb").write_text(json.dumps(notebook), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in STAGES:
        raise SystemExit(__doc__)
    build(*sys.argv[1:])
