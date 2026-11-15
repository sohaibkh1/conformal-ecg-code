#!/bin/bash
# creates the cluster environment: numpy and scipy from the cluster's module, the rest pinned in a venv
set -euo pipefail
module load SciPy-bundle/2023.11-gfbf-2023b
ENV="${ECG_ENV:-$HOME/ecg-env}"
[ -d "$ENV" ] || python -m venv --system-site-packages "$ENV"
source "$ENV/bin/activate"
# keep the module's numpy and scipy, so pip does not replace them
python -m pip freeze --all | grep -iE '^(numpy|scipy)==' > "$ENV/constraints.txt"
python -m pip install --ignore-installed --index-url https://download.pytorch.org/whl/cu121 \
    -c "$ENV/constraints.txt" torch==2.3.0
python -m pip install -c "$ENV/constraints.txt" PyYAML optuna==4.9.0 scikit-learn==1.9.1 wfdb pandas matplotlib
python -c "import torch, numpy, scipy, sklearn, optuna; print(torch.__version__, torch.version.cuda, numpy.__version__, scipy.__version__, sklearn.__version__, optuna.__version__)"
