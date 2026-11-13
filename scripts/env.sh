# sourced by the job scripts
module load SciPy-bundle/2023.11-gfbf-2023b
source "${ECG_ENV:-$HOME/ecg-env}/bin/activate"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
