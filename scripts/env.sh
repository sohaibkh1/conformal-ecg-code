# sourced by the job scripts
if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
        [ -f "$f" ] && . "$f" && break
    done
fi
module load SciPy-bundle/2023.11-gfbf-2023b
source "${ECG_ENV:-$HOME/ecg-env}/bin/activate"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
