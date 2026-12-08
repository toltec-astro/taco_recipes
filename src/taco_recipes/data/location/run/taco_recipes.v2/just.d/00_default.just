# v2 reduction workflow: the tolproj steps, run from the service's own
# Python environment with the settings in env.d/ and config.d/. Workflow
# recipes run in the folder you call them from, as tolproj does.

_default:
    @just --list

# Build the v2 Python environment (.venv) from the preset's lock.
sync:
    UV_PROJECT_ENVIRONMENT="{{VENV}}" uv sync --frozen --project "{{SVC_DIR}}"

# Build the v2 `kids` program (kidscpp v0.1.x) with GCC 11.5.0 in the
# service's Spack environments (kids/), with the location's Spack and
# configuration. tolproj runs kids/view/bin/kids.
build_kids:
    mkdir -p "{{KIDS}}/compiler"
    cp "{{SVC_DIR}}/spack/compiler.yaml" "{{KIDS}}/compiler/spack.yaml"
    cp "{{SVC_DIR}}/spack/kids.yaml" "{{KIDS}}/spack.yaml"
    "$SPACK_ROOT/bin/spack" -e "{{KIDS}}/compiler" concretize -f
    "$SPACK_ROOT/bin/spack" -e "{{KIDS}}/compiler" install
    "$SPACK_ROOT/bin/spack" -e "{{KIDS}}" concretize -f
    "$SPACK_ROOT/bin/spack" -e "{{KIDS}}" install

# Write tolproj's configuration ($TOLPROJ_CONFIG) from config.d/.
config:
    "{{DEPLOY}}" run --env_paths "{{SVC_DIR}}/env.d" -- \
        "{{PYTHON}}" "{{SVC_DIR}}/tolproj_config.py" "{{SVC_DIR}}/config.d"

# Run a tolproj command, for example `config show`.
[no-cd, positional-arguments]
tolproj *args: config
    "{{DEPLOY}}" run --env_paths "{{SVC_DIR}}/env.d" -- "{{TOLPROJ}}" "$@"

# Copy a project's raw files, then reduce its tunes (`tolproj copy-raw`).
[no-cd, positional-arguments]
copy_raw *args: config
    "{{DEPLOY}}" run --env_paths "{{SVC_DIR}}/env.d" -- "{{TOLPROJ}}" copy-raw "$@"

# Fit a project's tunes with the v2 `kids` program (`tolproj reduce-tunes`).
[no-cd, positional-arguments]
reduce_tunes *args: config
    "{{DEPLOY}}" run --env_paths "{{SVC_DIR}}/env.d" -- "{{TOLPROJ}}" reduce-tunes "$@"

# Write a project's pointing reductions as tolteca v1 workdirs.
[no-cd, positional-arguments]
setup_pointing_reductions *args: config
    "{{DEPLOY}}" run --env_paths "{{SVC_DIR}}/env.d" -- \
        "{{TOLPROJ}}" setup-pointing-reductions "$@"

# Run a generated reduction (02_redu.sh) in its folder, without Slurm.
[no-cd]
reduce folder: config
    cd "{{folder}}" && "{{DEPLOY}}" run --env_paths "{{SVC_DIR}}/env.d" -- bash 02_redu.sh

# Show a project's status (`tolproj status`).
[no-cd, positional-arguments]
status *args: config
    "{{DEPLOY}}" run --env_paths "{{SVC_DIR}}/env.d" -- "{{TOLPROJ}}" status "$@"
