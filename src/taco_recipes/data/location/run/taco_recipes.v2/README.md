# taco_recipes v2 preset

Run the TolTECA v2 reduction workflow (tolproj and tolteca v1, as on Unity) in
a TolTECA v3 location, until v2 retires. A location selects this preset for its
`taco_recipes` service; `tolteca_deploy` projects it into `run/taco_recipes/`.

| Part | Where it lives in the location |
| --- | --- |
| tolteca v1, tollan v1, tolproj and kidsproc at Unity's commits (tolproj with one packaging fix, so the installed package has every template file), with the versions of Unity's Python environment | `run/taco_recipes/.venv`, from the preset's `uv.lock` |
| The v2 `kids` program (kidscpp v1.x), which `tolproj reduce-tunes` runs | `run/taco_recipes/kids/view/bin/kids`, built by the location's Spack with the packages installed for Citlali |
| tolproj's configuration | `run/taco_recipes/tolproj.yaml`, written from `config.d/` |
| tolproj's projects | `run/taco_recipes/projects/` |
| Citlali | the location's C++ environment (`bin/citlali`) |

## Add the preset to a location

List a `taco_recipes` checkout that has this preset under `location.src` and
select the preset:

```yaml
location:
  src:
    - file:///path/to/taco_recipes
  run:
    data_lmt:
      type: symlink
      path: /path/to/data_lmt
    taco_recipes:
      preset: v2
```

The location's C++ environment builds Citlali with the root spec of the v2
workflow, `citlali@4.2.3+openmp ^kidscpp@3.1.0` (`location.cpp.specs`, with
Citlali `gw_dev_spack` and Kidscpp 3.1.0 as development sources).
`locations/v2_docker/location.yaml` in the `taco_recipes` repository is a
complete location for Docker, and `locations/izar/location.yaml` one for izar.

After `just run update`, build Citlali, then the v2 Python environment and the
v2 `kids` program, from the location folder:

```bash
just cpp concretize
.venv/bin/tolteca_deploy spack install --location .
just run taco_recipes sync
just run taco_recipes build_kids
```

Do not use `just cpp install` here. After the install, it runs the program of
each TolTEC package in the environment, and Kidscpp 3.1.0 installs no `kidscpp`
program, so that check fails. `build_kids` needs an activated location with a
C++ environment. It builds the program with the location's Spack,
configuration and installed packages; what the location lacks is installed
into `run/taco_recipes/kids/`.

## Use the v2 workflow in a shell

Source the service's `dotbashrc`, as you source
`/work/toltec/toltec_shared/dotbashrc_toltec_shared` on Unity:

```bash
source /path/to/location/run/taco_recipes/dotbashrc
```

It activates the location and the v2 Python environment and writes tolproj's
configuration. Then `tolproj`, `tolteca` (v1) and `citlali` run by name, for
example the pointing workflow in a project folder under tolproj's project root
(`run/taco_recipes/projects` unless the location changes it):

```bash
cd /path/to/location/run/taco_recipes/projects/<project>
tolproj copy-raw --no-sbatch
tolproj setup-pointing-reductions
cd pointings
tolteca reduce
```

## Run the workflow from recipes

The service recipes run the same steps without activating a shell, for
scripts and cross-location routes. Run them from the folder where you run
tolproj; each one writes tolproj's configuration first and passes its
arguments to tolproj.

| Step | Recipe |
| --- | --- |
| Copy the raw files of a project, then reduce its tunes | `just run taco_recipes copy_raw <project> --no-sbatch` |
| Reduce the tunes again | `just run taco_recipes reduce_tunes <project> --no-sbatch` |
| Write the pointing reductions | `just run taco_recipes setup_pointing_reductions <project>` |
| Run a written reduction without Slurm | `just run taco_recipes reduce <project>/pointings` |
| Show the state of a project | `just run taco_recipes status <project>` |
| Any other tolproj command | `just run taco_recipes tolproj <command> ...` |

## Change the configuration

The preset's `config.d/00_tolproj.yaml` holds tolproj's settings for a location
without Slurm: projects in `run/taco_recipes/projects`, raw data from
`run/data_lmt`, and every program by its path in the location. Override
settings with a `config.d/50_local.yaml` in the location's `preset_overrides`;
mappings merge and other values replace:

```yaml
    taco_recipes:
      preset: v2
      preset_overrides:
        - path: config.d/50_local.yaml
          data:
            storage:
              project_root: /work/projects
```

Values can use environment variables, such as `${TOLTECA_DEPLOY_ROOT}`. An
unset variable is an error.

## Retire

Select another `taco_recipes` preset in the locations that use this one, then
remove this preset folder and `tests/v2/` from `taco_recipes`. No v3 package
depends on this preset.

## Maintain

- This preset owns the v2 Python environment (`pyproject.toml` and `uv.lock`,
  at Unity's commits and versions), the Spack recipes and environments of the
  v2 `kids` program (`spack/`, at the commit of the backport branch kidscpp
  `v1.x_spack`), the service recipes and
  tolproj's configuration for a location. v1 and v2 compatibility lives only
  here and in the backport branches of the programs it builds.
- After a change to `pyproject.toml`, run `uv lock --project <this folder>` and
  review the lock.
- Recipes start every program by its path in the location, never by a name on
  `PATH`. `dotbashrc` serves interactive shells, as Unity's
  `dotbashrc_toltec_shared` does.
- Run the tests in `tests/v2/` with the Python environment of a development
  location, which provides `tolteca_deploy`: `<location>/.venv/bin/pytest
  tests/v2`. The test that builds the v2 environment needs network access or a
  filled uv cache.
