"""The v2 preset of the taco_recipes service, projected into a location."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from tolteca_deploy.ops.preset import project_preset

PRESET = (
    Path(__file__).parents[2] / "src/taco_recipes/data/location/run/taco_recipes.v2"
)
JUST = shutil.which("just")
UV = shutil.which("uv")


def _write_program(path: Path, body: str) -> None:
    """Write an executable shell program."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A location with the preset projected and its own ``tolteca_deploy``."""
    root = tmp_path / "location"
    project_preset(PRESET, root / "run" / "taco_recipes")
    _write_program(
        root / ".venv" / "bin" / "tolteca_deploy",
        f'exec "{sys.executable}" -m tolteca_deploy.cli "$@"',
    )
    return root


@pytest.fixture
def service_python(root: Path) -> None:
    """A stand-in for the v2 environment's Python (with PyYAML)."""
    _write_program(
        root / "run" / "taco_recipes" / ".venv" / "bin" / "python",
        f'exec "{sys.executable}" "$@"',
    )


@pytest.fixture
def location_activation(root: Path) -> None:
    """A stand-in for the location's ``dotbashrc`` and its ``citlali`` launcher."""
    (root / "dotbashrc").write_text(
        'export TOLTECA_DEPLOY_ROOT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" '
        '&& pwd -P)"\n'
        'export PATH="$TOLTECA_DEPLOY_ROOT/.venv/bin:$TOLTECA_DEPLOY_ROOT/bin:$PATH"\n'
    )
    _write_program(root / "bin" / "citlali", "echo launcher")


def _activate(root: Path, command: str) -> subprocess.CompletedProcess[str]:
    """Source the service's ``dotbashrc`` in a clean shell, then run *command*."""
    decoys = root.parent / "path"
    for program in ("tolproj", "tolteca", "citlali"):
        _write_program(decoys / program, "echo path")
    dotbashrc = root / "run" / "taco_recipes" / "dotbashrc"
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", f'source "{dotbashrc}" && {command}'],
        cwd=root.parent,
        env={"PATH": f"{decoys}:/usr/bin:/bin", "HOME": str(Path.home())},
        capture_output=True,
        text=True,
        check=False,
    )


def _just(
    root: Path,
    *args: str,
    cwd: Path,
    extra_path: tuple[str, ...] = (),
    home: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a service recipe with ``tolproj`` and ``spack`` decoys first on ``PATH``."""
    decoys = root.parent / "path"
    for program in ("tolproj", "spack"):
        _write_program(decoys / program, "echo path")
    path = ":".join((str(decoys), *extra_path, "/usr/bin", "/bin"))
    return subprocess.run(
        [JUST, "--justfile", str(root / "run" / "taco_recipes" / "justfile"), *args],
        cwd=cwd,
        env={
            "PATH": path,
            "HOME": str(home or root.parent),
            "TOLTECA_DEPLOY_ROOT": str(root),
            **(extra_env or {}),
        },
        capture_output=True,
        text=True,
        check=False,
    )


def _tolproj_config(root: Path) -> dict:
    return yaml.safe_load((root / "run" / "taco_recipes" / "tolproj.yaml").read_text())


@pytest.mark.usefixtures("service_python")
def test_config_names_every_program_by_its_path_in_the_location(root: Path):
    result = _just(root, "config", cwd=root)
    assert result.returncode == 0, result.stderr
    config = _tolproj_config(root)
    service = root / "run" / "taco_recipes"
    assert config["binaries"] == {
        "python_path": str(service / ".venv/bin/python"),
        "tolproj_path": str(service / ".venv/bin/tolproj"),
        "tolteca_path": str(service / ".venv/bin/tolteca"),
        "citlali_path": str(root / "bin/citlali"),
        "kids_path": str(service / "kids/view/bin/kids"),
    }
    assert config["storage"]["project_root"] == str(service / "projects")
    assert config["data_access"]["telescope_root"] == str(root / "run/data_lmt/tel")


@pytest.mark.usefixtures("service_python")
def test_config_merges_location_overrides(root: Path):
    override = root / "run" / "taco_recipes" / "config.d" / "50_local.yaml"
    override.write_text("storage:\n  project_root: /work/projects\n")
    result = _just(root, "config", cwd=root)
    assert result.returncode == 0, result.stderr
    config = _tolproj_config(root)
    assert config["storage"]["project_root"] == "/work/projects"
    assert config["data_access"]["tcs_root"] == str(root / "run/data_lmt/toltec/tcs")


@pytest.mark.usefixtures("service_python")
def test_config_fails_on_an_unset_variable(root: Path):
    override = root / "run" / "taco_recipes" / "config.d" / "50_local.yaml"
    override.write_text("binaries:\n  citlali_path: ${CITLALI_UNSET}/citlali\n")
    result = _just(root, "config", cwd=root)
    assert result.returncode != 0
    assert "binaries.citlali_path: unset environment variable" in result.stderr


@pytest.mark.usefixtures("service_python")
@pytest.mark.parametrize(
    ("recipe", "command"),
    [
        ("tolproj", ()),
        ("copy_raw", ("copy-raw",)),
        ("reduce_tunes", ("reduce-tunes",)),
        ("setup_pointing_reductions", ("setup-pointing-reductions",)),
        ("status", ("status",)),
    ],
)
def test_recipe_runs_tolproj_from_the_service_environment_in_the_caller_folder(
    root: Path, tmp_path: Path, recipe: str, command: tuple[str, ...]
):
    _write_program(
        root / "run" / "taco_recipes" / ".venv" / "bin" / "tolproj",
        'echo service "$PWD" "$TOLPROJ_CONFIG" "$@"',
    )
    work = tmp_path / "work"
    work.mkdir()
    result = _just(root, recipe, "project one", "--no-sbatch", cwd=work)
    assert result.returncode == 0, result.stderr
    config = root / "run" / "taco_recipes" / "tolproj.yaml"
    words = " ".join((*command, "project one", "--no-sbatch"))
    assert result.stdout.strip() == f"service {work} {config} {words}"


@pytest.mark.usefixtures("service_python")
def test_recipe_fails_when_the_service_environment_lacks_tolproj(root: Path):
    result = _just(root, "status", cwd=root)
    assert result.returncode != 0
    assert "path" not in result.stdout


@pytest.mark.usefixtures("service_python")
def test_reduce_runs_the_generated_script_in_its_folder(root: Path, tmp_path: Path):
    folder = tmp_path / "project" / "pointings"
    _write_program(folder / "02_redu.sh", 'echo "$PWD"')
    result = _just(root, "reduce", "project/pointings", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(folder)


def test_build_kids_installs_the_program_with_the_location_spack(
    root: Path, tmp_path: Path
):
    spack_root = tmp_path / "spack"
    log = tmp_path / "spack.log"
    _write_program(spack_root / "bin" / "spack", f'echo "$*" >> "{log}"')
    result = _just(
        root, "build_kids", cwd=root, extra_env={"SPACK_ROOT": str(spack_root)}
    )
    assert result.returncode == 0, result.stderr
    kids = root / "run" / "taco_recipes" / "kids"
    assert log.read_text().splitlines() == [
        f"-e {kids} concretize -f",
        f"-e {kids} install",
    ]
    assert "path" not in result.stdout
    assert (kids / "spack.yaml").read_text() == (
        PRESET / "spack" / "kids.yaml"
    ).read_text()


def test_build_kids_fails_without_the_location_spack(root: Path):
    result = _just(root, "build_kids", cwd=root)
    assert result.returncode != 0
    assert "path" not in result.stdout


def test_kids_environment_uses_the_location_configuration_and_packages(root: Path):
    service = root / "run" / "taco_recipes"
    kids = service / "kids"

    def manifest(name: str) -> dict:
        return yaml.safe_load((service / "spack" / name).read_text())["spack"]

    def resolve(value: str, env: Path) -> Path:
        return Path(value.replace("$env", str(env))).resolve()

    program = manifest("kids.yaml")
    # The location's configuration, and its installed packages as an upstream.
    assert program["include"] == [
        "${TOLTECA_CPP_ENV}/config",
        "${TOLTECA_CPP_ENV}/upstream",
    ]
    store = resolve(program["config"]["install_tree"]["root"], kids)
    assert store == kids.resolve() / "store"
    repo = resolve(program["repos"]["toltec.taco_recipes_v2"], kids)
    assert (repo / "repo.yaml").is_file()
    # tolproj's kids_path (config.d) is the program in the environment's view.
    view = kids / program["view"]["default"]["root"]
    assert view.resolve() == kids.resolve() / "view"


@pytest.mark.usefixtures("service_python", "location_activation")
def test_activation_runs_the_v2_programs_and_citlali_by_name(root: Path):
    venv = root / "run" / "taco_recipes" / ".venv"
    for program in ("tolproj", "tolteca"):
        _write_program(venv / "bin" / program, "echo service")
    (venv / "bin" / "activate").write_text(
        f'export VIRTUAL_ENV="{venv}"\nexport PATH="{venv}/bin:$PATH"\n'
    )
    result = _activate(
        root, 'type -P tolproj tolteca citlali && echo "$TOLPROJ_CONFIG"'
    )
    assert result.returncode == 0, result.stderr
    config = root / "run" / "taco_recipes" / "tolproj.yaml"
    assert result.stdout.split() == [
        str(venv / "bin" / "tolproj"),
        str(venv / "bin" / "tolteca"),
        str(root / "bin" / "citlali"),
        str(config),
    ]
    assert _tolproj_config(root)["binaries"]["tolteca_path"] == str(
        venv / "bin" / "tolteca"
    )


@pytest.fixture
def read_only_config(root: Path, service_python: None, location_activation: None):
    """The service folder and ``tolproj.yaml`` after activation by the maintainer,
    then without write permission, as for another user."""
    service = root / "run" / "taco_recipes"
    (service / ".venv" / "bin" / "activate").write_text("")
    result = _activate(root, "true")
    assert result.returncode == 0, result.stderr
    config = service / "tolproj.yaml"
    config.chmod(0o444)
    service.chmod(0o555)
    yield config
    service.chmod(0o755)
    config.chmod(0o644)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes read-only files")
def test_activation_by_a_user_who_cannot_write_an_unchanged_config(
    root: Path, read_only_config: Path
):
    before = read_only_config.read_text()
    result = _activate(root, 'echo "$TOLPROJ_CONFIG"')
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout.strip() == str(read_only_config)
    assert read_only_config.read_text() == before


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes read-only files")
def test_activation_reports_a_changed_config_it_cannot_write(
    root: Path, read_only_config: Path
):
    # The maintainer changed config.d/ and has not activated since.
    override = root / "run" / "taco_recipes" / "config.d" / "50_local.yaml"
    override.write_text("storage:\n  project_root: /work/projects\n")
    before = read_only_config.read_text()
    result = _activate(root, "true")
    assert "PermissionError" in result.stderr
    assert read_only_config.read_text() == before


@pytest.mark.usefixtures("location_activation")
def test_activation_fails_without_the_v2_environment(root: Path):
    result = _activate(root, "type -P tolproj")
    assert result.returncode != 0
    assert "run: just run taco_recipes sync" in result.stderr


@pytest.mark.usefixtures("location_activation")
@pytest.mark.skipif(UV is None, reason="needs uv")
def test_sync_builds_the_v2_environment_that_activation_uses(root: Path):
    # The user's home holds the Git credentials for the private tolproj
    # repository and the uv cache.
    uv_dir = str(Path(UV).parent)
    result = _just(root, "sync", cwd=root, extra_path=(uv_dir,), home=Path.home())
    assert result.returncode == 0, result.stderr
    venv = root / "run" / "taco_recipes" / ".venv"
    for program in ("python", "tolproj", "tolteca"):
        assert (venv / "bin" / program).is_file()
    result = _activate(root, "type -P tolteca && tolproj config show")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == str(venv / "bin" / "tolteca")
    assert f"tolteca_path: {venv / 'bin' / 'tolteca'}" in result.stdout
    assert f"citlali_path: {root / 'bin' / 'citlali'}" in result.stdout
