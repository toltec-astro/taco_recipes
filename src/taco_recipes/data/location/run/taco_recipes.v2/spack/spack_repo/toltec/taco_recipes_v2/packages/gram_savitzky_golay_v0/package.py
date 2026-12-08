"""gram_savitzky_golay at the commit of the Unity kids build."""

from spack.package import depends_on, version
from spack_repo.builtin.build_systems.cmake import CMakePackage


class GramSavitzkyGolayV0(CMakePackage):
    """Savitzky-Golay filtering with Gram polynomials."""

    homepage = "https://github.com/arntanguy/gram_savitzky_golay"
    git = "https://github.com/arntanguy/gram_savitzky_golay.git"

    # The CMake build uses the jrl-cmakemodules submodule.
    version(
        "1.0-3919a25",
        commit="3919a2552254aa7cf36744edb90b736fd6ae1a84",
        submodules=True,
    )

    depends_on("cxx", type="build")
    depends_on("cmake@3.1:", type="build")
    depends_on("eigen@3.4.0")
    depends_on("boost")

    def cmake_args(self) -> list[str]:
        return [self.define("BUILD_TESTS", False)]
