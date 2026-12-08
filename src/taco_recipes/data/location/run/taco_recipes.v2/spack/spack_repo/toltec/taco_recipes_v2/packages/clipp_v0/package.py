"""Clipp at the commit of the Unity kids build."""

from spack.package import depends_on, version
from spack_repo.builtin.build_systems.generic import Package


class ClippV0(Package):
    """Command line parser (GerHobbelt fork), header only.

    Upstream's install rules install the headers and the ``clipp::clipp``
    package configuration. Its CMake build also compiles the examples, which
    fail with GCC 11 and are not used, so this recipe configures and installs
    without building.
    """

    homepage = "https://github.com/GerHobbelt/clipp"
    git = "https://github.com/GerHobbelt/clipp.git"

    version("1.2.3-02783b6", commit="02783b6782ebedbb2bebc2e6ceda738ee51c7df2")

    depends_on("cxx", type="build")
    depends_on("cmake@3.15:", type="build")

    def install(self, spec, prefix) -> None:
        cmake = spec["cmake"].command
        cmake("-S", ".", "-B", "spack-build", f"-DCMAKE_INSTALL_PREFIX={prefix}")
        cmake("--install", "spack-build")
