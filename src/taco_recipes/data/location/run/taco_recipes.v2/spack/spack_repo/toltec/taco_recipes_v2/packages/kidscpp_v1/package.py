"""The v2 ``kids`` program: kidscpp v1.x with the Spack build port."""

from spack.package import depends_on, version
from spack_repo.builtin.build_systems.cmake import CMakePackage


class KidscppV1(CMakePackage):
    """KIDs data processing for TolTEC, v1.x line (the ``kids`` program)."""

    homepage = "https://toltec-astro.github.io/kidscpp"
    git = "https://github.com/toltec-astro/kidscpp.git"

    # Branch v1.x_spack: 04088da (the Kidscpp of Unity's Citlali, whose
    # `kids` program code equals Unity's 203e45c for reduce-tunes) and the
    # build port onto the packages that build Citlali 4.2.
    version("1-04088da", commit="40689560d02a247c9568e37f872d9a380310aad3")

    depends_on("cxx", type="build")
    depends_on("cmake@3.25:", type="build")
    depends_on("tula-cmake@3.2:3", type="build")

    depends_on("tula@3.1:3+cli+ecsv+eigen+enum+fitting+grppi+logging+netcdf+perflibs+yaml")
    depends_on("re2")
    depends_on("gram-savitzky-golay-v0@1.0-3919a25")

    def cmake_args(self) -> list[str]:
        return [self.define("KIDSCPP_VERSION", str(self.spec.version))]
