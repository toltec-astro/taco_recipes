"""The v2 ``kids`` program: kidscpp v0.1.x with the Spack build port."""

from spack.package import depends_on, version
from spack_repo.builtin.build_systems.cmake import CMakePackage


class KidscppV0(CMakePackage):
    """KIDs data processing for TolTEC, v0.1.x line (the ``kids`` program)."""

    homepage = "https://toltec-astro.github.io/kidscpp"
    git = "https://github.com/toltec-astro/kidscpp.git"

    # Branch v0.1.x_spack: 203e45c (the program on Unity) and the build port.
    version("0.1-203e45c", commit="d896ddc68d71eb3e82b2c59fa809d72d61250279")

    depends_on("cxx", type="build")
    depends_on("cmake@3.20:", type="build")

    depends_on("tula-v0@0-e8a85c2")
    # The versions of the Unity build (Conan); RE2 the closest Spack has.
    depends_on("fmt@8.1.1")
    depends_on("spdlog@1.10.0")
    depends_on("yaml-cpp@0.7.0")
    depends_on("eigen@3.4.0")
    depends_on("ceres-solver@2.0.0")
    depends_on("re2@2021-06-01")
    # The FetchContent commits of the Unity build.
    depends_on("tula-meta-enum@2020.06.15")
    depends_on("tula-bitmask@2019.02.19")
    depends_on("tula-grppi@2020.06.11")
    depends_on("tula-csv-parser@2020.06.12")
    depends_on("clipp-v0@1.2.3-02783b6")
    depends_on("netcdf-cxx4-v0@4.3.2-4d5a7ad")
    depends_on("gram-savitzky-golay-v0@1.0-3919a25")

    def cmake_args(self) -> list[str]:
        return [self.define("KIDSCPP_VERSION", str(self.spec.version))]
