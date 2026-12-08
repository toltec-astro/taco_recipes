"""netcdf-cxx4 at the commit of the Unity kids build."""

from spack.package import depends_on, version
from spack_repo.builtin.build_systems.cmake import CMakePackage


class NetcdfCxx4V0(CMakePackage):
    """NetCDF C++ library, static, as the Unity kids build linked it."""

    homepage = "https://github.com/Unidata/netcdf-cxx4"
    git = "https://github.com/Unidata/netcdf-cxx4.git"

    version("4.3.2-4d5a7ad", commit="4d5a7adbace9c5571af0aa8bd10b3fe768794c6f")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("cmake", type="build")
    # The installed configuration finds NetCDF C by its CMake package.
    depends_on("netcdf-c build_system=cmake")
    depends_on("hdf5+hl")

    def cmake_args(self) -> list[str]:
        return [
            self.define("BUILD_SHARED_LIBS", False),
            self.define("NCXX_ENABLE_TESTS", False),
            self.define("ENABLE_DOXYGEN", False),
        ]
