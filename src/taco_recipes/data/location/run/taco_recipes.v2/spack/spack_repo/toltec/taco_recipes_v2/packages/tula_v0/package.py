"""Tula for the v2 ``kids`` program: e8a85c2 with the Spack build port."""

from spack.package import depends_on, version
from spack_repo.builtin.build_systems.cmake import CMakePackage


class TulaV0(CMakePackage):
    """Tula at e8a85c2, the commit Unity's kids v0.1.x was built with."""

    homepage = "https://github.com/toltec-astro/tula"
    git = "https://github.com/toltec-astro/tula.git"

    # Branch kids_v0.1.x_spack: e8a85c2 and the build port.
    version("0-e8a85c2", commit="600c584bba6a1ad9d9f63561ffccb8a7f4ca49ce")

    depends_on("cxx", type="build")
    depends_on("cmake@3.20:", type="build")
