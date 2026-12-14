# ADIOS2 uses find_package even when its parent has already provided Blosc2
# with add_subdirectory. Accept whichever in-tree library variants are present.
if (NOT TARGET Blosc2::blosc2_shared AND NOT TARGET Blosc2::blosc2_static)
  set(Blosc2_FOUND FALSE)
  return()
endif()

# ADIOS2 prefers the shared target. If c-blosc2 was built static-only, provide
# a non-alias interface target under the shared name as a static fallback.
if (NOT TARGET Blosc2::blosc2_shared AND TARGET Blosc2::blosc2_static)
  add_library(Blosc2::blosc2_shared INTERFACE IMPORTED GLOBAL)
  set_property(TARGET Blosc2::blosc2_shared PROPERTY INTERFACE_LINK_LIBRARIES blosc2_static)
endif()

file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/../../external/c-blosc2/include/blosc2.h"
     _porturb_blosc2_version_line REGEX "^#define BLOSC2_VERSION_STRING")
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" Blosc2_VERSION "${_porturb_blosc2_version_line}")

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Blosc2 REQUIRED_VARS Blosc2_VERSION VERSION_VAR Blosc2_VERSION)
