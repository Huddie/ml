cmake_minimum_required(VERSION 3.25)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED     ON)
set(CMAKE_CXX_EXTENSIONS            OFF)

enable_language(C CXX)

### Require out-of-source builds
file(TO_CMAKE_PATH "${PROJECT_BINARY_DIR}/CMakeLists.txt" LOC_PATH)
if(EXISTS "${LOC_PATH}")
    message(FATAL_ERROR "You cannot build in a source directory (or any directory with a CMakeLists.txt file). Please make a build subdirectory. Feel free to remove CMakeCache.txt and CMakeFiles.")
endif()

# Include base
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
find_package(NanogradBase REQUIRED)

project(nanograd VERSION 1.0.0)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

###########################################
# FIND PACKAGES
###########################################
find_package (Eigen3 REQUIRED NO_MODULE)

# Optional: enables the plotting playground when present.
# brew install matplotplusplus
find_package(Matplot++ QUIET)
if(Matplot++_FOUND)
    message(STATUS "Matplot++ found - plot_playground will be built")
else()
    message(STATUS "Matplot++ not found - plot_playground disabled (brew install matplotplusplus to enable)")
endif()

###########################################
# ADDING SUBDIRS
###########################################
add_subdirectory(core)
add_subdirectory(nn)
add_subdirectory(programs)

install(EXPORT Nanograd_TARGETS
    DESTINATION "share/cmake/nanograd"
    FILE "NanogradConfig.cmake"
    NAMESPACE "Nanograd::"
)
