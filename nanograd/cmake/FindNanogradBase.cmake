cmake_minimum_required(VERSION 3.15)

set(NanogradBase_PATH ${CMAKE_CURRENT_LIST_DIR})

# Include
include("${NanogradBase_PATH}/common/nanograd_add_executable.cmake")
include("${NanogradBase_PATH}/common/nanograd_set_target_property.cmake")
include("${NanogradBase_PATH}/common/nanograd_add_library.cmake")
include("${NanogradBase_PATH}/common/nanograd_export_target.cmake")
