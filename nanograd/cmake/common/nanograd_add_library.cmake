function(nanograd_add_library)
    set(options_args )
    set(one_value_args TARGET_NAME EXPORT_NAME INCLUDE_DIRECTORY SOURCE_GROUP_INCLUDE_PREFIX)
    set(multi_value_args SOURCES HEADERS INTERFACE_LIBS PUBLIC_LIBS PRIVATE_LIBS)

    cmake_parse_arguments(wrap "${options_args}" "${one_value_args}"
    "${multi_value_args}" ${ARGN})

    foreach(file IN ITEMS ${wrap_SOURCES})
        get_filename_component(ABS_PATH ${file} REALPATH)
        list(APPEND ABS_SOURCES_PATH ${ABS_PATH})
    endforeach()

    foreach(file IN ITEMS ${wrap_HEADERS})
        get_filename_component(ABS_PATH ${file} REALPATH)
        list(APPEND ABS_HEADERS_PATH ${ABS_PATH})
    endforeach()

    if(wrap_SOURCES)
        set(LIBRARY_TYPE PUBLIC)
        add_library(${wrap_TARGET_NAME} ${wrap_SOURCES} ${wrap_HEADERS})

        if(ABS_SOURCES_PATH)
            nanograd_set_target_property(
                TARGET ${wrap_TARGET_NAME}
                PROPERTY NANOGRAD_SOURCES
                VALUE ${ABS_SOURCES_PATH}
            )
        endif(ABS_SOURCES_PATH)
    else(wrap_SOURCES)
        set(LIBRARY_TYPE INTERFACE)
        add_library(${wrap_TARGET_NAME} INTERFACE)
    endif(wrap_SOURCES)

    if(ABS_HEADERS_PATH)
        nanograd_set_target_property(
            TARGET ${wrap_TARGET_NAME}
            PROPERTY NANOGRAD_HEADERS
            VALUE ${ABS_HEADERS_PATH}
        )
    endif(ABS_HEADERS_PATH)

    nanograd_set_target_property(
        TARGET ${wrap_TARGET_NAME}
        PROPERTY NANOGRAD_INCLUDE_PATH_PREFIX
        VALUE "${CMAKE_CURRENT_SOURCE_DIR}/${wrap_SOURCE_GROUP_INCLUDE_PREFIX}"
    )

    nanograd_set_target_property(
        TARGET ${wrap_TARGET_NAME}
        PROPERTY NANOGRAD_SRC_PATH_HEADERS
        VALUE "${CMAKE_CURRENT_SOURCE_DIR}/src"
    )

    if(wrap_INCLUDE_DIRECTORY)
        set(HEADER_DIRECTORY ${wrap_INCLUDE_DIRECTORY})
        set(BUILD_INCLUDE_DIRECTORY ${wrap_INCLUDE_DIRECTORY})
    else()
        set(HEADER_DIRECTORY include/)
        set(BUILD_INCLUDE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include)
    endif(wrap_INCLUDE_DIRECTORY)

    target_include_directories(${wrap_TARGET_NAME}
    ${LIBRARY_TYPE}
        $<BUILD_INTERFACE:${BUILD_INCLUDE_DIRECTORY}>
        $<INSTALL_INTERFACE:include>
    )

    target_link_libraries (${wrap_TARGET_NAME}
        INTERFACE
            ${wrap_INTERFACE_LIBS}
        PUBLIC
            ${wrap_PUBLIC_LIBS}
        PRIVATE
            ${wrap_PRIVATE_LIBS}
    )

    if(NANOGRAD_EMBEDDED)
        if(LIBRARY_TYPE STREQUAL INTERFACE)
            target_compile_definitions(${wrap_TARGET_NAME}
                INTERFACE
                NANOGRAD_EMBEDDED=1
            )
        else(LIBRARY_TYPE STREQUAL INTERFACE)
            target_compile_definitions(${wrap_TARGET_NAME}
                PRIVATE
                NANOGRAD_EMBEDDED=1
            )
        endif(LIBRARY_TYPE STREQUAL INTERFACE)
    endif(NANOGRAD_EMBEDDED)

    nanograd_export_target(
        TARGET_NAME ${wrap_TARGET_NAME}
        EXPORT_NAME ${wrap_EXPORT_NAME}
        PACKAGE_NAME Nanograd
        HEADER_DIRECTORY ${HEADER_DIRECTORY}
        HEADER_DESTINATION include
        NO_HEADER_PATTERN
    )
endfunction(nanograd_add_library)
