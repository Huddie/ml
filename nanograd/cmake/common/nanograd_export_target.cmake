function(nanograd_export_target)
    set(options_args NO_HEADER_PATTERN)
    set(one_value_args TARGET_NAME EXPORT_NAME PACKAGE_NAME HEADER_DIRECTORY HEADER_DESTINATION HEADER_PATTERN)
    set(multi_value_args )

    cmake_parse_arguments(wrap "${options_args}" "${one_value_args}"
    "${multi_value_args}" ${ARGN})

    if(NOT wrap_HEADER_DIRECTORY)
        set(wrap_HEADER_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endif(NOT wrap_HEADER_DIRECTORY)

    if(NOT DEFINED wrap_NO_HEADER_PATTERN AND NOT wrap_HEADER_PATTERN)
        set(wrap_HEADER_PATTERN "*.h")
    endif(NOT DEFINED wrap_NO_HEADER_PATTERN AND NOT wrap_HEADER_PATTERN)

    if(NOT wrap_HEADER_DESTINATION)
        message(FATAL_ERROR "HEADER_DESTINATION property must be set for target
        ${wrap_TARGET_NAME}")
    endif(NOT wrap_HEADER_DESTINATION)

    # Set HEADER_ONLY_LIB to true if the library is an INTERFACE_LIBRARY type
    get_target_property(target_type ${wrap_TARGET_NAME} TYPE)
    if (target_type STREQUAL "INTERFACE_LIBRARY")
        set(HEADER_ONLY_LIB TRUE)
    else()
        set(HEADER_ONLY_LIB FALSE)
    endif()

    install(TARGETS ${wrap_TARGET_NAME}
        EXPORT ${wrap_PACKAGE_NAME}_TARGETS
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
    )

    if(wrap_NO_HEADER_PATTERN)
        install(
            DIRECTORY
                ${wrap_HEADER_DIRECTORY}
            DESTINATION
                ${wrap_HEADER_DESTINATION}
        )
    else(wrap_NO_HEADER_PATTERN)
        install(
            DIRECTORY
                ${wrap_HEADER_DIRECTORY}
            DESTINATION
                ${wrap_HEADER_DESTINATION}
            FILES_MATCHING
            PATTERN
            "${wrap_HEADER_PATTERN}"
        )
    endif(wrap_NO_HEADER_PATTERN)

    set_property(TARGET ${wrap_TARGET_NAME} PROPERTY EXPORT_NAME ${wrap_EXPORT_NAME} )
    add_library(${wrap_PACKAGE_NAME}::${wrap_EXPORT_NAME} ALIAS ${wrap_TARGET_NAME})

endfunction(nanograd_export_target)
