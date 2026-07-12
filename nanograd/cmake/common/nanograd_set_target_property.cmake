function(nanograd_set_target_property)
    set(options_args )
    set(one_value_args PROPERTY TARGET)
    set(mutli_value_args VALUE)

    cmake_parse_arguments(wrap "${options_args}" "${one_value_args}"
    "${multi_value_args}" ${ARGN})

    get_target_property(LIBRARY_TYPE ${wrap_TARGET} TYPE)
    set(LOCAL_PROPERTY_NAME ${wrap_PROPERTY})

    if (LIBRARY_TYPE STREQUAL "INTERFACE_LIBRARY")
        set(LOCAL_PROPERTY_NAME INTERFACE_${LOCAL_PROPERTY_NAME})
    else (LIBRARY_TYPE STREQUAL "INTERFACE_LIBRARY")
    endif (LIBRARY_TYPE STREQUAL "INTERFACE_LIBRARY")

    set_property(TARGET ${wrap_TARGET} PROPERTY ${LOCAL_PROPERTY_NAME} ${wrap_VALUE})
endfunction(nanograd_set_target_property)
