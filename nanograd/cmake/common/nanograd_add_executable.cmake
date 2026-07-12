function(nanograd_add_executable)
  set(options_args )
  set(one_value_args TARGET_NAME)
  set(multi_value_args HEADERS SOURCES PRIVATE_LIBS)

  cmake_parse_arguments(wrap "${options_args}" "${one_value_args}"
    "${multi_value_args}" ${ARGN})

  add_executable(${wrap_TARGET_NAME} ${wrap_HEADERS} ${wrap_SOURCES})

  target_compile_options(${wrap_TARGET_NAME} PRIVATE -Wall -Werror
    -Wconditional-uninitialized -Wimplicit-fallthrough  -Wswitch -Wrange-loop-analysis
    -Wstring-conversion -Wsometimes-uninitialized -Wbool-conversion)

  target_link_libraries(${wrap_TARGET_NAME} ${wrap_PRIVATE_LIBS})

endfunction(nanograd_add_executable)
