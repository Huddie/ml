add_subdirectory(scalar_playground)
add_subdirectory(value_playground)
add_subdirectory(nn_playground)

if(Matplot++_FOUND)
    add_subdirectory(plot_playground)
endif()
