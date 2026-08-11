cmake_minimum_required(VERSION 3.20)
project(remove_background_cpp VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(rmb_pipeline
    src/image.cpp
    src/pcd.cpp
    src/extract.cpp
    src/npy.cpp
    src/diff.cpp
    src/graph_cut.cpp
    third_party/pymaxflow_core/maxflow.cpp
    src/repair.cpp
    src/evaluate.cpp
)
target_include_directories(rmb_pipeline
    PUBLIC include
)
target_include_directories(rmb_pipeline
    SYSTEM PRIVATE third_party/stb third_party/pymaxflow_core
)
target_compile_definitions(rmb_pipeline
    PUBLIC RMB_VERSION="${PROJECT_VERSION}"
    PRIVATE PYMAXFLOW_CORE_ONLY
)

if(MSVC)
    target_compile_options(rmb_pipeline PRIVATE /W4 /permissive- /utf-8)
    set_source_files_properties(
        third_party/pymaxflow_core/maxflow.cpp
        PROPERTIES COMPILE_OPTIONS /W0
    )
else()
    target_compile_options(rmb_pipeline PRIVATE -Wall -Wextra -Wpedantic)
    set_source_files_properties(
        third_party/pymaxflow_core/maxflow.cpp
        PROPERTIES COMPILE_OPTIONS -w
    )
endif()

add_executable(remove_background src/main.cpp)
target_link_libraries(remove_background PRIVATE rmb_pipeline)
if(MINGW)
    target_link_options(remove_background PRIVATE -static -static-libgcc -static-libstdc++)
endif()

include(CTest)
if(BUILD_TESTING)
    set(RMB_TEST_SOURCES
        unit_tests
        pcd_depth_tests
        image_npy_diff_tests
        graph_cut_tests
        repair_evaluate_tests
    )
    foreach(test_name IN LISTS RMB_TEST_SOURCES)
        set(test_source "${CMAKE_CURRENT_SOURCE_DIR}/tests/${test_name}.cpp")
        if(NOT EXISTS "${test_source}")
            message(STATUS "Skipping ${test_name}: test source is not included")
            continue()
        endif()
        add_executable(${test_name} ${test_source})
        target_link_libraries(${test_name} PRIVATE rmb_pipeline)
        target_include_directories(${test_name} PRIVATE tests)
        if(MINGW)
            target_link_options(${test_name} PRIVATE
                -static -static-libgcc -static-libstdc++)
        endif()
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()
install(TARGETS remove_background RUNTIME DESTINATION bin)
