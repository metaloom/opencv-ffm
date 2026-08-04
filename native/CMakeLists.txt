cmake_minimum_required(VERSION 3.16)
project(opencv_ffm C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Find OpenCV – set OpenCV_DIR via cmake -DOpenCV_DIR=... or environment
if(DEFINED ENV{OpenCV_DIR} AND NOT OpenCV_DIR)
    set(OpenCV_DIR $ENV{OpenCV_DIR} CACHE PATH "Path to OpenCV build directory")
endif()

if(OpenCV_DIR)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc video videoio objdetect PATHS ${OpenCV_DIR} NO_DEFAULT_PATH)
else()
    find_package(OpenCV REQUIRED COMPONENTS core imgproc video videoio objdetect)
endif()

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include dirs: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

# Do not bake the OpenCV build tree of whichever machine compiled this into the library. The .so
# ships inside the jar, so an rpath pointing at a source checkout is meaningless everywhere except
# that one machine -- and on that machine it is actively harmful, because DT_RUNPATH is searched
# before the ld.so cache: a stale local OpenCV build shadows the maintained system one of the same
# version. Seen as libopencv_ffm.so failing to load with "libavcodec.so.61: cannot open shared
# object file" after a system FFmpeg bump, while the system OpenCV 4.10 was current and fine.
set(CMAKE_SKIP_BUILD_RPATH TRUE)

add_library(opencv_ffm SHARED opencv_ffm.cpp)

target_include_directories(opencv_ffm PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(opencv_ffm PRIVATE ${OpenCV_LIBS})

# Set SONAME
set_target_properties(opencv_ffm PROPERTIES
    SOVERSION 1
    VERSION 1.0.0
    OUTPUT_NAME opencv_ffm
)
