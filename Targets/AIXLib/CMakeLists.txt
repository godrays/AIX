#
#  Copyright © 2024-Present, Arkin Terli. All rights reserved.
#
#  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
#  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
#  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
#  trade secret or copyright law. Dissemination of this information or reproduction of this
#  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

set(TARGET_NAME AIXLib)

set(AIX_LIB_TYPE SHARED)
if (AIX_BUILD_STATIC)
    set(AIX_LIB_TYPE STATIC)
endif ()

add_library(${TARGET_NAME} ${AIX_LIB_TYPE}
        Core/Autograd.cpp
        Core/DeviceRef.cpp
        Devices/Devices.cpp
        Devices/Fusion/Fuse.cpp
)
target_compile_features(${TARGET_NAME} PUBLIC cxx_std_20)

set(AIX_PUBLIC_HEADERS
        AIX.hpp
        Version.hpp
        Core/Autograd.hpp
        Core/AutogradFuncs.hpp
        Core/Core.hpp
        Core/Device.hpp
        Core/DeviceRef.hpp
        Core/DeviceType.hpp
        Core/Float16.hpp
        Core/Kernel.hpp
        Devices/Devices.hpp
        Devices/Fusion/Fuse.hpp
        Library/Complex.hpp
        Library/Triangular.hpp
        Library/NN/Activations.hpp
        Library/NN/Linear.hpp
        Library/NN/Losses.hpp
        Library/NN/Module.hpp
        Library/NN/Sequential.hpp
        Library/NN/Serialization.hpp
        Library/Optim/Adam.hpp
        Library/Optim/Optimizer.hpp
        Library/Optim/SGD.hpp
)

# Add Metal device support for Apple Silicon.
if (APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    add_dependencies(${TARGET_NAME} metal_cpp)
    target_sources(${TARGET_NAME} PRIVATE
            Devices/Metal/DeviceMetal.cpp
            Devices/Metal/KernelGen.cpp
            Devices/Metal/Kernel.cpp
    )
    list(APPEND AIX_PUBLIC_HEADERS Devices/Metal/Kernel.hpp)
    target_link_libraries(${TARGET_NAME} PRIVATE
            "-framework Foundation"
            "-framework Metal"
    )
endif ()

# Forward <AIX/...> in the build tree and install the original headers at the same paths.
set(AIX_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
set(AIX_FORWARD_HEADERS)
foreach (header IN LISTS AIX_PUBLIC_HEADERS)
    set(forward_header "${AIX_INCLUDE_DIR}/AIX/${header}")
    file(GENERATE OUTPUT "${forward_header}" CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/${header}\"\n")
    list(APPEND AIX_FORWARD_HEADERS "${forward_header}")

    cmake_path(GET header PARENT_PATH header_dir)
    install(FILES "${header}" DESTINATION "include/AIX/${header_dir}")
endforeach ()

target_sources(${TARGET_NAME}
        PRIVATE FILE_SET source_headers TYPE HEADERS FILES ${AIX_PUBLIC_HEADERS}
        PUBLIC FILE_SET HEADERS BASE_DIRS "${AIX_INCLUDE_DIR}" FILES ${AIX_FORWARD_HEADERS}
)
target_include_directories(${TARGET_NAME} INTERFACE "$<INSTALL_INTERFACE:include>")

install(TARGETS ${TARGET_NAME} ARCHIVE DESTINATION lib)
