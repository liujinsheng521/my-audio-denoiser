cmake_minimum_required(VERSION 3.10)
project(rknn_denoiser)

# ── 交叉编译需设置 CMAKE_SYSTEM_NAME 和 RKNN_RT_PATH ──────
# export RKNN_RT_PATH=/path/to/rknn-toolkit-lite2/rknpu2/runtime

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT RKNN_RT_PATH)
    set(RKNN_RT_PATH "/usr/local/rknn" CACHE PATH "RKNN runtime path")
endif()

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -ffast-math")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O2 -ffast-math")

# ── RKNN runtime ───────────────────────────────────────────
if(RKNN_RT_PATH)
    if(EXISTS "${RKNN_RT_PATH}/Linux/aarch64/librknnrt.so")
        set(LIBRKNNRT "${RKNN_RT_PATH}/Linux/aarch64/librknnrt.so")
    else()
        set(LIBRKNNRT "${RKNN_RT_PATH}/librknnrt.so")
    endif()
    set(LIBRKNNRT_INCLUDES "${RKNN_RT_PATH}/include")
else()
    find_library(LIBRKNNRT rknnrt PATHS /usr/lib /usr/local/lib)
    set(LIBRKNNRT_INCLUDES "")
endif()

# ── 源文件 ─────────────────────────────────────────────────
file(GLOB SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

add_executable(${PROJECT_NAME}
    main.cc
    denoiser.cc
    audio_utils.cc
)

target_link_libraries(${PROJECT_NAME}
    ${LIBRKNNRT}
    m
    dl
    pthread
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LIBRKNNRT_INCLUDES}
)

# ── 安装 ───────────────────────────────────────────────────
install(TARGETS ${PROJECT_NAME} DESTINATION .)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../checkpoint_demand/model_demand.rknn
        DESTINATION model RENAME denoiser.rknn)
