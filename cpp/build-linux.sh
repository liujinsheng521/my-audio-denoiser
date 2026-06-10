#!/bin/bash
set -e

# 用法: ./build-linux.sh -t rk3588 -a aarch64
# 依赖: aarch64-none-linux-gnu-g++（ARM GCC 10.2）

SCRIPT_DIR=$(cd $(dirname $0); pwd)

# 交叉编译器（Toolchain 路径）
TOOLCHAIN_DIR=/home/alientek/toolchain/gcc-arm-10.2-2020.11-x86_64-aarch64-none-linux-gnu
if [ -z ${GCC_COMPILER} ]; then
    GCC_COMPILER=${TOOLCHAIN_DIR}/bin/aarch64-none-linux-gnu
fi
export CC=${GCC_COMPILER}-gcc
export CXX=${GCC_COMPILER}-g++
export LD_LIBRARY_PATH=${TOOLCHAIN_DIR}/lib:${LD_LIBRARY_PATH}

BUILD_DIR=${SCRIPT_DIR}/build
INSTALL_DIR=${SCRIPT_DIR}/install

# RKNN runtime 路径（使用 SDK 中的 runtime，确保为绝对路径）
DEFAULT_RKNN="${SCRIPT_DIR}/../../../../../rknn_model_zoo/rknn_model_zoo-2.0.0/3rdparty/rknpu2"
if [ -z ${RKNN_RT_PATH} ]; then
    RKNN_RT_PATH=$(cd "${DEFAULT_RKNN}" && pwd)
fi

echo "=== 交叉编译语音降噪 ==="
echo "编译器: ${GCC_COMPILER}"
echo "RKNN:   ${RKNN_RT_PATH}"
echo "构建:   ${BUILD_DIR}"
echo "安装:   ${INSTALL_DIR}"

# 清理
rm -rf ${BUILD_DIR} ${INSTALL_DIR}
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

cmake .. \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER=${CC} \
    -DCMAKE_CXX_COMPILER=${CXX} \
    -DRKNN_RT_PATH=${RKNN_RT_PATH} \
    -DCMAKE_INSTALL_PREFIX=${INSTALL_DIR}

make -j$(nproc)
make install

# ── 复制测试音频到安装目录 ──────────────────────────────────────
TEST_AUDIO_DIR="${SCRIPT_DIR}/../test"
if [ -d "${TEST_AUDIO_DIR}" ]; then
    mkdir -p ${INSTALL_DIR}/test_audio
    cp ${TEST_AUDIO_DIR}/*.wav ${INSTALL_DIR}/test_audio/ 2>/dev/null
    count=$(ls ${INSTALL_DIR}/test_audio/*.wav 2>/dev/null | wc -l)
    echo "测试音频: ${count} 个文件 → ${INSTALL_DIR}/test_audio/"
else
    echo "警告: test/ 目录不存在，跳过复制测试音频"
fi

echo ""
echo "✅ 编译完成!"
echo "安装目录: ${INSTALL_DIR}"
echo ""
echo "部署到板子:"
echo "  scp -r ${INSTALL_DIR}/* user@board:/path/to/denoiser/"
echo ""
echo "板子上运行:"
echo "  ./rknn_denoiser model/denoiser.rknn input.wav output.wav"
