#ifndef DENOISER_H
#define DENOISER_H

#include "rknn_api.h"
#include <vector>
#include <string>

class Denoiser {
public:
    Denoiser();
    ~Denoiser();

    // 加载 RKNN 模型，初始化 runtime
    int init(const std::string& model_path, int target = -1);

    // 对单帧幅度谱 [1, 1, 201, 100] 推理 → mask [1, 1, 201, 100]
    int inference(const float* input_mag, float* output_mask,
                  int freq_bins, int n_frames);

    // 释放资源
    void release();

private:
    rknn_context ctx_;
    rknn_input_output_num io_num_;
    rknn_tensor_attr* input_attrs_;
    rknn_tensor_attr* output_attrs_;
    bool initialized_;
};

#endif // DENOISER_H
