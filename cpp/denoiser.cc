#include "denoiser.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>

Denoiser::Denoiser() : ctx_(0), io_num_{0}, input_attrs_(nullptr),
                       output_attrs_(nullptr), initialized_(false) {}

Denoiser::~Denoiser() { release(); }

static uint8_t* load_model(const char* path, uint32_t& size) {
    FILE* fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "无法打开: %s\n", path); return nullptr; }
    fseek(fp, 0, SEEK_END);
    size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t* buf = (uint8_t*)malloc(size);
    if (fread(buf, 1, size, fp) != size) {
        fprintf(stderr, "读取失败: %s\n", path);
        free(buf); fclose(fp); return nullptr;
    }
    fclose(fp);
    return buf;
}

int Denoiser::init(const std::string& model_path, int target) {
    uint32_t model_size;
    uint8_t* model_buf = load_model(model_path.c_str(), model_size);
    if (!model_buf) return -1;

    int ret = rknn_init(&ctx_, model_buf, model_size, 0, nullptr);
    free(model_buf);
    if (ret < 0) {
        fprintf(stderr, "rknn_init failed: %d\n", ret);
        return ret;
    }

    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    if (ret < 0) { rknn_destroy(ctx_); return ret; }

    input_attrs_ = new rknn_tensor_attr[io_num_.n_input];
    memset(input_attrs_, 0, sizeof(rknn_tensor_attr) * io_num_.n_input);
    for (uint32_t i = 0; i < io_num_.n_input; i++) {
        input_attrs_[i].index = i;
        rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr));
    }

    output_attrs_ = new rknn_tensor_attr[io_num_.n_output];
    memset(output_attrs_, 0, sizeof(rknn_tensor_attr) * io_num_.n_output);
    for (uint32_t i = 0; i < io_num_.n_output; i++) {
        output_attrs_[i].index = i;
        rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
    }

    initialized_ = true;
    return 0;
}

int Denoiser::inference(const float* input_mag, float* output_mask,
                        int freq_bins, int n_frames) {
    if (!initialized_) return -1;
    int input_size = freq_bins * n_frames;

    // 设置输入
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_FLOAT32;
    inputs[0].size = input_size * sizeof(float);
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = (void*)input_mag;
    inputs[0].pass_through = 0;

    int ret = rknn_inputs_set(ctx_, 1, inputs);
    if (ret < 0) { fprintf(stderr, "rknn_inputs_set: %d\n", ret); return ret; }

    ret = rknn_run(ctx_, nullptr);
    if (ret < 0) { fprintf(stderr, "rknn_run: %d\n", ret); return ret; }

    rknn_output outputs[1];
    memset(outputs, 0, sizeof(outputs));
    outputs[0].want_float = 1;

    ret = rknn_outputs_get(ctx_, 1, outputs, nullptr);
    if (ret < 0) { fprintf(stderr, "rknn_outputs_get: %d\n", ret); return ret; }

    memcpy(output_mask, outputs[0].buf, input_size * sizeof(float));
    rknn_outputs_release(ctx_, 1, outputs);

    return 0;
}

void Denoiser::release() {
    if (initialized_) { rknn_destroy(ctx_); initialized_ = false; }
    delete[] input_attrs_;  input_attrs_ = nullptr;
    delete[] output_attrs_; output_attrs_ = nullptr;
}
