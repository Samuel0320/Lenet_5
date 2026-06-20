
#include "stdio.h"
#include "lenet.h"

// poollayer.c
// pooling後特徵圖尺寸/stride
void average_pooling(Tensor *input, Tensor *output, double *pool_w, double *pool_b, int stride) {

    output->channels = input->channels;
    output->height = input->height / stride;
    output->width = input->width / stride;

    for (int c = 0; c < output->channels; c++) {
        for (int oh = 0; oh < output->height; oh++) {
            for (int ow = 0; ow < output->width; ow++) {
                double sum = 0.0;
                
                // 加總區域內的像素 (2x2)
                for (int i = 0; i < stride; i++) {
                    for (int j = 0; j < stride; j++) {
                        sum += input->data[c][oh * stride + i][ow * stride + j];
                    }
                }
                // 乘上該層權重並加上偏差值
                sum = sum * pool_w[c] + pool_b[c];
                
                // 啟動函數
                output->data[c][oh][ow] = activation(sum);
            }
        }
    }
}

//----------------------------- 反向傳播 -------------------------//
/*
input     : 前向傳播時的輸入 Tensor
in_grad   : 要傳回前一層的梯度 (大小與 input 相同)回傳後會變成上一層的out_delta
out_delta : 來自後一層傳回來的誤差項
pool_w    : 池化層的權重 
grad_w    : 權重的梯度
grad_b    : 偏差的梯度
channels  : 通道數 (S2 為 6, S4 為 16)
stride    : 步長 
 */
void pool_backward(Tensor *input, Tensor *in_grad, Tensor *out_delta, 
                    double *pool_w, double *grad_w, double *grad_b, 
                    int channels, int stride) 
{
    int window_size = stride * stride; // 池化區域大小2x2 = 4

    for (int c = 0; c < channels; c++) {
        for (int oh = 0; oh < out_delta->height; oh++) {
            for (int ow = 0; ow < out_delta->width; ow++) {
                
                // 當前輸出位置的誤差項
                double delta_val = out_delta->data[c][oh][ow];

                // 計算偏差梯度 grad_b
                // Bias 的梯度 = 第n張圖誤差總合
                grad_b[c] += delta_val;

                // 計算 2x2 區域的平均值，用來算權重梯度
                double sum_input = 0;
                for (int i = 0; i < stride; i++) {
                    for (int j = 0; j < stride; j++) {
                        sum_input += input->data[c][oh * stride + i][ow * stride + j];
                    }
                }
                double avg_input = sum_input / window_size;

                // 計算權重梯度 grad_w
                grad_w[c] += avg_input * delta_val;

                // 計算傳回前一層的梯度 in_grad 
                // 誤差乘上權重，並平均分配回 2x2 的每個像素
                if (in_grad != NULL) {
                    double back_val = (delta_val * pool_w[c]) / window_size;
                    for (int i = 0; i < stride; i++) {
                        for (int j = 0; j < stride; j++) {
                            in_grad->data[c][oh * stride + i][ow * stride + j] += back_val;
                        }
                    }
                }
            }
        }
    }
}
