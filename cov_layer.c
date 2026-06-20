
#include <stdio.h>
#include "lenet.h"

// connect_table為 1 代表連線，為 0 代表不連線
// w(權重) b(bias),每層大小不同所以用一維指標
// in,_out.c表此次運算輸入出
// connect_table C3層連線矩陣決定哪個輸入連到哪個輸出
void conv2d(Tensor *input, Tensor *output, double *w, double *b, 
            int out_c, int in_c, int kernel_size, int *connect_table){
    
    //指向output結構體,改成傳遞到下一層的大小
    output->channels = out_c;
    output->height = input->height - kernel_size + 1;
    output->width = input->width - kernel_size + 1;

    for (int oc = 0; oc < out_c; oc++) {
        for (int oh = 0; oh < output->height; oh++) {
            for (int ow = 0; ow < output->width; ow++) {
                double sum = b[oc]; // 加入 Bias
                
                for (int ic = 0; ic < in_c; ic++) {
                    // 若connect_table為 0 則跳過計算
                    if (connect_table[oc * in_c + ic] == 0) continue;
                    
                    // 一次捲積
                    for (int i = 0; i < kernel_size; i++) {
                        for (int j = 0; j < kernel_size; j++) {
                            //w[oc][ic][kernel_size][kernel_size]
                            //有oc*ic*5*5個權重
                            int w_idx = ((oc * in_c + ic) * kernel_size + i) * kernel_size + j;
                            sum += input->data[ic][oh + i][ow + j] * w[w_idx];
                        }
                    }
                }
                // 套用啟動函數
                output->data[oc][oh][ow] = activation(sum);
            }
        }
    }
}
//---------------------conv_backward----------------------------//
/*cov_layer.c
in_grad：回傳給上一層的誤差 ； out_delta 從下一層傳回來的誤差
*w 目前的權重 ； *grad_w, *grad_b：梯度
*/
void conv_backward(Tensor *input, Tensor *in_grad, Tensor *out_delta, 
                   double *w, double *grad_w, double *grad_b, 
                   int out_c, int in_c, int kernel_size, int *connect_table){
    int k = kernel_size;

    // 初始化梯度為 0 
    // grad_w 大小是 out_c * in_c * k * k
    // grad_b 大小是 out_c 
    for (int oc = 0; oc < out_c; oc++) {
        for (int oh = 0; oh < out_delta->height; oh++) {
            for (int ow = 0; ow < out_delta->width; ow++) {
                grad_b[oc] += out_delta->data[oc][oh][ow];
            }
        }
    }
    for (int oc = 0; oc < out_c; oc++) {
        for (int ic = 0; ic < in_c; ic++) {
            //檢查連接表
            if (connect_table != NULL && connect_table[oc * in_c + ic] == 0) continue;
            for (int oh = 0; oh < out_delta->height; oh++) {
                for (int ow = 0; ow < out_delta->width; ow++) {
                    double delta_val = out_delta->data[oc][oh][ow]; //當前位置的誤差項

                    for (int i = 0; i < k; i++) {
                        for (int j = 0; j < k; j++) {
                            int w_idx = ((oc * in_c + ic) * k + i) * k + j;//w_idx = 
                            // 計算權重梯度grad_w 
                            // 權重更新量 = 當時的輸入像素(data) * 當時產生的誤差(delta_val)
                            grad_w[w_idx] += input->data[ic][oh + i][ow + j] * delta_val;
                            // 計算要回傳給前一層的梯度in_grad
                            // 將誤差乘上權重回傳上一層
                            if (in_grad != NULL) {
                                in_grad->data[ic][oh + i][ow + j] += w[w_idx] * delta_val;
                            }
                        }
                    }
                }
            }
        }
    }
}