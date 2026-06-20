
#include "lenet.h"

/*full_connection_layer.c
input    ：前一層輸入每個節點的值
output   ：輸出每個節點的值
in_nodes ：該層輸入節點數量
out_nodes：該層輸出的節點數
w數量 = in_nodes * out_nodes
*/
void fc_layer(double *input, double *output, double *w, double *b, int in_nodes, int out_nodes) {
    for (int i = 0; i < out_nodes; i++) {
        double sum = b[i]; // 加入 Bias
        for (int j = 0; j < in_nodes; j++) {
            // w 為 w[out_nodes * in_nodes] 一維陣列
            // 先把第 0 個輸出節點的所有連線排完，再排第 1 個輸出節點的所有連線
            sum += input[j] * w[i * in_nodes + j]; 
        }
        output[i] = activation(sum);
    }
}

//-----------------FC 層反向傳播-----------------------//
// out_grad： 本層輸出的誤差項 (delta)
// in_grad ： 要傳回前一層的誤差項 (輸出)
// input   ： 前向傳播時的輸入值 ( grad_w = input[i] * out_grad[j] )
// weight  ： 當前層的權重
// grad_w  ： 用來儲存權重梯度的陣列
// grad_b  ： 用來儲存偏差梯度的陣列
// in_size ：上一層傳過來的參數數量
// out_size：這一層之參數數量
void fc_backward(double *out_grad, double *in_grad, double *input, 
                double *weight, double *grad_w, double *grad_b,
                int in_size, int out_size) {
    // Bias 的梯度等於誤差項
    for (int j = 0; j < out_size; j++) {
        grad_b[j] += out_grad[j];
    }
    // 權重梯度 = 輸入值 * 誤差項 ( grad_w = input[i] * out_grad[j] )
    for (int j = 0; j < out_size; j++) {
        for (int i = 0; i < in_size; i++) {
            grad_w[j * in_size + i] += input[i] * out_grad[j];
        }
    }

    // 誤差回傳 (in_grad)
    for (int i = 0; i < in_size; i++) {
        double sum_delta = 0;
        for (int j = 0; j < out_size; j++) {
            sum_delta += out_grad[j] * weight[j * in_size + i];
        }
        // 穿過前一層的 Tanh 激勵函數 ---
        double derivative = tanh_derivative(input[i]);
        in_grad[i] = sum_delta * derivative;   
    }
}
