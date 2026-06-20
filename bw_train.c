#include "stdio.h"
#include "lenet.h"

/**bw_train.c
 * 計算損失函數的初始誤差項 (MSE Derivative)
 * output:      模型最後一層輸出的預測向量 (例如 10 個數字)
 * target_label: 該圖片正確的數字 (0-9)
 * delta:   輸出的誤差梯度向量 
 * size:        最後一層輸出的大小
 */
void calculate_rbf_initial_error(double *output, int target_label, double *delta, int size) {
    for (int i = 0; i < size; i++) {
        // rbf_weights 為標準模板數值
        double target = rbf_weights[target_label][i];
        // (輸出 - 答案)平方 --- 取微分
        //  RBF 函數的微分：2 * (輸出 - 模板)
        delta[i] = 2.0 * (output[i] - target);
    }
}

// bw_train.c
// tanh_derivative(激活函數)
// 前一層delta = 後一層delta * 激活函數的微分
//
void apply_tensor_activation_derivative(Tensor *delta_tensor, Tensor *output_tensor) {
    // 遵循 Tensor 實際的長寬高，利用 3 層迴圈定位
    for (int c = 0; c < delta_tensor->channels; c++) {
        for (int h = 0; h < delta_tensor->height; h++) {
            for (int w = 0; w < delta_tensor->width; w++) {
                delta_tensor->data[c][h][w] *= tanh_derivative(output_tensor->data[c][h][w]);
            }
        }
    }
}

/**
 * 將目前訓練好的所有權重與偏差值儲存至檔案
 */
void save_weights(const char* filename) {
    FILE *f = fopen(filename, "wb");//w:以寫入模式開啟 b:二進為模式
    if (!f) {
        printf("錯誤：無法建立或開啟檔案 %s 進行寫入！\n", filename);
        return;
    }

    // 1. C1 層參數
    fwrite(c1_weight, sizeof(double), 6 * 1 * 5 * 5, f);
    fwrite(c1_bias,   sizeof(double), 6, f);

    // 2. S2 層參數
    fwrite(s2_weight, sizeof(double), 6, f);
    fwrite(s2_bias,   sizeof(double), 6, f);

    // 3. C3 層參數
    fwrite(c3_weight, sizeof(double), 16 * 6 * 5 * 5, f);
    fwrite(c3_bias,   sizeof(double), 16, f);

    // 4. S4 層參數
    fwrite(s4_weight, sizeof(double), 16, f);
    fwrite(s4_bias,   sizeof(double), 16, f);

    // 5. C5 層參數
    fwrite(c5_weight, sizeof(double), 120 * 16 * 5 * 5, f);
    fwrite(c5_bias,   sizeof(double), 120, f);

    // 6. F6 層參數
    fwrite(f6_weight, sizeof(double), 84 * 120, f);
    fwrite(f6_bias,   sizeof(double), 84, f);

    fclose(f);
    printf("模型權重已成功儲存：%s\n", filename);
}

/**
 * 將目前網路的所有權重與偏差值匯出為純文字日誌檔 (.log / .txt)
 * 格式完全與 Python 版 print_netweight() 對齊，方便做跨語言數值比對
 */
void print_netweight(const char* filename) {
    FILE *f = fopen(filename, "w");
    if (!f) {
        printf("錯誤：無法建立文字權重檔案 %s\n", filename);
        return;
    }

    // 1. C1 層
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 1; j++) {
            for (int r = 0; r < 5; r++) {
                for (int c = 0; c < 5; c++) {
                    fprintf(f, "c1_weight[%d][%d][%d][%d] = %f\n", i, j, r, c, c1_weight[i][j][r][c]);
                }
            }
        }
        fprintf(f, "c1_bias[%d] = %f\n", i, c1_bias[i]);
    }

    // 2. S2 層
    for (int i = 0; i < 6; i++) {
        fprintf(f, "s2_weight[%d] = %f\n", i, s2_weight[i]);
        fprintf(f, "s2_bias[%d] = %f\n", i, s2_bias[i]);
    }

    // 3. C3 層
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 6; j++) {
            for (int r = 0; r < 5; r++) {
                for (int c = 0; c < 5; c++) {
                    fprintf(f, "c3_weight[%d][%d][%d][%d] = %f\n", i, j, r, c, c3_weight[i][j][r][c]);
                }
            }
        }
        fprintf(f, "c3_bias[%d] = %f\n", i, c3_bias[i]);
    }

    // 4. S4 層
    for (int i = 0; i < 16; i++) {
        fprintf(f, "s4_weight[%d] = %f\n", i, s4_weight[i]);
        fprintf(f, "s4_bias[%d] = %f\n", i, s4_bias[i]);
    }

    // 5. C5 層
    for (int i = 0; i < 120; i++) {
        for (int j = 0; j < 16; j++) {
            for (int r = 0; r < 5; r++) {
                for (int c = 0; c < 5; c++) {
                    fprintf(f, "c5_weight[%d][%d][%d][%d] = %f\n", i, j, r, c, c5_weight[i][j][r][c]);
                }
            }
        }
        fprintf(f, "c5_bias[%d] = %f\n", i, c5_bias[i]);
    }

    // 6. F6 層
    for (int i = 0; i < 84; i++) {
        for (int j = 0; j < 120; j++) {
            fprintf(f, "f6_weight[%d][%d] = %f\n", i, j, f6_weight[i * 120 + j]);
        }
        fprintf(f, "f6_bias[%d] = %f\n", i, f6_bias[i]);
    }

    fclose(f);
    printf("📄 權重文字日誌已匯出至：%s\n", filename);
}

/**
 * 從二進位檔案讀取並載入先前訓練好的所有權重與偏差值
 */
void load_weights(const char* filename) {
    FILE *f = fopen(filename, "rb");
    if (!f) {
        printf("找不到權重檔案 %s，使用隨機初始化的權重開始訓練。\n", filename);
        return;
    }

    // 1. C1 層參數
    fread(c1_weight, sizeof(double), 6 * 1 * 5 * 5, f);
    fread(c1_bias,   sizeof(double), 6, f);

    // 2. S2 層參數
    fread(s2_weight, sizeof(double), 6, f);
    fread(s2_bias,   sizeof(double), 6, f);

    // 3. C3 層參數
    fread(c3_weight, sizeof(double), 16 * 6 * 5 * 5, f);
    fread(c3_bias,   sizeof(double), 16, f);

    // 4. S4 層參數
    fread(s4_weight, sizeof(double), 16, f);
    fread(s4_bias,   sizeof(double), 16, f);

    // 5. C5 層參數
    fread(c5_weight, sizeof(double), 120 * 16 * 5 * 5, f);
    fread(c5_bias,   sizeof(double), 120, f);

    // 6. F6 層參數
    fread(f6_weight, sizeof(double), 84 * 120, f);
    fread(f6_bias,   sizeof(double), 84, f);

    fclose(f);
    printf("已從 %s 載入權重\n", filename);
}

// bw_train.c
void backward_lenet5(int correct_label, Tensor *input_image) {
    // 宣告中間層的誤差 Tensor (static 使只有第一次呼叫能被看到)
    static Tensor c5_out_delta, s4_in_grad, c3_in_grad, s2_in_grad, c1_in_grad;
    // 每次反向傳播前將暫存梯度的地方清零
    for(int c=0; c<MAX_CHANNELS; c++)
        for(int h=0; h<MAX_SIZE; h++)
            for(int w=0; w<MAX_SIZE; w++) {
                c5_out_delta.data[c][h][w] = 0;
                s4_in_grad.data[c][h][w] = 0;
                c3_in_grad.data[c][h][w] = 0;
                s2_in_grad.data[c][h][w] = 0;
                c1_in_grad.data[c][h][w] = 0;
            }
    // 設定每一層誤差 Tensor 的維度
    c5_out_delta.channels = 120; c5_out_delta.height = 1; c5_out_delta.width = 1;
    s4_in_grad.channels = 16;    s4_in_grad.height = 5;   s4_in_grad.width = 5;
    c3_in_grad.channels = 16;    c3_in_grad.height = 10;  c3_in_grad.width = 10;
    s2_in_grad.channels = 6;     s2_in_grad.height = 14;  s2_in_grad.width = 14;
    c1_in_grad.channels = 6;     c1_in_grad.height = 28;  c1_in_grad.width = 28;

    // 1. F6 層 (最後一層 RBF)
    calculate_rbf_initial_error(f6_output_cache, correct_label, out_delta, 84);
    // 前向傳播是先將輸入乘上權重加偏差後來再套用激活函數
    // 所以反向傳播時需要先將回傳的輸出乘上激活函數微分
    apply_activation_derivative(out_delta, f6_output_cache, 84);
    // 計算 F6 梯度，並把誤差傳回給 C5 (f5_grad)
    fc_backward(out_delta, f5_grad, c5_flat_cache, f6_weight, f6_grad_w, f6_grad_b, 120, 84);        
    // 將 1D 的 f5_grad 轉為 3D Tensor 形式 (120x1x1)
    for (int i = 0; i < 120; i++) {
        c5_out_delta.data[i][0][0] = f5_grad[i];
    }
    

    // 2. C5 層 (卷積層，但有點像全連接)
    // 計算 C5 梯度，並把誤差傳回給 S4 (s4_in_grad)
    conv_backward(&s4_out_cache, &s4_in_grad, &c5_out_delta, 
                (double *)c5_weight, (double *)c5_grad_w, (double *)c5_grad_b, 
                120, 16, 5, NULL);


    // S4 傳回來的誤差要進入池化層前要先過 S4 的激活函數
    apply_tensor_activation_derivative(&s4_in_grad, &s4_out_cache);

    // 3. S4 層 (池化層)
    // 計算 S4 梯度，並把誤差傳回給 C3 (c3_in_grad)
    pool_backward(&c3_out_cache, &c3_in_grad, &s4_in_grad, 
                s4_weight, s4_grad_w, s4_grad_b, 16, 2);

    // C3 傳回來的誤差要進入 C3 卷積層前先過 C3 的 激活函數
    apply_tensor_activation_derivative(&c3_in_grad, &c3_out_cache);

    // C3 層 (卷積層帶連接表)
    conv_backward(&s2_out_cache, &s2_in_grad, &c3_in_grad, 
                (double *)c3_weight, (double *)c3_grad_w, (double *)c3_grad_b, 
                16, 6, 5, (int *)c3_connect_table);

    // S2 傳回來的誤差要進入 S2 池化層前先過激活函數
    apply_tensor_activation_derivative(&s2_in_grad, &s2_out_cache);

    // S2 層 (池化層)
    pool_backward(&c1_out_cache, &c1_in_grad, &s2_in_grad, 
                s2_weight, s2_grad_w, s2_grad_b, 6, 2);

    // C1 傳回來的誤差要進入 C1 卷積層前過激活函數
    apply_tensor_activation_derivative(&c1_in_grad, &c1_out_cache);

    // C1 層 (卷積層)
    // 計算 C1 梯度 (因為前面就是輸入影像了，所以不需要再把誤差傳回給上一層，傳 NULL)
    conv_backward(input_image, NULL, &c1_in_grad, 
                (double *)c1_weight, (double *)c1_grad_w, (double *)c1_grad_b, 
                6, 1, 5, NULL);
}


