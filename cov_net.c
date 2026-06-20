
#include "lenet.h"

//cov_net.c
//計算
void rbf_layer(double *f6_input, double *output_dist) {
    for (int i = 0; i < 10; i++) { // 10 個類別 (0-9)
        double sum = 0.0;
        for (int j = 0; j < 84; j++) {
            // 計算距離的平方： sum((x[i] - w[i][j])^2)
            double diff = f6_input[j] - rbf_weights[i][j];
            sum += diff * diff;//不特別開根號
        }
        output_dist[i] = sum; // 輸出是距離
    }
}

//cov_net.c
void forward_lenet5(Tensor *input_image, double *output_classes) {
    static Tensor c1_out, s2_out, c3_out, s4_out, c5_out;

    double f6_out[84];

    // 全連接 (C1 是一對一的卷積，這裡簡化表示連線矩陣全為 1)   
    int connect_all[120][16]; 
    for(int i=0; i<120; i++)
        for(int j=0; j<16; j++) 
            connect_all[i][j] = 1;
    
    // C1 層：使用 6 個 5x5 的卷積核處理輸入影像
    //  c1_weight 和 c1_bias 已初始化
    //void conv2d(Tensor *input, Tensor *output, double w[120][16][5][5], double b[120], 
                //int out_c, int in_c, int kernel_size, int connect_table[120][16])
    //output(&c1_out_cache)內是要傳遞給下一層的輸入
    conv2d(input_image, &c1_out_cache, (double*)c1_weight, c1_bias, 6, 1, 5, (int*)connect_all);
    
    // S2 層：平均池化 
    //void average_pooling(Tensor *input, Tensor *output, double pool_w[120], double pool_b[120], int stride)
    average_pooling(&c1_out_cache, &s2_out_cache, (double*)s2_weight, (double*)s2_bias, 2);
    
    
    // C3 層：根據論文的來設定特定的 c3_connect_table 
    conv2d(&s2_out_cache, &c3_out_cache, (double*)c3_weight, c3_bias, 16, 6, 5, (int*)c3_connect_table);
    
    // S4 層：平均池化 
    average_pooling(&c3_out_cache, &s4_out_cache, (double*)s4_weight, (double*)s4_bias, 2);
    
    // C5 層：卷積層轉為 120 個 1x1
    
    conv2d(&s4_out_cache, &c5_out, (double*)c5_weight, c5_bias, 120, 16, 5, (int*)connect_all);
    
    // 攤平 Tensor 並傳入 F6 層
    for(int i=0; i<120; i++) {
        c5_flat_cache[i] = c5_out.data[i][0][0];//data[MAX_CHANNELS][MAX_SIZE][MAX_SIZE]
    }

    //void fc_layer(double *input, double *output, double *w, double *b,
                  //int in_nodes, int out_nodes)
    fc_layer(c5_flat_cache, f6_out, f6_weight, f6_bias, 120, 84);
    
    for (int i = 0; i < 84; i++) {
            f6_output_cache[i] = f6_out[i]; 
    }
    // 最終輸出：算距離 (cov_net.c)
    rbf_layer(f6_out, output_classes);
}

