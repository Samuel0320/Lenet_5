#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "lenet.h"

//純正確率測試

// 盲測資料集檔案路徑
#define TEST_IMG_PATH   "t10k-images.idx3-ubyte"  
#define TEST_LBL_PATH   "t10k-labels.idx1-ubyte"  

extern Tensor input_image; 

/**
 *從 MNIST 檔的指定位置抽單張圖片
 */
int load_single_mnist_sample(FILE *fimg, FILE *flbl, Tensor *input, int sample_index) {
    unsigned char label;
    unsigned char pixel;

    // 標頭長度 (Image: 16 bytes, Label: 8 bytes) + 每一張圖佔用的空間
    fseek(fimg, 16 + (sample_index * 28 * 28), SEEK_SET);
    fseek(flbl, 8 + sample_index, SEEK_SET);

    // 讀取這張圖對應的標籤
    if (fread(&label, 1, 1, flbl) != 1) return -1;

    // Padding
    input->channels = 1;
    input->height = 32;
    input->width = 32;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++)
            input->data[0][i][j] = -0.1;

    // 讀取 28x28 
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
            if (fread(&pixel, 1, 1, fimg) != 1) return -1;
            // 映射到 [-0.1, 1.175] 
            input->data[0][r + 2][c + 2] = (double)pixel / 255.0 * 1.275 - 0.1;
        }
    }
    return (int)label;
}

int main() {
    my_srand((unsigned int)time(NULL));
    int target_index = my_rand() % 10000;//0-9999
    
    // 初始化權重
    initialize_lenet5();
    
    // 載入權重
    load_weights("lenet5_checkpoint.bin");

    // 開啟盲測集檔案
    FILE *fimg = fopen(TEST_IMG_PATH, "rb");
    FILE *flbl = fopen(TEST_LBL_PATH, "rb");

    if (!fimg || !flbl) {
        printf("找不到盲測資料集檔案\n");
        return -1;
    }

    // 抽樣讀取
    int real_label = load_single_mnist_sample(fimg, flbl, &input_image, target_index);
    fclose(fimg);
    fclose(flbl);

    if (real_label == -1) {
        printf("錯誤：讀取影像失敗！\n");
        return -1;
    }

    // Forward_Pass
    double predict_results[10];
    forward_lenet5(&input_image, predict_results);

    // 預測數字 
    int predict_digit = 0;
    for (int i = 1; i < 10; i++) {
        if (predict_results[i] < predict_results[predict_digit]) {
            predict_digit = i;
        }
    }
    // 最終結果
    printf("測試集第 %d 張圖片的是：%d\n", target_index, real_label);
    printf("辨識結果是：%d\n", predict_digit);

    return 0;
}