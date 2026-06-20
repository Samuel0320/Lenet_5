//同步main.c
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "lenet.h"

// 檔案路徑定義 
#define TRAIN_IMG_PATH  "train-images.idx3-ubyte" 
#define TRAIN_LBL_PATH  "train-labels.idx1-ubyte" 
#define TEST_IMG_PATH   "t10k-images.idx3-ubyte"  
#define TEST_LBL_PATH   "t10k-labels.idx1-ubyte"  

#define TRAIN_COUNT     60000 //訓練集總張數
#define TEST_COUNT      10000 //測試集張數

/**
 * 影像預處理：將 28x28 的原始像素讀入並轉換為 32x32
 * 包含 Padding 與正規化 
 */
int load_mnist_sample(FILE *fimg, FILE *flbl, Tensor *input) {
    unsigned char label;
    unsigned char pixel;

    // 讀取一個標籤
    if (fread(&label, 1, 1, flbl) != 1) return -1;

    // 初始化 Tensor (背景設為 -0.1)
    input->channels = 1;
    input->height = 32;
    input->width = 32;
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++)
            input->data[0][i][j] = -0.1;

    // 讀取 28x28 像素並填入 32x32 中心 (偏移2像素)
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
            if (fread(&pixel, 1, 1, fimg) != 1) return -1;
            // 正規化：將 0~255 轉為 -0.1 或 1.175
            input->data[0][r + 2][c + 2] = (double)pixel / 255.0 * 1.275 - 0.1;
        }
    }
    return (int)label;//回傳答案
}

int main() {
    // --- 初始化階段 ---
    my_srand((unsigned int)time(NULL)); 
    initialize_lenet5(); // 隨機初始化權重(random.c)

    load_weights("lenet5_checkpoint.bin");
    double learning_rate = 0.0001; // 初始學習率
    int epochs = 2;              // 總訓練輪數
    double output_results[10];

    printf("LeNet-5 C 語言實作訓練系統\n");
    printf("--------------------------------\n");

    // -------- 訓練主迴圈 ---------
    for (int ep = 0; ep < epochs; ep++) {
        FILE *fimg = fopen(TRAIN_IMG_PATH, "rb");
        FILE *flbl = fopen(TRAIN_LBL_PATH, "rb");

        if (!fimg || !flbl) {
            printf("錯誤：無法開啟訓練資料集！\n");
            return -1;
        }

        // 跳過 MNIST 檔案標頭 (Image: 16 bytes, Label: 8 bytes)
        fseek(fimg, 16, SEEK_SET);
        fseek(flbl, 8, SEEK_SET);

        double total_mse = 0;//總誤差
        int epoch_correct = 0;//一輪測試中的答對題數

        printf("Epoch [%d/%d] 開始訓練\n", ep + 1, epochs);

        for (int n = 0; n < TRAIN_COUNT; n++) {
            // 讀取樣本
            int label = load_mnist_sample(fimg, flbl, &input_image);
            if (label == -1) break;

            // 前向傳播
            // 將更新所有的 cache 變數
            forward_lenet5(&input_image, output_results);

            // 預測數字
            int predict = 0;
            for (int i = 1; i < 10; i++) {
                if (output_results[i] < output_results[predict]){
                    predict = i;
                }  
            }
            if (predict == label) epoch_correct++;
            // 預測越準距離越小
            total_mse += output_results[label];

            // 反向傳播 
            backward_lenet5(label, &input_image);

            // 更新權重
            // 根據學習率修正權重並將梯度歸零
            update_all_weights(learning_rate);

            if (c1_weight[0][0][0][0] != c1_weight[0][0][0][0]) { 
                printf("\n在第 %d 張圖，權重變成 NaN\n", n + 1);
                return -1; // 直接中斷程式
            }
            // 每 1000 張印一次進度
            if ((n + 1) % 1000 == 0) {
                printf("  進度: %d/%d | 累計正確率: %.2f%%\r", 
                        n + 1, TRAIN_COUNT, (double)epoch_correct / (n + 1) * 100.0);
                fflush(stdout);// 即時更新畫面
            }
        }

        fclose(fimg);
        fclose(flbl);
        
        printf("\nEpoch [%d] 完成。平均正確率: %.2f%%\n", ep + 1, (double)epoch_correct / TRAIN_COUNT * 100.0);
        
        // 學習率衰減
        learning_rate *= 0.8; 
    }

    printf("\n訓練結束\n");

    // ---  訓練結束儲存權重 ---
    save_weights("lenet5_checkpoint.bin");

    FILE *ftest_img = fopen(TEST_IMG_PATH, "rb");
    FILE *ftest_lbl = fopen(TEST_LBL_PATH, "rb");

    if(!ftest_img || !ftest_lbl) {
        printf("錯誤：無法開啟測試資料集檔案！\n");
    }
    else{
            // 跳過 MNIST 測試集檔案標頭 (Image: 16 bytes, Label: 8 bytes)
            fseek(ftest_img, 16, SEEK_SET);
            fseek(ftest_lbl, 8, SEEK_SET);

            int test_correct = 0;
            printf("\n執行10000張測式集\n");

            for (int t = 0; t < TEST_COUNT; t++) {
                int test_label = load_mnist_sample(ftest_img, ftest_lbl, &input_image);
                if (test_label == -1) break;

                // 盲測時只做前向傳播
                forward_lenet5(&input_image, output_results);

                int test_predict = 0;
                for (int i = 1; i < 10; i++) {
                    if (output_results[i] < output_results[test_predict]) test_predict = i;
                }
                if (test_predict == test_label) test_correct++;
            }
            fclose(ftest_img);
            fclose(ftest_lbl);

            printf("LeNet-5 之準確率: %.2f%%\n", 
                   (double)test_correct / TEST_COUNT * 100.0);
        }
    return 0;
}