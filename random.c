
#include "lenet.h"

// 定義一個全域變數作為隨機數種子
static unsigned long next_seed = 1;

// random.c
// 設定種子
void my_srand(unsigned int seed) {
    next_seed = seed;
}

// random.c
// 基本隨機整數生成
int my_rand(void) {
    // LCG 參數 
    next_seed = next_seed * 1103515245 + 12345;
    return (unsigned int)(next_seed / 65536) % 32768;
}//從0-32678


// random.c
// 生成指定範圍內的浮點數 [-limit, limit]
// 用於權重初始化：[-2.4/Fi, 2.4/Fi]
double uniform_random(double limit) {// 將 0~32767 壓縮在 +-limit
    return ((double)my_rand() / 32767.0) * (2.0 * limit) - limit;
}


// random.c
// 初始化該層權重，使其皆為固定範圍內的隨機數
/*
ptr  ：指向某一層權重陣列的記憶體起點
size ：該層權重數量
Fi   ：該層神經元接收的輸入連線數量(一個單一的神經元，是由多少個輸入值參與計算而決定的)
*/
void init_array(double *ptr, int size, int Fi) {
    double limit = 2.4 / Fi; 
    for (int i = 0; i < size; i++) {
        ptr[i] = uniform_random(limit); // 產生 [-limit, limit] 之間的隨機數
    }
}

// random.c
void initialize_lenet5() {
    // 呼叫此函式前先在 main 呼叫一次 my_srand(time(NULL))
    
    // C1 層: Fi = 1 * 5 * 5 = 25
    init_array((double *)c1_weight, 6 * 1 * 5 * 5, 25);
    init_array(c1_bias, 6, 25);

    // S2 層: Fi = 2 * 2 + 1
    double s2_limit = 2.4 / (2 * 2 + 1); // 也就是 0.48
    for(int i = 0; i < 6; i++) {//一張圖加總後乘上權重所以 W 只有 6 個
        s2_weight[i] = uniform_random(s2_limit); 
        s2_bias[i] = uniform_random(s2_limit); 
    }


    // 理論上前 6 個核：Fi = 76 中 9 個核：Fi = 101 最後 1 個：Fi = 151
    // 這邊取定值 75
    //權重數16 * 6 * 5 * 5
    init_array((double *)c3_weight, 16 * 6 * 5 * 5, 75);
    init_array(c3_bias, 16, 75);

    // S4 層
    double s4_limit = 2.4 / (2 * 2 + 1);
    for(int i = 0; i < 16; i++) {
        s4_weight[i] = uniform_random(s4_limit);
        s4_bias[i] = uniform_random(s4_limit);
    }


    
    // C5 層: Fi = 16 * 5 * 5 = 400
    //權重數120 * 16 * 5 * 5
    init_array((double *)c5_weight, 120 * 16 * 5 * 5, 400);
    init_array(c5_bias, 120, 400);

    // F6 層: Fi = 120
    //權重數84 * 120
    init_array(f6_weight, 84 * 120, 120);
    init_array(f6_bias, 84, 120);

    // 完全照論文 RBF 模板，不需要初始化 out_weight
}