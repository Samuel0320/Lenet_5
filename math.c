
// 絕對值函數
double abs_va(double x) {
    return x < 0 ? -x : x;
}
// 指數函數 e^x 
double exp_va(double x) {
    double sum = 1.0;
    double term = 1.0;
    // 迭代 50 次
    for (int i = 1; i < 50; ++i) {
        term = term * (x / i);
        sum += term;
        // 如果精度夠小就提早結束，節省運算
        if (abs_va(term) < 1e-10) break;
    }
    return sum;
}



// 雙曲正切函數 tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
double tanh_va(double x) {
    double e2x = exp_va(2.0 * x);
    return (e2x - 1.0) / (e2x + 1.0);
}

// LeNet-5 激活函數
double activation(double x) {
    return 1.7159 * tanh_va(0.6666666666666666 * x);
}

//tanh 微分 用於反向傳播
double tanh_derivative(double output) {
    double value = output / 1.7159;
    return (1.7159 * 2.0 / 3.0) * (1.0 - value * value);
}

/*
 * 算新權重
 * 將傳回來的 delta 與當前層輸出的導數相乘 (Chain Rule)
 * delta[i] = delta[i] * f'(output[i])
 * 處理f_c層
 */
void apply_activation_derivative(double *delta, double *output_cache, int size) {
    for (int i = 0; i < size; i++) {
        delta[i] *= tanh_derivative(output_cache[i]);
    }
}