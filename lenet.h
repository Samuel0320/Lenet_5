#ifndef LENET_H  //if not defined LENET_H
#define LENET_H

#define MAX_CHANNELS 120
#define MAX_SIZE 32
#define C1_SIZE (6 * 28 * 28)   // 4704
#define S2_SIZE (6 * 14 * 14)   // 1176
#define C3_SIZE (16 * 10 * 10)  // 1600
#define S4_SIZE (16 * 5 * 5)    // 400
#define C5_SIZE (120 * 1 * 1)   // 120
#define F6_SIZE 84

/* type define structure
typedef 使宣告由 struct Tensor 縮減成Tensor
struct 為一種結構，一宣告其中需包含 channels, height, width三樣東西
若沒有 typedef
struct Tensor {
    int channels;
    int height;
};
之後宣告變數變數時要加 struct
struct Tensor input_image;
*/
typedef struct { 
    int channels; // 特徵圖數量 
    int height;   // 高度 
    int width;    // 寬度 
    double data[MAX_CHANNELS][MAX_SIZE][MAX_SIZE]; // 靜態陣列
} Tensor; //宣告時取的名字
extern Tensor input_image;



// 權重與偏差值的宣告
extern double c1_weight[6][1][5][5];
extern double c1_bias[6];
extern double c1_grad_w[6][1][5][5];//反向
extern double c1_grad_b[6];
extern Tensor c1_out_cache;
extern Tensor c1_in_grad;

extern double s2_weight[6];
extern double s2_bias[6];
extern double s2_grad_w[6];//反向
extern double s2_grad_b[6];
extern Tensor s2_out_cache;
extern Tensor s2_in_grad;

extern double c3_weight[16][6][5][5];
extern double c3_bias[16];
extern int c3_connect_table[16][6];
extern double c3_grad_w[16][6][5][5];//反向
extern double c3_grad_b[16];
extern Tensor c3_out_cache;
extern Tensor c3_in_grad;

extern double s4_weight[16];
extern double s4_bias[16];
extern double s4_grad_w[16];//反向
extern double s4_grad_b[16];
extern Tensor s4_out_cache;
extern Tensor s4_in_grad;


extern double c5_weight[120][16][5][5];
extern double c5_bias[120];
extern Tensor c5_out_delta;
extern double c5_grad_w[120][16][5][5];//反向
extern double c5_grad_b[120];
extern double f5_grad[120];


extern double f6_weight[84 * 120];
extern double f6_bias[84];
extern double f6_grad_w[84 * 120];//反向
extern double f6_grad_b[84];
extern double c5_flat_cache[120];//全連階層所以不需要tensor結構
extern double f6_output_cache[84];

extern double rbf_weights[10][84];// 輸出層 RBF 需要的權重(計算與 0-9 之距離用)
extern double out_delta[84];
extern double output[10];
//
//
//
// math.c 裡的函式宣告
double abs_va(double x);
double exp_va(double x);
double tanh_va(double x);
double activation(double x);
int my_rand(void);
void my_srand(unsigned int seed); 
double uniform_random(double limit);
double tanh_derivative(double output);

// 函式宣告
void conv2d(Tensor *input, Tensor *output, double *w, double *b, int out_c, int in_c, int kernel_size, int *connect_table);
void average_pooling(Tensor *input, Tensor *output, double *pool_w, double *pool_b, int stride);
void fc_layer(double *input, double *output, double *w, double *b, int in_nodes, int out_nodes);
void rbf_layer(double *f6_input, double *output_dist); // RBF 層
void forward_lenet5(Tensor *input_image, double *output_classes);
void initialize_lenet5(void);
void fc_backward(double *out_grad, double *in_grad, double *input, 
                double *weight, double *grad_w, double *grad_b,
                int in_size, int out_size);
void conv_backward(Tensor *input, Tensor *in_grad, Tensor *out_delta, 
                double *w, double *grad_w, double *grad_b, 
                int out_c, int in_c, int kernel_size, int *connect_table);
void pool_backward(Tensor *input, Tensor *in_grad, Tensor *out_delta, 
                double *pool_w, double *grad_w, double *grad_b, 
                int channels, int stride);                 
void backward_lenet5(int correct_label, Tensor *input_image);
void update_all_weights(double lr);

void apply_activation_derivative(double *delta, double *output, int size);
void calculate_rbf_initial_error(double *output, int target_label, double *delta, int size);
void apply_tensor_activation_derivative(Tensor *delta_tensor, Tensor *output_tensor);
void save_weights(const char* filename);
void load_weights(const char* filename);

#endif // 對應開頭的 #ifndef 