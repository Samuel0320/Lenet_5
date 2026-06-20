## 檔案架構

### 運算底層
* `cov_layer.c` : 卷積層運算
* `pool_layer.c` : 平均池化層
* `full_connection_layer.c` : 全連接層
###
* `lenet.h` : 定義結構體與函式宣告
* `weight_data.c` : 權重、偏差與梯度宣告
* `lenet_forward.c` : 前向傳播
* `lenet_backward.c` : 反向傳播
* `main.c` : MNIST 資料集載入與訓練
* `cov_net.c` : 串聯各層並執行前向傳播
* `bw_train.c` : 反向傳播指揮官，負責倒帶計算各層誤差項、更新權重並管理每輪的梯度歸零流程。
### 
* `math.c` : 激活函數
* `random.c` : 隨機數，權重初始化

## 編譯與執行
請確保 MNIST 資料夾與執行檔處於同一目錄下

 * 訓練指令
gcc main.c bw_train.c cov_net.c cov_layer.c pool_layer.c full_connection_layer.c math.c random.c weight_data.c -o lenet_train && lenet_train.exe  

 * 測試指令
gcc test_accuracy.c bw_train.c cov_net.c cov_layer.c pool_layer.c full_connection_layer.c math.c random.c weight_data.c -o test_accuracy && test_accuracy.exe


