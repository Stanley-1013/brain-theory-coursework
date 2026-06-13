# 作業原始需求（原文保存）

## 作業一：Uni-perceptron (augmented bi-perceptron)

**Data set**：MNIST 手寫字
- 來源：https://scidm.nchc.org.tw/dataset/mnist
- 數量：{ p_n , n = 1 ~ 60000 = N }
- 屬性數：D = 28 × 28 pixels (B/W)
- 類別數：J = 10 classes { C_0, C_1, C_2, …, C_j, …, C_{J=9} }

### 步驟一
為每一個 pattern, `p_n ∈ C_j`，找出屬於他的兩個集合 `{p_n1}` 和 `{p_n2}`。

`{p_n1}` 含 784 個與 p_n 最近的 patterns, p_m，但**不屬於** p_n 的 Class C_j：
```
{p_n1} = { p_m , m = 1~784 | p_m ∉ C_j }
```

做一個 hyperplane（784 dimensions）通過這 784 個最近的 patterns `{p_n1}`。
Hyperplane 在 p_n 的那一邊設定為**正號**。

### 步驟二
`{p_n2}` 含所有**為正號**的 patterns **且屬於 C_j**（與 p_n 在此 hyperplane 同一邊）。
正號的 patterns 數量為 `|{p_n2}|`。

因此一共有 60000 個 `{p_n1}` 和 60000 個 `{p_n2}`。

### 步驟三
找出 `{p_n2}` 內與此 hyperplane 最近的一個 pattern `p_u ∈ {p_n2}`，
將此 hyperplane 平移到距此 p_u 一半的距離，
自 p_u 作法線垂直於此 hyperplane。

### 步驟四
對任一 class C_j：
1. 選 `max{ |{p_n2}| ; p_n ∈ C_j }` 值為最大的集合 `{p_n2}_1`，
   定出其平移後的 hyperplane 為**第一個 perceptron 的 weights**。
2. 之後將集合 `{p_n2}_1` 內的 patterns 從 class C_j 中剔除，
   從剩餘的集合內找出最大的集合
   `max{ |{p_n2}| ; p_n ∈ C_j and p_n ∉ {p_n2}_1 }`，
   記為 `{p_n2}_2`，定出其平移後的 hyperplane 為**第二個 perceptron 的 weights**。
   注意：`{p_n2}_1 ∩ {p_n2}_2 = ∅`
3. 依此類推，找出**最少數量**的幾個 perceptrons / neurons：
   ```
   { {p_n2}_1, {p_n2}_2, {p_n2}_3, … ;  {p_n2}_a ∩ {p_n2}_b = ∅ for a ≠ b }
   ```
   含所有 C_j 內的 patterns。

這幾個 `{p_n2}_a` 之一與其對應的 hyperplane / perceptron 會：
- 對任一 C_j 內的 pattern 輸出**正號**
- 對其他 classes 的所有 patterns 輸出**負號**

（概念類似 Chapter 3 內 bi-perceptron 的最少量寬帶狀 strips：選最大集合 + 消去法）

---

## Project：Chapter 6 'ETAM' Eq.(7—12)

**Code 參考**：https://www.csie.ntu.edu.tw/~cyliou/red/demo/hairy/index.html

**Data set**：MNIST
- P = 60000
- 屬性：N = 28 × 28 pixels (B/W)
- Training dataset = 55000
- Testing dataset = 5000

### Part I
- 來源：https://scidm.nchc.org.tw/dataset/mnist
- Window size = 5 × 5 pixels (convolution)
- Total neurons = 28 × 28 = 784（排成 square grid points）
- Total weights = 784 × 5 × 5（含 4 edges and 4 corners）+ 784 thresholds
- **注意**：delete all weights outside the window for each neuron
- **注意**：`w_ij ≠ w_ji` 且 `w_ii ≠ 0`

### Part II
為 dataset 中每一個手寫字，增強 (augment) 一個 standard digit
（參見 Chapter 6 中 10 個 digits 的 96 pixels = 8 × 12 圖）。

- Total neurons for the layer = 784 + 96
- Total weights =
  - 784 × 25（window）
  - \+ 784（thresholds）
  - \+ 784 × 96（cross 連接）
  - \+ 96 × 96
  - \+ 96（thresholds）

然後套用 **ETAM' Eq.(7—12)** 演算法訓練此 neural network。

Testing data 會伴隨一個未知 pattern（96 pixels），輸入時將那 96 個位元填 `'0'`。

**注意**：`w_ij ≠ w_ji` 且 `w_ii ≠ 0`

### 補充
- CNN 對旋轉、縮放不變性很差。
- 解法：以大量含不同旋轉/縮放的 pattern 擴充 dataset。
- 訓練時對已儲存 dataset（圍棋）做 4 × 2 replications。

### 參考連結
- https://scidm.nchc.org.tw/dataset/mnist
- https://www.csie.ntu.edu.tw/~cyliou/red/demo/hairy/index.html
