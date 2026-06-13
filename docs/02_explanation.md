# 作業解釋與拆解

這份文件用白話把「作業一 (Uni-perceptron)」與「Project (ETAM')」的邏輯、輸入輸出、關鍵細節整理出來，方便實作時照著做。

---

## 一、核心觀念速覽

### 1.1 什麼是 bi-perceptron / uni-perceptron？
- **Perceptron**：一個線性分類器 `sign(w · x − θ)`，把輸入空間切成兩半。
- **Bi-perceptron (Chapter 3)**：用**兩個平行的 hyperplane** 夾出一條「帶狀」(strip) 區域，只讓某一類落在帶中。
- **Uni-perceptron (本次作業)**：只用**一個 hyperplane**，但經過「平移 (shift)」讓它剛好把某一個 class 的一團 patterns 與其他 class 隔開。
- **目標**：對 class C_j，用**最少**幾個 uni-perceptron，就能「覆蓋」該類全部 samples，而且不會誤抓到其他類的任何 sample。

### 1.2 為什麼要兩個集合 `{p_n1}`、`{p_n2}`？
- `{p_n1}`：p_n 周圍最近的 **784 個「敵方」patterns**（不同 class）。
  → 拿這 784 個點去**定義一個 hyperplane**（在 784 維空間中剛好 784 個點可唯一決定一個 hyperplane，就像 2D 兩點定一線）。
- `{p_n2}`：與 p_n 在這個 hyperplane **同一側、且同 class** 的「友軍」patterns。
  → 這是「可以被這個 hyperplane 同時抓到」的一團同類樣本。

`|{p_n2}|` 愈大，代表由 p_n 出發所畫的那一刀「覆蓋力」愈強。

---

## 二、作業一：演算法流程（可直接對應程式）

### 輸入
- MNIST 60000 張訓練圖 → 每張攤平成 784 維向量 `p_n ∈ R^784`。
- 每張有 label `j ∈ {0..9}`。

### 步驟 1：為每個 p_n 造 hyperplane
對每個 p_n（`n = 1..60000`）：
1. 計算 p_n 到所有 **不同 class** 的 p_m 的距離。
2. 取最近的 784 個 → `{p_n1}`。
3. 解線性系統：找 `(w, b)` 使 `w · p_m − b = 0` 對這 784 個 p_m 都成立。
   - 實作：令矩陣 `A = [p_m; 1]` (784 × 785)，求 null space 得到 `[w; -b]`。
4. 方向修正：若 `w · p_n − b < 0`，翻號讓 p_n 側為正。

### 步驟 2：算同類友軍集合
- `{p_n2} = { p_k | label(p_k) = j  且  w · p_k − b > 0 }`
- 記下 `|{p_n2}|`。

→ 共產生 60000 組 `(w_n, b_n, {p_n2})`。

### 步驟 3：平移到 margin 中點
- 在 `{p_n2}` 中找離 hyperplane 最近的 p_u。
- 設 `d_u = (w · p_u − b) / ‖w‖`。
- 把 hyperplane **平移到 p_u 與原 hyperplane 的中點**：
  新的 `b' = b + d_u · ‖w‖ / 2`（或等價地 shift 在法線方向上走 d_u/2）。
- 這樣做就是把 decision boundary 放在「最遠敵人」與「最近友軍」之間的中線，等同 SVM 的 max-margin 精神。

### 步驟 4：Greedy 覆蓋（選最大 + 消去）
對每個 class C_j 獨立做：
```
remaining = { p_n ∈ C_j }
perceptrons_j = []
while remaining 非空:
    挑 p* = argmax_{p_n ∈ remaining} |{p_n2}|
    存下 (w_{p*}, b'_{p*}) 為一顆 perceptron
    perceptrons_j.append(...)
    remaining = remaining \ {p_n2}_{p*}
```
最後 `perceptrons_j` 內所有 hyperplane 聯集覆蓋整個 C_j，且**彼此不重疊**（`{p_n2}_a ∩ {p_n2}_b = ∅`）。

### 輸出
- 每個 class C_j 有 k_j 顆 perceptrons。
- 推論：對測試樣本 x，若任何 perceptron 輸出正號 → 判為對應 class。

### 實作注意
- **計算量**：60000 × 60000 距離矩陣 ≈ 3.6e9，直接做會爆。
  建議：
  - 用 `faiss` 或 `sklearn.NearestNeighbors` 做 k-NN。
  - 或先以較小 subset (e.g. 6000) 原型驗證。
- **解 hyperplane**：
  - 用 `numpy.linalg.svd`，取最小奇異值對應的向量。
  - 數值穩定性：對 A 做 centering。

---

## 三、Project：ETAM' (Chapter 6, Eq. 7–12)

ETAM' = **Error-Tolerant Associative Memory**（Prof. Liou 實驗室的 Hopfield-like 聯想記憶網路）。

### 3.1 Part I — 784 neurons 的 local-window 網路
- 把 28×28 圖當成 **2D grid of neurons**（i,j 位置）。
- 每個 neuron 只跟自己周圍 **5×5 window** 內的鄰居連（角、邊界會少於 25 個鄰居，但 weight 矩陣仍配 784×25 格，邊界外的項設 0）。
- 每個 neuron 還有自己的 threshold。
- **非對稱、自迴授**：`w_ij ≠ w_ji`，且 `w_ii ≠ 0`（跟標準 Hopfield 不同）。

**權重總數**：
```
784 × 25  (windows)
+ 784     (thresholds)
= 20 384
```

### 3.2 Part II — 784 + 96 augmented 架構
為每一張手寫 MNIST，附加一張「標準字型 digit」(8 × 12 = 96 pixels)。

**Layer 結構**（單層但分兩區）：
- 784 neurons（手寫區，local window）
- 96 neurons（標準字型區，fully connected）
- 兩區有 cross 連接

**權重總數**：
```
784 × 25         windows
+ 784            thresholds (手寫區)
+ 784 × 96       cross 784→96 (或 96→784)
+ 96 × 96        標準字型區 fully connected
+ 96             thresholds (標準字型區)
= 20 384 + 75 264 + 9 216 + 96
= 104 960
```

### 3.3 訓練：ETAM' Eq. (7–12)
ETAM' 把 training pattern 當成「錨點」，用**局部能量修正**調 weights，使每個 pattern 都是能量局部最小值（fixed point）。

Eq. 7–12 的大致骨架（需要對照 Chapter 6 原文確認）：
- (7)(8)：定義 neuron 的 net input 與 output（sign or threshold function）。
- (9)(10)：對於 training pattern，若輸出與目標不符，依 `Δw_ij ∝ (target_i − out_i) · input_j` 調整。
- (11)(12)：含 threshold 更新與收斂條件。

**實作骨架**（psedo）：
```
for each training (handwritten, standard_digit) pair:
    state = concat(handwritten_784, standard_digit_96)
    repeat until stable or max_iter:
        for each neuron i:
            net_i = sum_j w_ij * state_j - theta_i
            out_i = sign(net_i)
            if out_i != state_i:
                # Eq.(9-12): adjust w_ij, theta_i
                ...
```

### 3.4 推論 (testing)
- 輸入：(unknown_handwritten_784, zeros_96)
- 反覆迭代網路直到 fixed point。
- 收斂後讀取後 96 個 neuron 的狀態 → 比對 10 個標準字型 → 判別 class。

### 3.5 Hairy demo 參考
Prof. Liou 的 hairy demo 示範了 ETAM' 在二值影像上的 recall 能力，可以拿來對照實作細節（weight 初始化、update order、收斂判定）。

### 3.6 資料增強備註
- CNN 本身不具旋轉/縮放不變性。
- 解法：把 dataset 以 **4 × 2 = 8 種旋轉×縮放** 擴增（專案書面提示）。
- MNIST + augmentation 之後訓練量會 ×8。

---

## 四、實作與交付建議

建議分工：
1. `src/data/` — MNIST 載入、正規化、B/W 化 (threshold 128)、augmentation。
2. `src/hw1_uniperceptron/` — 作業一四步驟。
3. `src/project_etam/` — Part I / Part II 網路、ETAM' 訓練器。
4. `notebooks/` — 原型驗證、視覺化。
5. `docs/` — 本資料夾；最後產出 writeup PDF。

效能：
- 作業一：建議先 sample 3000 張原型，再上全量。
- Project：PyTorch 只是個存 tensor 的容器，ETAM' 更新規則自己寫比較乾淨。

---

## 五、Glossary（快速對照表）

| 符號 | 意義 |
|---|---|
| p_n | 第 n 個訓練樣本（784 維向量） |
| C_j | 第 j 個 class（0–9） |
| {p_n1} | p_n 周圍 784 個最近的**異類** patterns |
| {p_n2} | 與 p_n 在 hyperplane 同側的**同類** patterns |
| p_u | `{p_n2}` 中離 hyperplane 最近的那個 |
| w, b | hyperplane 參數 `w · x − b = 0` |
| w_ij | ETAM' 中從 neuron j 到 neuron i 的權重 |
| θ_i | neuron i 的 threshold |
| N | pixel 數 = 784 |
| P | 樣本數 = 60000 |
