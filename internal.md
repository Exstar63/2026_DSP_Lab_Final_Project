# internal planning and structure discussing file v0-2026_12_06

## 1. 核心概念：67 Meter（即時 67 濃度偵測器）

開啟鏡頭後，系統同時「看」與「聽」：

- **看**：兩隻手掌朝上，一上一下交替揮動（左上右下 ↔ 左下右上）
- **聽**：嘴巴喊 "six, seven"
- **判定**：兩個條件同時成立，而且時間對得上，才算一次成功的 67，接著依品質給分

主軸：**把影像和聲音都轉成一維時間訊號，再用 DSP 工具（濾波、FFT、相關、MFCC、DTW）分析。**

---

## 2. 系統架構

```
Webcam (30 fps) ──► 手部偵測 ──► 左右手高度 yL(t), yR(t) ──► 濾波/FFT/互相關 ──► 動作分數
                                                                          │
Mic (16 kHz)   ──► VAD 切段 ──► MFCC ──► DTW 比對 "six seven" 樣板 ──► 語音分數 ──► 融合 ──► 67 分數 + 特效
                       └──► onset 時間點 ─────────────────────────────────────┘ (同步檢查)
```

---

## 3. 各模組設計

### 3.1 影像端：找手、確認手掌朝上

| 方案 | 做法 | 優點 | 缺點 |
|---|---|---|---|
| A. 純 DSP | YCrCb 膚色門檻 → 形態學 open/close → 連通元件 → 取左右兩塊最大區域的質心 | DSP 成分高，接得上 Lab 5/6 | 臉也是膚色、對光線和背景敏感 |
| B. MediaPipe Hands | 每幀直接拿 21 個手部關鍵點 | 穩定，可判斷左右手和手掌方向 | 是現成模型，DSP 成分要放在後端 |

- **建議**：B 當主幹（確保 demo 會動），A 做成對照實驗放進報告
- **待確認**：TA 是否允許使用預訓練模型
- **手掌朝上判斷**：用手腕、食指根、小指根三點算手掌法向量；或簡化為「手指尖與手腕高度接近 + 手張開」

### 3.2 動作訊號處理（核心 DSP）

輸入：左右手腕高度 yL(t)、yR(t)，取樣率 30 Hz

1. **去漂移**：身體晃動、手慢慢放低 → high-pass 或 moving average 去除（同 Lab 3 baseline wander 的概念）
2. **帶通濾波**：67 手勢約 1.5–4 Hz → bandpass 保留有效動作，同時壓掉偵測抖動
3. **頻率**：短時 FFT 或自相關找主頻 → 揮動速度
4. **反相檢查**（67 的靈魂）：yL 與 yR 的正規化互相關
   - ≈ −1（相位差 180°）→ 標準 67 ✅
   - ≈ +1 → 兩手同步上下（舉重，不是 67）❌
   - ≈ 0 → 亂揮 ❌
5. **幅度**：RMS 或 envelope，判斷揮動是否夠大
6. **規律性**：頻譜峰值尖銳度（peak-to-average ratio），越尖代表節奏越穩

### 3.3 語音端：偵測 "six seven"

主要做法：**MFCC + DTW 樣板比對**（沿用 Lab 9 MFCC code）

1. 錄使用者自己喊 3–5 次 "six seven" 當樣板，取 MFCC
2. 即時音訊用能量 + zero-crossing rate 做 VAD，切出有聲段
3. 每段算 MFCC，與樣板做 DTW，距離低於門檻 → 判定喊到

輔助特徵：

- "six" 與 "seven" 皆為 /s/ 開頭，/s/ 為高頻嘶聲（4–8 kHz 能量高、ZCR 高）→ 用頻譜質心偵測兩個 /s/ onset，取得兩個字各自的時間點
- 報告可放 spectrogram 標出 /s/ 與母音段

對照組（選做）：與現成語音辨識（如 Vosk）比較準確度與延遲

### 3.4 融合判定

```
67_detected = 手勢成立（反相 + 頻率在範圍內 + 幅度夠）
              AND 語音 DTW 命中
              AND 時間窗口重疊（例如 ±0.5 s）
```

只揮手不喊、或只喊不揮手 → 不給分（防作弊）

---

## 4. 計分機制

| 分數項目 | 計算方式 | DSP 工具 |
|---|---|---|
| 🙌 反相純度 | corr(yL, yR) 越接近 −1 分數越高，0–100 | 互相關 |
| ⚡ 速度 | 揮動主頻（Hz → BPM），越快越高，可分等級 | FFT／自相關 |
| 📏 幅度 | 揮動 RMS 正規化到肩寬（不受距離影響） | RMS／envelope |
| 🎵 節奏穩定度 | 頻譜峰值尖銳度，或相鄰週期的變異數 | 頻譜分析 |
| 🗣️ 發音準度 | DTW 距離反比 | MFCC + DTW |
| 📢 音量／熱情 | 音量 dB + 音高起伏 | 能量、自相關 pitch 偵測 |
| 🔗 聲手同步 bonus | "six" onset 對到某隻手到頂點、"seven" 對到另一隻手 → 依時間差給分 | onset 偵測 + 峰值偵測 |
| 🔥 Combo | 連續成功的 67 次數，有倍率 | 狀態機 |

### 遊戲模式（選做）

- **節拍模式**：放固定 BPM 節拍，看揮動頻率與相位是否對上（類似 Just Dance）
- **雙人對戰**：畫面左右各一人，各自計分
- **67 濃度計**：畫面角落即時儀表板，顯示目前的 67 指數

### 特效（串接前面 lab 成果）

- 偵測成功時畫面漩渦 / 波浪扭曲 → Lab 5 image warping
- 臉被 seam carving 壓扁，或畫面跳出「67」→ Lab 8 seam carving
- 高分時把 "six seven" 經 MFCC 反轉重建成機器人聲播回 → Lab 10 Griffin-Lim

---

## 5. 報告實驗候選（待討論決定）

1. **偵測準確度**：錄正確 67 + 干擾動作（雙手同步上下、單手揮、拍手）與干擾語音（"sixty"、"seventy"、"seven six"、旁人講話），算 precision / recall，畫 confusion matrix
2. **DTW 門檻掃描**：畫 ROC / DET 曲線，找最佳門檻
3. **濾波器參數**：bandpass 截止頻率對反相判斷的影響
4. **環境測試**：不同光線、背景、與鏡頭距離
5. **膚色分割 vs. MediaPipe**：準確度與運算時間比較
6. **延遲**：從完成動作到畫面顯示分數的時間

---

## 6. 實作順序

1. **離線版**：錄幾段影片 + 音訊，在 Python 中分析，畫出 yL/yR 波形、互相關、spectrogram → 確認方法可行
2. **語音模組**：樣板錄製 + MFCC/DTW，用錄好的檔案測試
3. **動作模組即時化**：OpenCV 開鏡頭 + 即時畫出手部軌跡與分數
4. **整合**：音訊與影像各開一個 thread，用時間戳對齊
5. **計分、UI、特效**
6. **跑實驗、寫報告**

環境注意：課程要求 Python 3.8 → MediaPipe、librosa、sounddevice 需選支援 3.8 的版本，用 uv 鎖定環境

---

## 7. 待確認事項

- [ ] 組員人數、demo 日期 → 決定加分功能做到哪裡
- [ ] 是否允許預訓練模型（MediaPipe、語音辨識）
- [ ] Demo 形式：現場即時 or 錄好的影片
- [ ] 計分機制與特效要選哪幾個


---

## 8. 給澤浩的待辦（12/18 22:40 更新，demo 12/21 一）

> 現況：影像端、即時 app、遊戲模式（67/4、67/2、67 秒）都完成並在 Kyle 的筆電上實測過。
> `models/kws.joblib` 已由 Kyle 訓練並 commit（Speech Commands v0.02，clean 91 %、0 dB 81 %，**沒有我們自己的聲音**）。
> app 透過 `code/speech_plugin.py` 直接使用 `speech.make_recognizer()` + `SpeechWorker`，`speech.py` 不需要改介面。
> **Code freeze：12/20（日）22:00**

### A. pull 之後先做（環境）
1. `uv sync`（Python 3.11、新增 cv2-enumerate-cameras）
2. `git config core.autocrlf true`（不然 pull 後所有檔案都顯示被修改，其實只是換行）
3. `uv run tools/record_session.py --list-devices` → 看自己的相機 / 麥克風編號
   （config 預設找 Kyle 的 w300；你沒有 → 相機退回 index 0，麥克風退回 "Microphone Array" 或系統預設，可能是沒聲音的裝置）
4. `uv run code/app.py --cam 0 --mic "<你的麥克風名字>"`
   - 啟動要印出 `speech: KWSRecognizer` 和 `mode: speech + motion`
   - 底部 footer 的 mic 條講話要會動；fps 紅色（< 12）→ `config.POSE_MODEL_COMPLEXITY = 0`
   - 開頭 1 秒保持安靜（VAD 量噪音底）
5. 只測語音：`uv run tools/speech_live.py`

### B. 必修（影響 demo）
1. **樣板 / 自己的錄音放進 repo**：`.gitignore` 的 `*.wav` 擋住了 `data/templates/`
   → 在 `.gitignore` 加 `!data/templates/**/*.wav`（或 `git add -f data/templates`），commit 上來
   - 兩個人都錄（最好用 w300 麥克風，demo 會用它）："six seven" × 5–10、負樣本 sixty / seventy / seven six / 單獨 six / seven / 隨便講話
   - `tools/label_onsets.py` 標好 t_six / t_seven
2. **用自己的聲音重新訓練 KWS**：`uv run tools/train_kws.py` → commit `models/kws.joblib` + `results/kws_*`
   - 報告要誠實數字：`--holdout <某人>` 的結果也存一份
3. **連續喊的切段問題**：一直喊 "six seven six seven…" 不停頓時，VAD 會把 ~1.5 句黏成一段（0.8–1.5 s）
   → 一段只出一個 SpeechEvent → 漏句、手揮次數算太多（2.0–2.7，實際 ~1.7）
   → 建議：KWS 在一段裡找到的**每一組 six → seven 各出一個 SpeechEvent**
4. **"seven" 的 onset 太早**（TA 有特別提）：`kws.frame_onset` 找 seven 從 t6 + 0.15 s 開始找第一個大聲 / 嘶聲的 frame，
   會落在 "six" 的 /ks/ 尾巴 → 影響 voice-hand sync 分數
   → 用 DTW path 把樣板標好的 onset 映射過來（Recognizer 已經有），或要求 seven 前面要有能量下降
5. **發音分數校正**：`config.SPEECH_DIST_RANGE = (完美, 門檻)` 目前是 `(None, None)` → 每個 hit 發音都給 100
   - KWS 的 `dist = 1 − min(p_six, p_seven)`，門檻 0.6 → 建議 `(0.0, 0.4)`；如果 fallback 到 DTW，距離尺度不同要另外設

### B 狀態（12/20 13:30）
- [x] B1 `.gitignore`：加了 `!data/templates/**/*.wav`、`!data/noise/*.wav` → 錄好就能 commit（**還沒錄**，repo 裡目前沒有 `data/templates/`）
- [ ] B2 重訓：等 B1 的錄音 → `label_onsets.py` → `train_kws.py`（+ 一份 `--holdout <人>` 給報告）→ commit `models/kws.joblib` + `results/kws_*`
- [x] B3 `KWSRecognizer.recognize_all()`：一段裡每個 six 峰值（> 0.6、間隔 ≥ 0.3 s）配它後面 0.15–1.2 s、下一個 six 之前最強的 seven 峰值 → 每組一個 SpeechEvent（t0 = six 前、t1 = seven 後，不跨到下一組）；`SpeechWorker` / `detect_events` 都用它，`PhraseDedup` 去掉相鄰段重複的同一個 six（< 0.3 s）。合成測試：連喊 4 組 → 4 個 event、全部 hit
- [x] B4 onset：`kws.word_onset()` 找「嘶聲（/s/，ZCR 高）後面緊接的母音（大聲、ZCR < 0.15）」，onset = 嘶聲開頭，但最多在母音前 `KWS_S_MAX_S` = 0.12 s → /ks/ + /s/ 黏在一起時不會落在 /ks/。合成 /ks/+/s/ 測試：seven onset 誤差 舊 −244 ms → 新 +8 ms；six +7 ms。真實誤差等 B2 的手標樣板量（= 報告 C3）
- [x] B5 `SPEECH_DIST_RANGE`：`speech.make_recognizer()` 依方法設定 → KWS `(0.05, 0.40)`（min(p6, p7) ≥ 0.95 → 100 分，= 0.6 門檻 → 0 分），DTW fallback `(0.6 × 門檻, 門檻)`

### C. 報告用實驗（12/22–12/24）
1. KWS 準確率 vs SNR + confusion matrix（已有 `results/kws_metrics.txt`、`kws_test.png`，用自己聲音重訓後再更新）
2. DTW vs KWS：同一批錄音（`tools/speech_eval.py --session … --method dtw/kws`）hit / false-hit
3. **TA 延伸 1：onset 對齊比較** — 手標 six / seven 時間 vs DTW path vs KWS frame_onset vs 頻譜質心 → 平均誤差（ms）
4. speaker hold-out（`train_kws.py --holdout`）

### D. 一起做
- E1 測試集錄影（`tools/record_session.py --name <標籤>`，用 w300）：正確 67 × 10、雙手同步、單手、亂揮、只講不動、只動不講、講錯字
- 週日彩排（吵雜環境）、5 分鐘影片


---

## 9. 檢查 69e5f95 的結果（12/20 13:30，Kyle + Claude）

測試：`speech.detect_events()` 跑 Kyle 的兩段錄音（連續喊 "six seven" + 67 動作），
參考答案 = 頻譜上 4–8 kHz 的 /s/ 嘶聲起點（每個 six / seven 都有一條亮帶，肉眼可對）。
圖：`data/sessions/test67c_array_20261218_202904/kws_check.png`（Kyle 電腦上，沒進 git）

| 錄音 | 實際句數 | 事件 / hit | 結果 |
|---|---|---|---|
| test67c（**w300 麥克風**，demo 用這個） | ~6 | 7 / 6 | 大致正確；six 誤差 −34 ± 59 ms，seven −80 ± 99 ms |
| test67c_array（筆電麥克風） | 10 | 8 / 7 | 前半有句子但時間錯位；**後半 10–14 s 的 4 句只抓到 1 句**（VAD 沒切出段落） |

看圖發現的問題（筆電麥克風那段最明顯）：
1. **seven 還是太早**：常常放在 six 後 ~0.15 s（還在 "six" 這個字裡面），真正的 seven 嘶聲在 six 後 0.30–0.35 s。
   可能跟 `KWS_GAP_S` 下限 0.15 s 有關：seven 視窗太早就被接受。建議：seven 的 onset = six 的母音之後的**下一段嘶聲**。
2. **配對錯位**：有幾句把上一句的 seven 當成下一句的 six（例如 1.89 / 2.09、2.47 / 2.67）。
3. **後半段 VAD 漏掉**：12.09、13.05 的句子完全沒有 segment。
4. 已完成但還沒做到的：`.gitignore` 已允許 `data/templates/**/*.wav`，**但 repo 裡還沒有任何樣板**；
   `models/kws.joblib` 還是 12/18 Kyle 用純 Speech Commands 訓練的版本（**沒聽過我們的聲音**），上面 1、2 很可能部分是這個原因。

影像端已加的保護（Kyle，fusion.py）：同一個 "six" 在 0.6 s 內再出現 → 當成重複事件直接略過（自然節奏一句 ~0.9 s），
避免錯的 six 時間把「揮手次數」算成 0.6、1.08 → 假的 miss。加了之後兩段錄音都是 5 × 67。

### 今天（12/20，22:00 code freeze）優先順序
1. **用 w300 錄樣板 + 負樣本（兩個人都錄）→ `label_onsets.py` → commit `data/templates/`**
2. **`train_kws.py` 用自己的聲音重訓 → commit `models/kws.joblib` + `results/kws_*`**
3. 修 seven onset / 配對（上面 1、2），用 `kws_check.png` 同樣的畫法檢查
4. VAD 後半漏句（上面 3）


### 9.1 更新（12/20 17:00，Kyle 接手語音端）
- 診斷：KWS 分類器本身沒問題（p_six / p_seven 在每個字都乾淨地交替，筆電麥克風後半段也一樣），
  錯在前後的步驟：**VAD**（筆電麥克風噪音底 −36 dB，後半段人聲只高 ~4 dB → 4 句只切出 1 段）和**配對 / onset**。
- 新增 `code/kws_stream.py`：**不用 VAD**，分類器每 0.1 s 跑一個 0.8 s 視窗（和訓練完全相同的特徵），
  從機率曲線直接找字（p ≥ 0.5 連續 ≥ 2 個視窗、峰值 ≥ 0.6），onset = 上升邊緣（seven 校正 −0.135 s），
  每個 seven 配前面 0.15–0.8 s 內最近的 six。`config.KWS_STREAM = True` 時 app 自動使用（`speech_plugin.py`）。
- 結果：筆電麥克風 10/10 句（原本 7，有錯位）、w300 6/6；onset 誤差 six +7 ± 74 ms、seven −17 ± 61 ms；
  拍手 / 沒講話的錄音 0 個假句子；CPU 3–9 ms / 每秒音訊。app 重播：10 × 67、6 × 67，揮手次數 1.5–2.1（自然節奏）。
- 發現：w300 的安靜房間（穩定電子雜訊）被分成 "other" 而不是 "noise"（訓練噪音裡沒有）→ 暫時不把 "other" 當成事件；
  **用 w300 錄的房間噪音（data/noise）重訓後應該會改善**。
- `speech.py` / `kws.py` 沒動；`KWS_STREAM = False` 可以切回原本 VAD 流程做報告比較。

- 12/20 17:30 重訓（Kyle 的 w300 樣板 11 句 + 負樣本 + 30 s 房間噪音）：`models/kws.joblib`（舊的留在 `models/kws_sc_only.joblib`）。
  修了 `train_kws.py` 兩個 bug：短噪音檔（3 s 的 20 % 測試段 < 0.8 s 視窗）會 crash；單獨的 "six" / "seven" 樣板被當成 "other" 訓練（和 Speech Commands 相反）→ 改成 six / seven，"seven_six" 不進 KWS。
  `record_templates.py`：VAD 裁切會切掉 "-ven"（比 "six" 小 ~10 dB）→ 前後各留 0.12 / 0.35 s。
  今天的連續喊（~16 句）：舊模型 9 句 + 8 個雜事件 → **新模型 14 句 + 1**；`KWS_PAIR_GAP_S` 上限 0.8 → 0.65 s（單獨 "six" 假 hit 2/3 → 0/3）。
  app：單獨的 six / seven 事件如果 1.5 s 內有辨識到的句子就不顯示 "wrong words"（連續喊時的漏字）。重播：14 × 67，只剩開頭 1 個 miss。
- 12/20 16:40 live 測試（`app.py --record live1`，60 s，0 audio drop）：live 32 句 = 離線重播 32 句 → 不是 live 路徑問題。
  漏掉的句子都是「six without seven」+ 0.07–0.15 s 後「seven without six」：喊很快時 seven 的 onset（−0.135 s 校正後）離 six 太近，低於配對下限 0.15 s。
  `KWS_PAIR_GAP_S` 下限 0.15 → 0.05：live1 32 → **36 句**（重播 36 × 67、combo 36 不斷），其他錄音、樣板、負樣本都沒變差。
  新工具：`app.py --record NAME`（存 live 的影像 + 聲音 + 追蹤，可 --replay）、footer 顯示 audio drops、app log 記錄每個 speech 事件。
- 12/20 17:00 第二次 live（`--record full_fix`，喊更快：~0.8 s 一句、手 ~3 Hz）：live 34 × 67，漏的都是「seven without six」。
  原因：太快時 0.8 s 視窗幾乎都同時含兩個字，"six" 的機率平台縮成 1 個 0.1 s 視窗 → 被「至少 2 個視窗」擋掉。
  改成串流視窗每 **0.05 s**（`KWS_STREAM_HOP_S`，原本 VAD 流程和訓練仍用 0.1 s）、onset 偏移 six +0.03 / seven −0.12：
  重播 full_fix **40 × 67（combo 40 不斷）**、live1 38、good67 14、拍手 0；樣板 11/11；負樣本（sixty / seventy / seven six / talk）0 假 hit，
  單獨 "seven" 2/3 會被當成句子（少見，接受）。CPU ~10 ms / 每秒音訊。
- 12/20 17:40 實驗：`tools/make_results.py`（A–G，~8 s，results/*.png + metrics.txt）、`tools/render_clip.py`（重播 + 原聲 → H.264 影片）。
  G（干擾錄音）：雙手同步 / 只講 / 小動作 / 只揮手 → 0 × 67 且原因正確；講錯字 12 個被標出、2 個算成 67（"seven six" 連續講本身就含 "six seven"）。
  修正：只揮手不講話時，房間噪音（−44…−46 dB）被聽成單獨 "six" → 出現假的 "wrong words"；非句子事件需比房間噪音底（10 ms frame 的第 10 百分位）大 6 dB（`KWS_MIN_SNR_DB`）→ 6 → 0，句子數不變。
  分數校正：energy 範圍改 −42…−26 dB（w300 一般講話 −36…−34 dB）；sync 幾乎分不出準拍 / 不準拍（43–49 vs 39），權重 0.15 → 0.05（energy 0.10、waves 0.25）。
