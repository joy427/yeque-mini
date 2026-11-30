# MelodyMap v0.8 项目验证文档

## 1. 模型与文件验证

| 项目 | 结果 |
|---|---|
| 模型 | `audeering/wav2small` |
| 本地权重 | `D:\MelodyMap\models\audeering-wav2small\model.safetensors` |
| 权重大小 | 68,716 字节 |
| 推理设备 | 当前电脑 CPU |
| 在线 API | 未使用 |
| 许可 | CC BY-NC-SA 4.0，非商业研究 |

## 2. 合成语气样本

输入：`D:\MelodyMap\test-audio\speech-prosody-demo.wav`

| 项目 | 结果 |
|---|---:|
| 时长 | 8.40 秒 |
| VAD 窗口 | 6 |
| Arousal | 0.3499 |
| Dominance | 0.4302 |
| Valence | 0.3570 |
| 模型不确定度 | 0.454 |
| 声学激活度 | 56/100 |
| 声学/模型趋势一致度 | 0.677 |

该测试样本是为验证数据管线、窗口输出和界面同步而合成，不作为情绪准确率样本。

## 3. 已完成静态检查

- `emotion_vad.py` Python 语法通过；
- 本地 Safetensors 严格加载通过；
- 模型输出顺序 A/D/V 验证；
- 输出值限制在 0–1；
- 前端 JavaScript 语法检查通过；
- 已生成 `emotion-vad.json` 与 `emotion-vad-timeline.csv`。

## 4. RAVDESS 真实语音方向性检查

样本：演员 01–02、同一句话、同一次重复；中性、快乐、悲伤、愤怒、恐惧及可用的正常/强烈等级，共 18 条。

| 检查项 | 结果 |
|---|---:|
| 样本数 | 18 |
| 强烈−正常 Arousal 中位差 | +0.2060 |
| 强烈−正常 Dominance 中位差 | +0.1495 |
| 强烈−正常 Valence 中位差 | +0.0687 |
| 愤怒样本首要假设为“愤怒” | 4/4 |
| 非愤怒样本误排首位为“愤怒” | 1 |

结论：模型能清楚反映这一小样本中“强烈表达”的激活度与支配感提高，也能区分这两名演员的愤怒样本；但恐惧、悲伤和快乐仍会大量落在中性或相邻原型，证明类别假设不能作为准确分类结果。该结果只用于方向性和数据管线验证，不是准确率基准。

验证数据：

- `D:\MelodyMap\research\v0.8\ravdess-vad-validation\ravdess-v08-vad.csv`
- `D:\MelodyMap\research\v0.8\ravdess-vad-validation\ravdess-v08-vad.json`

## 5. 自动化与浏览器验收

验收日期：2026-11-25（Asia/Shanghai）  
本地地址：`http://127.0.0.1:8786`

### 5.1 自动化回归

- FastAPI 服务版本为 `0.8.0`，根目录为 `D:\MelodyMap`；
- `self_test.py` 在 14.1 秒内完整通过；
- v0.6 音乐链路回归通过：16 秒、32 个音符、33 个节拍、120 BPM、C 大调、Hook 评分 88；
- v0.8 语气链路通过：8.4 秒、6 个 VAD 窗口、1 个强调候选、2 个句间转折；
- 语音结果包含 `analysis.json`、`notes.json`、`speech-prosody.json`、`speech-contour.csv`、`emotion-vad.json`、`emotion-vad-timeline.csv` 和 `normalized.wav`。

### 5.2 真实浏览器交互

| 验收项 | 实测结果 |
|---|---|
| 最近结果加载 | 成功打开 `self-test-speech` |
| 模式隔离 | 语音模块可见；可见的 `.music-only` 模块为 0 |
| VAD 总览 | Valence 36%、Arousal 35%、Dominance 43% |
| 不确定度 | 45%，显示为“中” |
| VAD 曲线 | 3 条路径、18 个窗口数据点，正常渲染 |
| 语气曲线 | 音高、响度、基线与事件图层均正常渲染 |
| 类别假设 | 4 项，均带“非直接分类”的解释提示 |
| 强调候选 | 1 项；点击后播放从约 5.5 秒处开始 |
| 播放同步 | 语气游标与情绪游标同步移动，并在 8.4 秒到达终点 |
| 控制台 | 0 条 JavaScript error |

界面视觉检查通过：指标层级清楚，VAD 颜色图例与曲线一致，研究许可、域偏移和心理状态限制均在结果区直接显示。

## 6. 发布判断

当前状态：**v0.8 本地模型、输出文件、真实语音方向性检查、音乐回归和浏览器交互全部通过，可作为本地研究版交付。**

商业化阻断项：当前 Wav2Small 权重和 RAVDESS 数据均为 CC BY-NC-SA 4.0，不能直接用于商业产品。商业版必须取得单独许可，或用有明确商业授权的自有/采购数据重新训练并重新验证。
