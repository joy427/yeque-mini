# MelodyMap v0.1 本地模型选型

**日期：** 2026-11-24  
**结论：** v0.1 以 Basic Pitch + Beat This! + librosa 为生产基线，分轨和大型音乐表征模型保持可插拔。

## 1. 当前硬件检测

- 内存：用户报告 32 GB；
- 存储：C 盘可用约 9.9 GB，D 盘可用约 54.5 GB；
- Windows 当前仅识别到 AMD Radeon(TM) Graphics；
- 未发现 NVIDIA 设备，`nvidia-smi` 不可用；
- 用户报告拥有 RTX 4060 Ti，但在当前系统中尚不可用于 CUDA 推理。

因此安装方案必须先支持 CPU。NVIDIA 显卡恢复识别后，再启用 CUDA 加速和高计算量分轨模型。

## 2. v0.1 推荐组合

| 任务 | 首选 | 用途 | 选择原因 |
|---|---|---|---|
| 音符转录 | Basic Pitch | 单人声、哼唱、单件主奏转音符 | 轻量、Windows可用、Apache 2.0、CPU可运行 |
| 节拍与强拍 | Beat This! `final0` | beat/downbeat | 准确、可用GPU或CPU、代码和发布权重为MIT |
| 快速节拍模型 | Beat This! `small0` | 机器人或低算力预览 | 权重约8.1 MB，适合快速推理 |
| 动机发现 | librosa + 自研算法 | 自相似矩阵、DTW、聚类 | 可解释、无需训练、最贴合产品差异 |
| 音频标准化 | FFmpeg | 解码、采样率、声道 | 稳定且与模型解耦 |

核心分析不依赖大语言模型。

## 3. 4060 Ti 可用后的升级

### 声部分离

- 原型：HTDemucs；
- 高质量候选：BS-RoFormer/MelBand-RoFormer；
- 所有分轨模型通过 `StemSeparationProvider` 接口调用；
- 每个具体权重单独核验许可证，不能只依据代码仓库许可证判断商业可用性；
- 8 GB显存使用短分段和半精度；16 GB显存可以提高分段长度和并发。

### 人声基频

- 候选：RMVPE；
- 适合从复音音乐中估计人声F0；
- 输出连续音高曲线，不直接等于完整音符转录；
- 在确认代码和权重商业许可证后才进入生产。

### 多乐器转录

- 研究候选：YourMT3+；
- 能进行多乐器、多轨转录，但代码为GPL-3.0且项目仍带有预发布属性；
- 用于离线对比和评测，不作为v0.1闭源桌面产品的默认依赖；
- 正式使用前完成许可证和分发方式审查。

### 音乐语义与情绪

- 候选：MERT-v1-95M；
- 后续可用于曲风、情绪和音乐表征；
- MERT代码为Apache 2.0；
- 330M版本不是旋律动机识别的必要条件，先不安装。

## 4. 暂不作为商业默认项

- Essentia官方预训练模型：部分模型为CC BY-NC-SA 4.0，商业化需另行获得许可；
- YourMT3+：研究价值高，但许可证和工程成熟度不适合直接成为首版核心；
- Demucs：能够工作，但官方仓库已归档，不能成为唯一分轨实现；
- 未说明权重来源和许可证的UVR社区模型：只能进入实验环境。

## 5. 推荐部署目录

由于C盘空间紧张，所有模型和缓存放在D盘：

```text
D:\MelodyMap\
  models\
    basic-pitch\
    beat-this\
    separators\
  cache\
    huggingface\
    torch\
  temp\
  test-audio\
  results\
```

项目级环境变量：

```text
HF_HOME=D:\MelodyMap\cache\huggingface
TORCH_HOME=D:\MelodyMap\cache\torch
MELODYMAP_TEMP=D:\MelodyMap\temp
```

不在未验证前修改Windows全局TEMP目录。

## 6. 决策顺序

1. 先用CPU安装Basic Pitch、Beat This!和librosa；
2. 用10段哼唱、人声和单乐器验证音符与动机；
3. 修复或确认RTX 4060 Ti驱动；
4. 确认显存是8 GB还是16 GB；
5. 再安装一个分轨模型进行完整歌曲测试；
6. v0.1通过验证后才评估MERT和YourMT3+。

## 7. 参考

- Basic Pitch：https://github.com/spotify/basic-pitch
- Beat This!：https://github.com/CPJKU/beat_this
- Demucs：https://github.com/facebookresearch/demucs
- BS-RoFormer：https://github.com/lucidrains/BS-RoFormer
- YourMT3+：https://github.com/mimbres/YourMT3
- MERT：https://github.com/yizhilll/MERT
- Essentia模型：https://essentia.upf.edu/models.html

