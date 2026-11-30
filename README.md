# MelodyMap Lamp

Windows 桌面应用 MelodyMap v0.12.2 和配套的 Webots 桌面台灯仿真。应用支持音乐分析、旋律与 Hook 可视化、配乐试听、实时普通话转写和语气分析。台灯能跟随口令点头、摇头、照亮笔记本，或把小车推到桌上的指定区域。

![台灯推动桌面小车](simulation/reports/companion-desk.png)

## 工程目录

- [桌面应用](desktop/README.md) 包含源码、测试、启动器和各版需求与验证文档。
- [Webots 仿真](simulation/README.md) 包含世界文件、控制器、机械参数和静态扭矩估算。
- [早期研究和版本文档](docs/earlier-versions/) 记录了音乐和语音分析的设计演进。

## 在开发机运行

在 Windows 安装 Webots R2025a，保留本机的 Python 3.10 环境和数据目录 `D:\MelodyMap`，双击 `desktop\启动 MelodyMap Desktop.vbs`。在实时面板连接 Webots，选择输入设备，点击“开始实时聆听”。试说“陪我看书”或“摇摇头”。如果 Webots 安装在其他目录，可用环境变量 `MELODYMAP_WEBOTS_EXE` 指向 webotsw.exe。

## 在另一台电脑准备依赖

仓库根目录的 requirements.lock.txt 记录了开发机基础依赖；桌面层依赖在 desktop/requirements-desktop.txt。CPU 版 torch 和 torchaudio 的安装需使用提供相应构建的 PyTorch 源。Windows 备用中文口令识别与测试语音合成使用 pythonnet 和 Windows 中文语音组件。已有启动器使用 D 盘环境内的 python.exe；使用标准 venv 时，请用该环境 Scripts 目录中的 python.exe 启动 desktop/app/desktop.py。

普通话转写使用 [SenseVoice Small INT8](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) 的 model.int8.onnx 和 tokens.txt，放入 `D:\MelodyMap\models\sensevoice-small-int8`。语气模型使用 [audEERING wav2small](https://huggingface.co/audeering/wav2small)，模型权重放入 `D:\MelodyMap\models\audeering-wav2small`。第三方模型的使用条件见各自模型卡。

部分测试需要自行取得 ESD 语音数据或使用 desktop/app 中的示例音频生成器。Git 归档包含源码、仿真和文档，个人音频、模型权重、本机设备偏好及分析结果保留在开发机。
