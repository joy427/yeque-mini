# 页雀 Mini · Yeque Mini

一盏会陪你读书的机器人台灯。当前原型沿用 MelodyMap 的本地语音处理与 Webots 仿真。先试“小页雀，陪我看书”，再观察灯头是否停在阅读姿态。此版本支持在已开启聆听后用名字称呼台灯，常用口令也可直接说。

在 v0.12.4 中，说“在我感到沮丧的时候，把小车推给我”，页雀会尝试记住这一偏好。若它只听清了推车动作，会问你希望在什么时候推。补答“我沮丧的时候”即可。看到“已记住”后，再说“我有点沮丧”，就能观察台灯如何回应。[从收音、复听到推车的关键处理方法](docs/页雀_关键环节.md)

## 快速验证一个改动

在实时面板试说“小页雀，陪我看书”。等灯头照向笔记本，说“摇摇头”，它会开着灯轻摇一次，再转回原来的角度。摇头时说“回到待机”可以提前结束阅读并关灯。

在装好 NumPy 和 SciPy 的项目 Python 环境中，从仓库根目录运行 `python -m unittest discover -s desktop/tests -p "test_*.py" -v`。这组测试覆盖文字口令、补问和台灯状态，可在没有麦克风与 Webots 的环境运行。完整语音测试的依赖和命令见[复现步骤](docs/页雀_关键环节.md#如何复现)。

每个行为先用一句用户指令和预期动作描述；在短分支实现，同时补一条回归用例。克隆后运行一次 `git config core.hooksPath .githooks`，每次推送前 Git 会自动运行离线用例。本开发机已启用，云端 CI 待配置。涉及音频、灯头位置或光照的改动，在 PR 里另附本机仿真或样机观测结果。第一条验收是阅读指令只触发一次、安静时保持姿态、带否定的指令不触发。

## MelodyMap 原型

[页雀项目需求](docs/页雀_项目需求.md) · [本机验证结果](docs/页雀_项目验证.md)

Windows 桌面应用 MelodyMap v0.12.4 和配套的 Webots 桌面台灯仿真。应用支持音乐分析、旋律与 Hook 可视化、配乐试听、实时普通话转写和语气分析。台灯能跟随口令点头、摇头、照亮笔记本，或把小车推到桌上的指定区域。

![台灯推动桌面小车](simulation/reports/companion-desk.png)

## 工程目录

- [桌面应用](desktop/README.md) 包含源码、测试、启动器和各版需求与验证文档。
- [Webots 仿真](simulation/README.md) 包含世界文件、控制器、机械参数和静态扭矩估算。
- [早期研究和版本文档](docs/earlier-versions/) 记录了音乐和语音分析的设计演进。

## 在开发机运行

页雀支持跨启动保存、查询和删除语音偏好，以及单次动作例外。使用方法、模型文件、存储位置和验收步骤见[本地偏好记忆](docs/页雀_本地偏好记忆.md)。

在 Windows 安装 Webots R2025a，保留本机的 Python 3.10 环境和数据目录 `D:\MelodyMap`，双击 `desktop\启动 MelodyMap Desktop.vbs`。在实时面板连接 Webots，选择输入设备，点击“开始实时聆听”。试说“陪我看书”或“摇摇头”。如果 Webots 安装在其他目录，可用环境变量 `MELODYMAP_WEBOTS_EXE` 指向 webotsw.exe。

## 在另一台电脑准备依赖

语义动作使用本地中文 BGE Small v1.5。安装桌面依赖后，将 `tokenizer.json` 和 `onnx/model_int8.onnx` 两个文件同放到 `D:\MelodyMap\models\bge-small-zh-v1.5\`，保留各自的文件名。模型文件 SHA-256 为 `b9837c19ce154ff0726d398ee77abbc03a7faf0476c6f93016c84e531be7ebb5`。重新打开桌面应用即可离线使用。模型缺失时仍支持原有口令。[固定版本下载目录](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781)

仓库根目录的 requirements.lock.txt 记录了开发机基础依赖；桌面层依赖在 desktop/requirements-desktop.txt。CPU 版 torch 和 torchaudio 的安装需使用提供相应构建的 PyTorch 源。Windows 备用中文口令识别与测试语音合成使用 pythonnet 和 Windows 中文语音组件。已有启动器使用 D 盘环境内的 python.exe；使用标准 venv 时，请用该环境 Scripts 目录中的 python.exe 启动 desktop/app/desktop.py。

普通话转写使用 [SenseVoice Small INT8](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) 的 model.int8.onnx 和 tokens.txt，放入 `D:\MelodyMap\models\sensevoice-small-int8`。语气模型使用 [audEERING wav2small](https://huggingface.co/audeering/wav2small)，模型权重放入 `D:\MelodyMap\models\audeering-wav2small`。第三方模型的使用条件见各自模型卡。

部分测试需要自行取得 ESD 语音数据或使用 desktop/app 中的示例音频生成器。Git 归档包含源码、仿真和文档，个人音频、模型权重、本机设备偏好及分析结果保留在开发机。
