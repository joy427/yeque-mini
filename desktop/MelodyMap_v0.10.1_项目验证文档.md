# MelodyMap Desktop v0.10.1 项目验证

本机 Windows 桌面版已通过以下检查，结束时录音状态为已停止。

| 检查 | 结果 |
| --- | --- |
| 自动输入 | 自动选中麦克风阵列（Realtek(R) Audio），48 kHz。桌面服务收到真实音频帧，随后成功释放设备 |
| 开始时立即停止 | 通过页面点击开始后立即点击停止，最终状态为已停止，可再次录音 |
| 滚动与快捷键 | 在 Edge 中打开同一桌面服务页面，实际验证滚动后出现的浮动按钮和 Esc 均能停止真实麦克风 |
| 模型忙碌与快速重录 | 人为阻塞分析后调用停止，采集进程在该次测试中 15 ms 内退出。旧分析完成后未覆盖新会话状态 |
| 系统输入切换 | 用模拟默认端点变更验证旧采集进程退出、新设备会话开始；手选模式保持原设备。未实际插拔耳机 |
| 台灯回归 | 现有 Webots 场景未回报，改用同一模型和控制器的独立仿真实例。测试音频触发侧头倾听，关节误差 0°；停止后回到待机，首次到位回报的最大误差为 1.8° |

录音控制的回归测试位于 `tests/check_recording_controls.cjs` 和 `tests/check_capture_lifecycle.py`。设备切换检测采用 Windows 提供的首选输入标识。[Microsoft 输入设备文档](https://learn.microsoft.com/en-us/windows-hardware/drivers/audio/accessing-the-preferred-device-id)
