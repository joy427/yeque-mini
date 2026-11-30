# Autonomous Lamp 五自由度复刻仿真（预研版）

该项目用 Webots 建立一个可改参数的五关节桌面机械臂模型，目标是先检查运动范围、几何干涉和负载扭矩，再决定采购哪些零件。

## 启动

1. 双击同目录的 **启动台灯仿真.cmd**。启动器重新生成场景，并打开本机 D 盘 game 目录已安装的 Webots R2025a。
2. 台灯打开时保持挺立。若需要循环姿态的单次测试，可在启动前设置环境变量 LAMP_POSE_DEMO=1。完整演示会更新 reports/latest_motion.json，其中包含目标角和模拟传感器角度。
3. 点击 3D 视图后，按主键盘 1 / 2 / 3 / 4 切换姿态。Q/A、W/S、E/D、R/F、T/G 分别让底座、肩、肘、腕、灯头增减 5°。这些按键可随时接管自动演示。如果仿真时钟暂停，请先点播放。
4. 修改 config/lamp_parameters.json 后关闭台灯场景，再用启动器打开。计算静态扭矩.cmd 可以单独运行。

## 重要：当前是可运行的参数化骨架

- 连杆尺寸、质量和关节限位均是**起始假设**，并非 Autonomous Lamp 的实测尺寸。
- `simulated_torque_cap_nm` 是仿真马达上限占位值，不代表某一款舵机的真实额定/堵转扭矩。
- 开始选型前，要用 CAD/秤量结果替换连杆尺寸、质量、灯头重心；再按舵机官方数据表填写扭矩、电压、空载速度和电流。
- 该模型能做关节路径/碰撞/静态重力负载的初筛，不能准确预测总线通信延迟、回差、发热、瞬时堵转电流或真实寿命。

## 参数

编辑 `config\lamp_parameters.json` 后重跑 `生成仿真模型.cmd`。本项目特意把舵机额定参数留空，避免把未核实的网上参数误当成采购依据。

## 结构

- `config/lamp_parameters.json`：可调尺寸、质量、限位与候选执行器数据。
- `tools/generate_world.py`：从参数生成 Webots 世界。
- `worlds/companion_desk.wbt` 是桌面互动场景，有灯头相机、阅读灯、可推动的小车和绿色手边区。从 MelodyMap 点击“连接 Webots 台灯”可启用语音联动。
- `worlds/studio_lamp.wbt` 是先前的姿态演示场景。
- `controllers/lamp_controller/lamp_controller.py`：姿态预设与键盘控制。
- `tools/check_static_torque.py`：水平展开最不利姿态的静态扭矩估算。
- `reports/`：后续验证记录。

## 硬件安全

官方参考搭建资料中有一处舵机供电线路描述不一致。实物上电前必须核对舵机版本、总线驱动板、电源电压/电流和数据表；先单舵机台架验证，再接整臂。

