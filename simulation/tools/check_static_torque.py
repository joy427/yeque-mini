import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cfg = json.loads((ROOT / "config" / "lamp_parameters.json").read_text(encoding="utf-8-sig"))
links = cfg["links"]
head = cfg["head"]
accessories = cfg.get("accessories", [])
accessory_mass = sum(a["mass_kg"] for a in accessories)
g = 9.81

# Distances are measured outward from each pitch axis. The horizontal-arm pose
# gives the simple worst-case static gravity moment for this planar model.
scenarios = [
    ("shoulder_pitch", [(links[0]["mass_kg"], links[0]["length_m"] / 2),
                         (links[1]["mass_kg"], links[0]["length_m"] + links[1]["length_m"] / 2),
                         (links[2]["mass_kg"], links[0]["length_m"] + links[1]["length_m"] + links[2]["length_m"] / 2),
                         (head["mass_kg"] + head["payload_kg"] + accessory_mass,
                          sum(x["length_m"] for x in links) + head["length_m"] / 2)]),
    ("elbow_pitch", [(links[1]["mass_kg"], links[1]["length_m"] / 2),
                      (links[2]["mass_kg"], links[1]["length_m"] + links[2]["length_m"] / 2),
                      (head["mass_kg"] + head["payload_kg"] + accessory_mass,
                       links[1]["length_m"] + links[2]["length_m"] + head["length_m"] / 2)]),
    ("wrist_pitch", [(links[2]["mass_kg"], links[2]["length_m"] / 2),
                      (head["mass_kg"] + head["payload_kg"] + accessory_mass,
                       links[2]["length_m"] + head["length_m"] / 2)]),
    ("head_tilt", [(head["mass_kg"] + head["payload_kg"] + accessory_mass, head["length_m"] / 2)]),
]

print("水平伸展姿态：静态重力扭矩粗估（Nm）")
print("未包含加速、摩擦、线缆、冲击、装配偏差；采购时需留安全余量。\n")
joint_map = {j["name"]: j for j in cfg["joints"]}
for name, masses in scenarios:
    torque = sum(mass * g * radius for mass, radius in masses)
    servo = joint_map[name]
    rated = servo.get("servo_torque_nm")
    if rated is None:
        status = "舵机数据未填写：无法判断选型余量"
    else:
        margin = rated / torque if torque else float("inf")
        status = f"候选输出扭矩 {rated:.3f} Nm；静态余量倍率 {margin:.2f}x"
    print(f"{name:16s} 需求约 {torque:.3f} Nm | {status}")

print("\n注意：静态扭矩只是筛选；舵机规格里的堵转扭矩不能直接当持续工作扭矩。")
