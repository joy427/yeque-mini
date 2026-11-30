from controller import Supervisor, Keyboard
import json
import math
import os
from pathlib import Path

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())
root = Path(__file__).resolve().parents[2]
config = json.loads((root / "config" / "lamp_parameters.json").read_text(encoding="utf-8-sig"))
joints = config["joints"]
motors, sensors = [], []
rest = config["rest_deg"]
for joint, angle in zip(joints, rest):
    motor = robot.getDevice(joint["name"])
    motor.setVelocity(motor.getMaxVelocity())
    motor.setPosition(math.radians(angle))
    motors.append(motor)
    sensor = robot.getDevice(joint["name"] + "_sensor")
    sensor.enable(timestep)
    sensors.append(sensor)

poses = {
    "1": rest,
    "2": [0, -10, 35, -25, 0],
    "3": [25, 35, -45, 10, 12],
    "4": [-20, 65, -95, 55, -25],
}
keyboard = Keyboard()
keyboard.enable(timestep)
key_joint = {"q": (0, 5), "a": (0, -5), "w": (1, 5), "s": (1, -5),
             "e": (2, 5), "d": (2, -5), "r": (3, 5), "f": (3, -5),
             "t": (4, 5), "g": (4, -5)}
last_key = -1

def command_pose(values):
    clamped = []
    for i, value in enumerate(values):
        value = max(joints[i]["min_deg"], min(joints[i]["max_deg"], value))
        motors[i].setPosition(math.radians(value))
        clamped.append(round(value, 1))
    print("Target joints (deg):", clamped)

if os.environ.get("MELODYMAP_LAMP_LINK") == "1":
    from melody_receiver import run
    run(robot, timestep, motors, sensors, joints, command_pose, rest, config)
    raise SystemExit

print("Lamp replica ready. 1-4 = poses; Q/A W/S E/D R/F T/G = joint +/- 5 deg.")
# Run the same presets exposed on the keyboard. A manual key takes over immediately.
sequence = ["1", "2", "3", "4", "1"]
demo_index = 0 if os.environ.get("LAMP_POSE_DEMO") == "1" else len(sequence)
hold_seconds = 2.0
deadline = robot.getTime() + hold_seconds
results = []
report = root / "reports" / "latest_motion.json"
command_pose(poses[sequence[0]])
while robot.step(timestep) != -1:
    key = keyboard.getKey()
    if key == -1 and demo_index < len(sequence) and robot.getTime() >= deadline:
        pose = sequence[demo_index]
        measured = [round(math.degrees(sensor.getValue()), 3) for sensor in sensors]
        target = [max(j["min_deg"], min(j["max_deg"], a)) for j, a in zip(joints, poses[pose])]
        results.append(dict(pose=pose, target_deg=target, measured_deg=measured,
                            max_error_deg=round(max(abs(a-b) for a,b in zip(target, measured)), 3)))
        demo_index += 1
        if demo_index < len(sequence):
            command_pose(poses[sequence[demo_index]])
            deadline = robot.getTime() + hold_seconds
        else:
            temp = report.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(joints=[j["name"] for j in joints], samples=results),
                                       indent=2), encoding="utf8")
            temp.replace(report)
            print("Demo finished. Keyboard control ready.", flush=True)
    if key != -1 and key != last_key:
        char = chr(key).lower() if key < 256 else ""
        if char in poses or char in key_joint:
            demo_index = len(sequence)
        if char in poses:
            command_pose(poses[char])
        elif char in key_joint:
            idx, delta = key_joint[char]
            current = [math.degrees(sensor.getValue()) for sensor in sensors]
            current[idx] += delta
            command_pose(current)
    last_key = key
