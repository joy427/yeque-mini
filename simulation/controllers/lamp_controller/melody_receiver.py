"""Webots side of the local MelodyMap link. Angles are in model joint order."""
import json
import math
import socket
import time

POSES = {
    "read": [8, 46, -68, 10, -27],
    "notice": [-30, 79, -56, 5, -35],
    "attend": [-37, 72, -59, 10, -40],
    "soft": [-12, 67, -61, -4, -45],
    "lift": [-25, 83, -27, 8, -24],
    "comfort": [-46, 53, -50, 4, -47],
    "space": [20, 81, -91, 27, -29],
    "curious": [-54, 81, -44, 22, -43],
}

# Each entry gives the simulation time and the next joint target.
GESTURES = {
    "nod": [(0, [-18, 76, -58, -8, -64]), (.52, [-18, 78, -55, 9, -24]),
            (1.04, [-18, 76, -58, -8, -64]), (1.56, [-18, 78, -55, 9, -24])],
    "shake": [(0, [-47, 78, -62, 4, -40]), (.55, [7, 78, -62, 4, -40]),
              (1.33, [-47, 78, -62, 4, -40]), (2.06, [-34, 78, -62, 4, -40])],
    # Approach above the rear bumper, lower, extend along the marked lane, then lift clear.
    "deliver": [(0, [-16, 68, -100, 0, 32]), (.9, [-16, 51.4, -112.3, 0, 60.9]),
                (2.0, [-16, 45.9, -102.1, 0, 56.2]), (2.55, [-16, 35.5, -83.2, 0, 47.7]),
                (3.15, [-16, 25, -65, 0, 40]), (3.85, [-16, 8, -34, 0, 26]),
                (4.9, [-16, 30, -58, 6, 32])],
}

# Swing only the base so that the tilt and reach of the reading light stay fixed.
READ_YAW, *READ_BENDS = POSES["read"]
READING_SHAKE = [(0, [READ_YAW - 7, *READ_BENDS]),
                 (.9, [READ_YAW + 7, *READ_BENDS]), (2.8, POSES["read"])]


def shake_frames(reading, msg, rest):
    count = 2 if msg.get("count") == 2 else 1
    gentle = msg.get("gentle") is True
    if not reading and not gentle and count == 1:
        return GESTURES["shake"]
    if reading and not gentle and count == 1:
        return READING_SHAKE
    centre, *bends = POSES["read"] if reading else rest
    span = (5 if gentle else 7) if reading else (9 if gentle else 25)
    frames = []
    for cycle in range(count):
        frames.extend([(3.8*cycle, [centre-span, *bends]),
                       (3.8*cycle+.95, [centre+span, *bends])])
    frames.append((3.8*(count-1)+2.8, [centre, *bends]))
    return frames

def rim_position(angles, config):
    yaw, *bends = map(math.radians, angles)
    lengths = [link["length_m"] for link in config["links"]] + [config["head"]["length_m"]]
    z = config["base"]["height_m"] + config["base"]["post_height_m"]
    reach = pitch = 0
    for length, bend in zip(lengths, bends):
        pitch += bend
        reach += length*math.cos(pitch)
        z += length*math.sin(pitch)
    return [reach*math.cos(yaw), reach*math.sin(yaw), z]


def see_desk(camera, angles, config):
    rim = rim_position(angles, config)
    yaw = math.radians(angles[0])
    pitch = math.radians(sum(angles[1:]))
    forward = (math.cos(yaw)*math.cos(pitch), math.sin(yaw)*math.cos(pitch), math.sin(pitch))
    up = (-math.cos(yaw)*math.sin(pitch), -math.sin(yaw)*math.sin(pitch), math.cos(pitch))
    left = (-math.sin(yaw), math.cos(yaw), 0)
    mount = config["desk_camera"]
    tilt = math.radians(mount["downward_deg"])
    c, s = math.cos(tilt), math.sin(tilt)
    objects = []
    for obj in camera.getRecognitionObjects():
        x,y,z = obj.getPosition()
        along = mount["offset_forward_m"]-config["head"]["length_m"] + c*x+s*z
        above = mount["offset_up_m"] + c*z-s*x
        center = [rim[i]+along*forward[i]+above*up[i]+y*left[i] for i in range(3)]
        objects.append(dict(model=obj.getModel(), range_cm=round(100*math.hypot(x,y,z),1), center=center))
    return objects


def run(robot, timestep, motors, sensors, joints, command_pose, rest, config):
    poses = {**POSES, "rest": rest}
    toy = robot.getFromDef("DESK_TOY") if robot.getSupervisor() else None
    address = ("127.0.0.1", 49739 if toy else 49738)
    protocol = "melody-lamp/3" if toy else "melody-lamp/2"
    if toy:
        origin = list(toy.getField("translation").getSFVec3f())
        rotation = list(toy.getField("rotation").getSFRotation())
        goal = robot.getFromDef("OWNER_AREA").getPosition()
        poses["reset_toy"] = rest
        light = robot.getFromDef("READING_LIGHT").getField("on")
        reference = robot.getFromDef("RIM_POINT")
        camera = robot.getDevice("desk_camera")
        camera.enable(8*timestep)
        camera.recognitionEnable(8*timestep)
    reset_pending = reset_applied = False
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as channel:
        channel.bind(address)
        channel.setblocking(False)
        current = "rest"
        owner, deadline = None, 0.0
        last_command, frames, stage = None, [], 0
        reading = False
        last_seq = -1
        target = rest
        checking = False
        blocked = ""
        started = robot.getTime()
        while robot.step(timestep) != -1:
            now = time.monotonic()
            if now >= deadline:
                owner = None
            angles = [round(math.degrees(s.getValue()), 2) for s in sensors]
            if checking and robot.getTime()-started >= .65:
                ready = max(abs(a-b) for a,b in zip(angles,rest)) < 2
                seen = see_desk(camera, angles, config) if ready else []
                aligned = any(o["model"]=="toy_car" and math.dist(o["center"][:2], origin[:2])<.045 for o in seen)
                if aligned:
                    checking = False
                    frames = GESTURES["deliver"]
                    stage, started = 0, robot.getTime()
                    target = frames[0][1]
                    command_pose(target)
                elif robot.getTime()-started > 3.5:
                    checking = False
                    blocked = "灯头没有在出发位置看见小车"
            if stage+1 < len(frames) and robot.getTime()-started >= frames[stage+1][0]:
                stage += 1
                target = frames[stage][1]
                command_pose(target)
            if reading and current == "shake" and stage == len(frames)-1:
                if max(abs(a-b) for a,b in zip(angles, target)) <= 2:
                    current = "read"
                    frames = []
            if reset_pending and max(abs(a-b) for a,b in zip(angles,rest)) <= 2:
                if reset_applied:
                    reset_pending = math.dist(toy.getPosition(), origin) >= .002
                else:
                    reset_applied = True
                    toy.getField("translation").setSFVec3f(origin)
                    toy.getField("rotation").setSFRotation(rotation)
                    toy.resetPhysics()
            for _ in range(16):
                try:
                    data, peer = channel.recvfrom(1024)
                except BlockingIOError:
                    break
                try:
                    msg = json.loads(data)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(msg, dict) or msg.get("protocol") != protocol:
                    continue
                busy = owner is not None and owner != peer
                action = msg.get("action")
                seq = msg.get("seq")
                if peer != owner and not busy:
                    last_seq = -1
                stale = isinstance(seq, int) and seq <= last_seq
                if not busy:
                    owner, deadline = peer, now + 1.6
                    if isinstance(seq, int) and not stale:
                        last_seq = seq
                if isinstance(action, str) and (action in poses or action in GESTURES) and not busy and not stale:
                    duplicate_push = current == action == "deliver" and stage+1 < len(frames)
                    command = (peer, action, msg.get("token", 0))
                    if not duplicate_push and command != last_command:
                        last_command = command
                        current = action
                        reading = action == "read" or (action == "shake" and msg.get("reading", reading) is True)
                        frames = shake_frames(reading, msg, rest) if action == "shake" else GESTURES.get(action, [])
                        checking, blocked = False, ""
                        reset_pending = action == "reset_toy"
                        reset_applied = False
                        if toy:
                            light.setSFBool(reading)
                        if action == "deliver" and toy and math.dist(toy.getPosition()[:2], goal[:2]) < .045:
                            frames = [(0, GESTURES["deliver"][-1][1])]
                        elif action == "deliver" and toy:
                            checking = True
                            frames = [(0, rest)]
                        stage, started = 0, robot.getTime()
                        target = frames[0][1] if frames else poses[current]
                        speed = 87 if action in ("lift", "curious", "notice", "nod", "shake") else 58
                        if reading and action == "shake":
                            speed = 12
                        for motor, joint in zip(motors, joints):
                            motor.setVelocity(min(math.radians(speed), motor.getMaxVelocity()))
                        command_pose(target)
                error = max(abs(a-b) for a, b in zip(angles, target))
                response = dict(protocol=protocol, seq=msg.get("seq"), busy=busy,
                                command_token=last_command[2] if last_command else None,
                                action=current, angles=angles, error_deg=round(error, 2), in_sequence=stage+1<len(frames) or reset_pending or checking,
                                blocked=blocked)
                if toy:
                    position = toy.getPosition()
                    rim = rim_position(angles, config)
                    response["rim_cm"] = [round(v*100,1) for v in rim]
                    response["fk_error_mm"] = round(1000*math.dist(rim,reference.getPosition()),2)
                    response["visible"] = see_desk(camera, angles, config)
                    response["reading_light"] = bool(light.getSFBool())
                    response["toy"] = dict(position=position, moved_cm=round(100*math.dist(position[:2],origin[:2]),1),
                                           at_owner=math.dist(position[:2], goal[:2]) < .045 and abs(position[2]-origin[2]) < .02)
                channel.sendto(json.dumps(response).encode(), peer)
