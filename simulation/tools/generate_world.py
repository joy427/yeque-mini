import json
import math
from desk_scene import desk_scene
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "lamp_parameters.json"
OUT = ROOT / "worlds" / "companion_desk.wbt"

def f(value):
    return f"{float(value):.6f}".rstrip("0").rstrip(".") or "0"

def rad(deg):
    return math.radians(float(deg))

INK = "0.075 0.17 0.17"
ENAMEL = "0.78 0.78 0.68"
BRASS = "0.67 0.43 0.19"


def part(geometry, tint, xyz, metal=0.25, glow=None, rotation=None):
    x, y, z = map(f, xyz)
    emission = f"emissiveColor {glow}" if glow else ""
    turn = f"rotation {rotation}" if rotation else ""
    return f"""Pose {{ translation {x} {y} {z} {turn} children [
        Shape {{ appearance PBRAppearance {{ baseColor {tint} roughness 0.36 metalness {metal} {emission} }}
        geometry {geometry} }} ] }}"""


def lathe(profile):
    # Revolve a back-to-front profile around the local optical axis (+X).
    n = 48
    points, faces = [], []
    for row, (x, radius) in enumerate(profile):
        for col in range(n):
            theta = 2 * math.pi * col / n
            points.append(f"{f(x)} {f(radius*math.cos(theta))} {f(radius*math.sin(theta))}")
            if row:
                a = (row - 1)*n + col
                b = (row - 1)*n + (col+1) % n
                faces.append(f"{a} {b} {b+n} {a+n} -1")
    return f"IndexedFaceSet {{ creaseAngle 0.85 coord Coordinate {{ point [ {', '.join(points)} ] }} coordIndex [ {', '.join(faces)} ] }}"


def shade(head):
    length, radius = head["length_m"], head["width_m"]/2
    def shell(section, tint, metal=0.25):
        profile = [(x*length, r*radius) for x, r in section]
        return part(lathe(profile), tint, (0, 0, 0), metal)
    return "\n".join([
        shell([(0,.01),(0,.26),(.08,.30),(.26,.36),(.36,.44),(.78,.91),(.93,1),(1,1)], ENAMEL),
        shell([(.96,1.012),(1.015,1.012),(1.02,.95)], BRASS, .66),
        shell([(1.02,.95),(.92,.95),(.77,.84),(.53,.61)], "0.89 0.80 0.60"),
        part(f"Cylinder {{ radius {f(radius*.625)} height 0.003 }}", "1 0.91 0.71",
             (.54*length,0,0), .04, "0.85 0.68 0.44", "0 1 0 1.570796"),
        shell([(.10,.31),(.18,.34)], INK)
    ])


def link_shape(link, index):
    length, height = link["length_m"], link["thickness_m"]
    rail = height * (.29 if index < 2 else .38)
    parts = []
    for side in (-1, 1):
        parts.append(part(f"Box {{ size {f(length)} {f(rail)} 0.009 }}",
                          INK, (length/2, side*height*.49, 0)))
    # Exposed brass tie rod, with a sleeved end and metal pivot caps.
    parts.append(part(f"Cylinder {{ radius 0.0028 height {f(length*.8)} }}",
                      BRASS, (length*.50,0,.008), .65, rotation="0 1 0 1.570796"))
    parts.append(part(f"Cylinder {{ radius 0.005 height {f(length*.32)} }}",
                      ENAMEL, (length*.30,0,.008), rotation="0 1 0 1.570796"))
    for x in (0, length):
        parts.append(part(f"Cylinder {{ radius {f(height*.65)} height 0.034 }}", INK, (x,0,0)))
        for side in (-1,1):
            parts.append(part(f"Cylinder {{ radius {f(height*.40)} height 0.003 }}",
                              BRASS, (x,0,side*.019), .64))
    return "\n".join(parts)

def link_bounds(link):
    L,H=link["length_m"],link["thickness_m"]
    return f'''Group {{ children [ Pose {{ translation {f(L/2)} 0 0 children [ Box {{ size {f(L)} {f(H)} 0.045 }} ] }} Sphere {{ radius 0.026 }} ] }}'''

def motor_device(j):
    lo,hi=rad(j["min_deg"]),rad(j["max_deg"])
    return f'''device [ RotationalMotor {{ name "{j['name']}" maxVelocity {f(rad(j['max_velocity_deg_s']))} maxTorque {f(j['simulated_torque_cap_nm'])} minPosition {f(lo)} maxPosition {f(hi)} }} PositionSensor {{ name "{j['name']}_sensor" }} ]'''

def pitch_joint(index, cfg):
    j=cfg["joints"][index]
    lo,hi=rad(j["min_deg"]),rad(j["max_deg"])
    axis=" ".join(str(x) for x in j["axis"])
    if index == 1:
        anchor=f"0 {f(cfg['base']['post_height_m'])} 0"
        link=cfg["links"][0]
        endpoint_name="upper_arm"
        endpoint_children=link_shape(link,0)+"\n"+pitch_joint(2,cfg)
        bounds=link_bounds(link)
        mass=link["mass_kg"]
    elif index in (2,3):
        preceding=cfg["links"][index-2]
        anchor=f"{f(preceding['length_m'])} 0 0"
        link=cfg["links"][index-1]
        endpoint_name=link["name"]
        endpoint_children=link_shape(link,index-1)+"\n"+pitch_joint(index+1,cfg)
        bounds=link_bounds(link)
        mass=link["mass_kg"]
    else:
        preceding=cfg["links"][2]
        anchor=f"{f(preceding['length_m'])} 0 0"
        head=cfg["head"]
        L,W,H=head["length_m"],head["width_m"],head["height_m"]
        endpoint_name="lamp_head"
        camera = cfg["desk_camera"]
        # Compose downward tilt around local Z with the camera's -90 degree mount about X.
        half = rad(camera["downward_deg"])/2
        c, s = math.cos(half), math.sin(half)
        norm = math.sqrt(c*c+2*s*s)
        rotation = " ".join(f(v) for v in (-c/norm, s/norm, -s/norm, 2*math.acos(c/math.sqrt(2))))
        endpoint_children = shade(head) + f""" Camera {{ name "desk_camera" translation {camera['offset_forward_m']} {camera['offset_up_m']} 0
          rotation {rotation} fieldOfView {camera['field_of_view_rad']} width 160 height 120 near .008
          recognition Recognition {{ maxRange .95 occlusion 1 }} }}
          DEF RIM_POINT Pose {{ translation {f(L)} 0 0 }}
          DEF READING_LIGHT SpotLight {{
          location {f(L*1.04)} 0 0 direction 1 0 0 on FALSE color 1 .88 .64
          intensity 2.4 radius .7 beamWidth .25 cutOffAngle .46 attenuation 0 2 0 }}"""
        bounds = f'Pose {{ translation {f(L/2)} 0 0 rotation 0 1 0 1.570796 children [ Cylinder {{ radius {f(W/2)} height {f(L)} }} ] }}'
        mass=head["mass_kg"]+head["payload_kg"]+sum(a["mass_kg"] for a in cfg.get("accessories", []))
    initial = f(rad(cfg["rest_deg"][index]))
    return f'''HingeJoint {{ jointParameters HingeJointParameters {{ position {initial} anchor {anchor} axis {axis} minStop {f(lo)} maxStop {f(hi)} }}
      {motor_device(j)}
      endPoint Solid {{ translation {anchor} rotation {axis} {initial} name "{endpoint_name}" children [ {endpoint_children} ] boundingObject {bounds} physics Physics {{ density -1 mass {f(mass)} }} }}
    }}'''

def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    b=cfg["base"]
    yaw=cfg["joints"][0]
    ylo,yhi=rad(yaw["min_deg"]),rad(yaw["max_deg"])
    post=b["post_height_m"]
    base_angle = f(rad(cfg["rest_deg"][0]))
    trim = part(f"Cylinder {{ radius {f(b['radius_m']*.95)} height 0.004 }}", BRASS,
                (0,.005,0), .64, rotation="1 0 0 1.570796")
    base_profile = [(h*b["height_m"], r*b["radius_m"]) for h, r in
                    [(0,.02),(0,.91),(.12,.98),(.30,1),(.56,.96),(.82,.78),(1,.39),(1,.01)]]
    foot = part(lathe(base_profile), INK, (0,0,0), .32, rotation="0 0 1 1.570796")
    world=f'''#VRML_SIM R2025a utf8
WorldInfo {{ basicTimeStep {int(cfg['robot']['timestep_ms'])} gravity 9.81 }}
Viewpoint {{ orientation -0.155 0.155 0.976 1.596 position 0.285 -1.23 0.58 fieldOfView 0.76 near 0.01 }}
Background {{ skyColor [ 0.79 0.80 0.75 ] }}
DirectionalLight {{ direction -0.45 0.5 -1 intensity 1.5 ambientIntensity 0.75 castShadows TRUE }}
Solid {{ name "ground" translation 0 0 -0.005 children [ Shape {{ appearance PBRAppearance {{ baseColor 0.68 0.65 0.58 roughness 0.8 }} geometry Box {{ size 1.5 1.5 0.01 }} }} ] boundingObject Box {{ size 1.5 1.5 0.01 }} }}
{desk_scene(part)}
Robot {{ supervisor TRUE rotation 1 0 0 1.57079632679 selfCollision TRUE name "LampReplica" controller "lamp_controller" children [
  {foot}
  {trim}
  HingeJoint {{ jointParameters HingeJointParameters {{ position {base_angle} anchor 0 {f(b['height_m'])} 0 axis 0 1 0 minStop {f(ylo)} maxStop {f(yhi)} }}
    {motor_device(yaw)}
    endPoint Solid {{ translation 0 {f(b["height_m"])} 0 rotation 0 1 0 {base_angle} name "yaw_carrier" children [ Pose {{ rotation 1 0 0 1.57079632679 translation 0 {f(post/2)} 0 children [ Shape {{ appearance PBRAppearance {{ baseColor {INK} roughness 0.35 }} geometry Cylinder {{ radius 0.025 height {f(post)} }} }} ] }} {pitch_joint(1,cfg)} ] boundingObject Group {{ children [ Pose {{ rotation 1 0 0 1.57079632679 translation 0 {f(post/2)} 0 children [ Cylinder {{ radius 0.025 height {f(post)} }} ] }} ] }} physics Physics {{ density -1 mass 0.20 }} }}
  }}
] boundingObject Pose {{ rotation 1 0 0 1.57079632679 translation 0 {f(b["height_m"]/2)} 0 children [ Cylinder {{ radius {f(b["radius_m"])} height {f(b["height_m"])} }} ] }} }}
'''
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(world,encoding="utf-8")
    print(f"Generated: {OUT}")
    print("5 DOF: base yaw, shoulder, elbow, wrist, head tilt")
    print("All geometric and mass values are initial assumptions; replace them with measured CAD/BOM values.")

if __name__=="__main__":
    main()

