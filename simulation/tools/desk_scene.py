"""Desk props in metres. +X points toward the owner's end of the desk."""
from math import cos, sin, radians


def desk_scene(part):
    yaw = radians(-16)
    def at(distance):
        return (distance*cos(yaw), distance*sin(yaw))
    start_x,start_y = at(.435)
    goal_x,goal_y = .555, -.127
    red = "0.73 0.095 0.045"
    cream = "0.92 0.79 0.53"
    tire = "0.052 0.060 0.063"
    body = [part("Box { size 0.098 0.063 0.036 }",red,(0,0,.001)),
            part("Box { size 0.048 0.057 0.026 }",cream,(-.008,0,.030)),
            part("Box { size 0.100 0.056 0.006 }",cream,(0,0,-.012))]
    for x in (-.032,.032):
        for side in (-1,1):
            body.append(part("Cylinder { radius 0.015 height 0.009 }",tire,(x,side*.033,-.014),rotation="1 0 0 1.570796"))
            body.append(part("Cylinder { radius 0.006 height 0.010 }",cream,(x,side*.033,-.014),rotation="1 0 0 1.570796"))
    # The wheels slide on a single low, flat collider. The lamp must physically contact it.
    car = f"""DEF DESK_TOY Solid {{ name "red wooden toy car" model "toy_car" recognitionColors [ .73 .095 .045 ] translation {start_x} {start_y} .03
        rotation 0 0 1 {yaw} contactMaterial "wooden toy" children [ {' '.join(body)} ]
        boundingObject Pose {{ translation 0 0 -.001 children [ Box {{ size .098 .072 .056 }} ] }}
        physics Physics {{ density -1 mass .065 damping Damping {{ linear .25 angular .55 }} }} }}"""
    props = []
    # An unraised outline marks the owner's handoff area without catching the wheels.
    for offset in (-.057,.057):
        props.append(part("Box { size .004 .108 .0008 }","0.18 0.39 0.35",(offset,0,.0004)))
    for offset in (-.054,.054):
        props.append(part("Box { size .118 .004 .0008 }","0.18 0.39 0.35",(0,offset,.0004)))
    zone = f"DEF OWNER_AREA Pose {{ translation {goal_x} {goal_y} 0 rotation 0 0 1 {yaw} children [ {' '.join(props)} ] }}"
    notebook = part("Box { size .15 .095 .009 }","0.16 0.33 0.32",(.58,.08,.005))
    leaves = part("Box { size .145 .09 .008 }","0.92 0.85 0.69",(0,0,.013))
    cover = part("Box { size .15 .095 .003 }","0.30 0.48 0.44",(0,0,.018))
    pencil = part("Cylinder { radius .003 height .12 }","0.82 0.47 0.13",(0,-.001,.023),rotation="0 1 0 1.570796")
    book = f"""Solid {{ name "desk notebook" translation .58 .08 0 model "notebook" recognitionColors [ .30 .48 .44 ]
        children [ {notebook} {leaves} {cover} {pencil} ]
        boundingObject Pose {{ translation 0 0 .01 children [ Box {{ size .15 .095 .020 }} ] }} }}"""
    return '\n'.join([car,zone,book])
