"""A rough side view model of a jump. Not a script, rough_ideas.py uses it. Only for ranking ideas.

This is not the simulation behind the results. It was the first one: quick to write, with stiff damped springs as
contacts. The deck edges touch the belly of the car, but not its nose or tail. Its speeds are not to be trusted.

Units: mm, g, s. x along the ramp, y up. Pitch > 0 = nose down.
"""

import math

GRAVITY = 9810.0
TIME_STEP = 2e-5  # s
PICTURE = 1 / 1200  # s between two stored states
CONTACT_TIME = 0.0022  # s, how long one bounce lasts
SMALL_SLIP = 8.0  # mm/s; below this sliding speed friction grows from zero to its full value

CAR = dict(
    length=73.0,
    wheelbase=46.7,
    front_overhang=14.2,
    rear_overhang=12.1,
    wheel_radius=6.4,
    com_share=0.52,  # centre of mass: distance from the front axle / wheelbase
    com_height=10.0,
    belly_height=3.0,
    nose_height=4.0,
    tail_height=5.0,
    gyration_squared=None,  # moment of inertia / mass; None = a plate as long as the car
)
TRACK = dict(
    ramp_end=-2.8,  # the road stops 2.8 mm before the edge of the ramp piece
    ramp_height=265.2,
    landing_start=60.0,
    landing_height=234.0,
    landing_slope=0.0,
    kick=0.0,  # wedge on the ramp: height at the edge
    kick_length=20.0,
    ramp_lip=0.0,  # plate that makes the ramp longer
    ramp_lip_rise=0.0,
    landing_lip=0.0,  # plate that makes the landing longer, towards the ramp
    friction=0.40,  # body on road
    bounce=0.20,
    tilt=0.0,  # degrees, the whole picture leans forward
)


def decks(t):
    """the road before and behind the gap as lists of points from left to right"""
    end = t["ramp_end"]
    ramp = [(-200.0, t["ramp_height"])]
    if t["kick"]:
        ramp.append((end - t["kick_length"], t["ramp_height"]))
    ramp.append((end, t["ramp_height"] + t["kick"]))
    if t["ramp_lip"]:
        ramp.append((end + t["ramp_lip"], t["ramp_height"] + t["kick"] + t["ramp_lip_rise"]))
    start = t["landing_start"]
    landing = [(start - t["landing_lip"], t["landing_height"])] if t["landing_lip"] else []
    landing.append((start, t["landing_height"]))
    landing.append((500.0, t["landing_height"] - (500.0 - start) * t["landing_slope"]))
    return ramp, landing


def nearest_on(line, x, y):
    """vector from the nearest point of a line to (x, y), and its length"""
    best = None
    for (x1, y1), (x2, y2) in zip(line[:-1], line[1:]):
        dx, dy = x2 - x1, y2 - y1
        u = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
        u = min(max(u, 0.0), 1.0)
        ex, ey = x - (x1 + u * dx), y - (y1 + u * dy)
        distance = math.hypot(ex, ey)
        if best is None or distance < best[0]:
            best = distance, ex, ey
    return best


class Forces:
    """sum of the contact forces on the car, per unit of its mass"""

    def __init__(self, state, stiffness, damping, friction):
        self.x, self.y, _, self.vx, self.vy, self.turning = state
        self.stiffness, self.damping, self.friction = stiffness, damping, friction
        self.fx = self.fy = self.torque = 0.0

    def add(self, px, py, nx, ny, depth, rubs, share=1.0):
        """contact at (px, py) with the direction (nx, ny) towards the car. True if it pushes.
        share: part of the depth that counts, because depth is measured upright and not along the direction"""
        rx, ry = px - self.x, py - self.y
        vx, vy = self.vx + self.turning * ry, self.vy - self.turning * rx
        push = self.stiffness * depth * share - self.damping * (vx * nx + vy * ny)
        if push <= 0:
            return False
        fx, fy = push * nx, push * ny
        if rubs:
            slip = vx * ny - vy * nx
            rub = -self.friction * push * max(-1, min(1, slip / SMALL_SLIP))
            fx, fy = fx + rub * ny, fy - rub * nx
        self.fx += fx
        self.fy += fy
        self.torque += -(rx * fy - ry * fx)
        return True


def simulate(speed, car=None, track=None, longest=0.40):
    """one jump. speed in m/s. Returns the states [time, x, y, pitch, speed_x, rear_axle_x, rear_axle_y], the time of
    the first touch of each part with the landing, and whether the car fell or turned over"""
    c, t = CAR | (car or {}), TRACK | (track or {})
    front, height = c["wheelbase"] * c["com_share"], c["com_height"]
    back, radius = c["wheelbase"] - front, c["wheel_radius"]
    gyration_squared = c["gyration_squared"] or c["length"] ** 2 / 12 * 0.95
    # everything on the car is given from its centre of mass
    wheels = [(front, radius - height), (-back, radius - height)]
    belly = c["belly_height"] - height
    body = [
        (front + c["front_overhang"], c["nose_height"] - height),
        (front + c["front_overhang"] * 0.45, belly),
        (-back - c["rear_overhang"] * 0.4, belly),
        (-back - c["rear_overhang"], c["tail_height"] - height),
    ]
    ramp, landing = decks(t)
    # spring and damper for the wanted bounce
    stiffness = (math.pi / CONTACT_TIME) ** 2
    log_bounce = math.log(t["bounce"])
    damping = 2 * -log_bounce / math.sqrt(math.pi**2 + log_bounce**2) * math.sqrt(stiffness)
    tilt = math.radians(t["tilt"])
    gravity_x, gravity_y = GRAVITY * math.sin(tilt), GRAVITY * math.cos(tilt)

    x = t["ramp_end"] - front - (t["kick_length"] + 12.0 if t["kick"] else 12.0)
    y, pitch = t["ramp_height"] + height, 0.0
    vx, vy, turning = speed * 1000.0, 0.0, 0.0
    states, touched, lost = [], {}, False
    every = int(PICTURE / TIME_STEP + 0.5)
    for i in range(int(longest / TIME_STEP)):
        time = i * TIME_STEP
        s, q = math.sin(pitch), math.cos(pitch)

        def place(px, py):
            return x + px * q + py * s, y - px * s + py * q

        force = Forces((x, y, pitch, vx, vy, turning), stiffness, damping, t["friction"])
        # wheels: a circle against the road and its corners. They turn freely, so no friction
        for name, wheel in zip(("front wheel", "rear wheel"), wheels):
            px, py = place(*wheel)
            for deck in (ramp, landing):
                if px + radius < deck[0][0] or px - radius > deck[-1][0]:
                    continue
                distance, ex, ey = nearest_on(deck, px, py)
                if 1e-6 < distance < radius:
                    nx, ny = ex / distance, ey / distance
                    pushes = force.add(px - nx * radius, py - ny * radius, nx, ny, radius - distance, rubs=False)
                    if pushes and deck is landing:
                        touched.setdefault(name, time)
        # corners of the body on the road
        for px, py in [place(*corner) for corner in body]:
            for deck in (ramp, landing):
                if not deck[0][0] <= px <= deck[-1][0]:
                    continue
                for (x1, y1), (x2, y2) in zip(deck[:-1], deck[1:]):
                    if x1 <= px <= x2:
                        depth = y1 + (y2 - y1) * (px - x1) / (x2 - x1) - py
                        if 0 < depth < 12:
                            length = math.hypot(x2 - x1, y2 - y1)
                            nx, ny = -(y2 - y1) / length, (x2 - x1) / length
                            if force.add(px, py, nx, ny, depth, rubs=True, share=ny) and deck is landing:
                                touched.setdefault("body", time)
                        break
        # the two edges of the gap against the underside of the car
        for edge_x, edge_y in (ramp[-1], landing[0]):
            rx, ry = edge_x - x, edge_y - y
            bx, by = rx * q - ry * s, rx * s + ry * q  # seen from the car
            for (x1, y1), (x2, y2) in zip(body[:-1], body[1:]):
                if min(x1, x2) <= bx <= max(x1, x2):
                    depth = by - (y1 + (y2 - y1) * (bx - x1) / (x2 - x1))
                    if 0 < depth < 9:
                        length = math.hypot(x2 - x1, y2 - y1)
                        side = 1 if (y2 - y1) * (x2 - x1) < 0 else -1
                        nxb, nyb = abs(y2 - y1) * side / length, abs(x2 - x1) / length
                        nx, ny = nxb * q + nyb * s, -nxb * s + nyb * q
                        force.add(edge_x, edge_y, nx, ny, depth, rubs=True, share=nyb)
                    break
        vx += (force.fx + gravity_x) * TIME_STEP
        vy += (force.fy - gravity_y) * TIME_STEP
        turning += force.torque / gyration_squared * TIME_STEP
        x += vx * TIME_STEP
        y += vy * TIME_STEP
        pitch += turning * TIME_STEP
        if i % every == 0:
            states.append((time, x, y, pitch, vx, *place(-back, radius - height)))
        if y < t["landing_height"] - 40 or abs(pitch) > 2.6:
            lost = True
            break
    return states, touched, lost


def summary(speed, car=None, track=None, longest=0.40):
    """margin: how far behind the landing edge the rear axle comes down, mm (None = never); end_speed in m/s; pitch at
    the first touch of the landing, degrees nose down; lost: the car fell or turned over"""
    states, touched, lost = simulate(speed, car, track, longest)
    c, t = CAR | (car or {}), TRACK | (track or {})
    start, slope = t["landing_start"], t["landing_slope"]  # behind the edge the road can fall
    down = t["landing_height"] + c["wheel_radius"] * math.hypot(1, slope) + 0.5
    rear = next((s[5] for s in states if s[5] > 10 and s[6] <= down - max(s[5] - start, 0) * slope), None)
    first = min(touched.values()) if touched else None
    pitch = None if first is None else math.degrees(min(states, key=lambda s: abs(s[0] - first))[3])
    edge = t["landing_start"] - t["landing_lip"]
    return dict(
        margin=None if rear is None else round(rear, 1) - edge,
        end_speed=round(states[-1][4] / 1000, 2),
        pitch=None if pitch is None else round(pitch),
        lost=lost,
    )
