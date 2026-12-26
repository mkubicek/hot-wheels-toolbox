/* Jump 3 in the plane: a stiff car body with two free wheels against solid track parts. Own small physics engine.
 * Not a program, the others load it.
 *
 * Units: mm, g, s. x runs in driving direction, 0 = edge of the upper ramp. y is height. pitch > 0 = nose down.
 *
 * Every contact is a stiff damped spring that can only push, with friction along the surface. All contacts of a time
 * step are added up, then speed and place move on by one step (semi-implicit Euler). The usual step is 0.04 ms
 * (track_and_car.js); check_engine.js compares it with smaller steps and the engine with exact formulas.
 *
 * Input    speed (mm/s), track and car from track_and_car.js, contact {stiffness, damping, friction, rolling, lean}
 * Output   {samples, touches, fell, end, largestPitch}, see the end of simulate()
 */
"use strict";
const GRAVITY = 9810;
const STICK_SPEED = 8; // mm/s; below this sliding speed friction fades out, so that a car can come to rest

/** The road surfaces as convex pieces, plus extra parts such as a strip. Corners run counter-clockwise. */
function trackPieces(track) {
  const pieces = [];
  const addRoad = (name, surface, thickness) => {
    for (let i = 0; i + 1 < surface.length; i++) {
      const [a, b] = [surface[i], surface[i + 1]];
      pieces.push({ name, corners: [[a[0], a[1] - thickness], [b[0], b[1] - thickness], b, a] });
    }
  };
  addRoad("ramp", track.ramp, track.rampThickness);
  addRoad("road", track.road, track.roadThickness);
  for (const piece of track.extra || []) pieces.push(piece);
  for (const piece of pieces) {
    const xs = piece.corners.map((c) => c[0]);
    const ys = piece.corners.map((c) => c[1]);
    piece.box = { left: Math.min(...xs), right: Math.max(...xs), low: Math.min(...ys), high: Math.max(...ys) };
    piece.sides = piece.corners.map((a, i) => sideFrom(a, piece.corners[(i + 1) % piece.corners.length]));
    piece.hidden = piece.corners.map(() => false);
    piece.touch = {
      wheel: [`rear wheel on ${piece.name}`, `front wheel on ${piece.name}`],
      wheelOnEdge: [`rear wheel on edge of ${piece.name}`, `front wheel on edge of ${piece.name}`],
      body: `body on ${piece.name}`,
      bodyOnEdge: `body on edge of ${piece.name}`,
    };
  }
  // Sides between two neighbouring pieces of the same road are hidden: they must never push the car
  for (const name of ["ramp", "road"]) {
    const same = pieces.filter((piece) => piece.name === name);
    same.forEach((piece, i) => {
      if (i > 0) piece.hidden[3] = true;
      if (i < same.length - 1) piece.hidden[1] = true;
    });
  }
  return pieces;
}

/** One side of a polygon: start point, outward normal n, direction t, length */
function sideFrom(a, b) {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const length = Math.hypot(dx, dy);
  return { x: a[0], y: a[1], nx: dy / length, ny: -dx / length, tx: dx / length, ty: dy / length, length };
}

const knownTracks = new WeakMap();
function piecesOf(track) {
  if (!knownTracks.has(track)) knownTracks.set(track, trackPieces(track));
  return knownTracks.get(track);
}

/** Height of the upper ramp at x */
function rampHeight(ramp, x) {
  for (let i = 0; i + 1 < ramp.length; i++) {
    const [a, b] = [ramp[i], ramp[i + 1]];
    if (x <= b[0]) return a[1] + ((b[1] - a[1]) * (x - a[0])) / (b[0] - a[0]);
  }
  return ramp[ramp.length - 1][1];
}

/** Start pose: both wheels just rest on the ramp. A start inside the plastic would kick the car up. */
function restOnRamp(x, track, car, wheels) {
  const R = car.wheelRadius;
  let y = rampHeight(track.ramp, x) + car.comHeight;
  let pitch = 0;
  for (let round = 0; round < 40; round++) {
    const c = Math.cos(pitch);
    const s = Math.sin(pitch);
    const gaps = wheels.map((wheel) => {
      const wx = x + wheel[0] * c + wheel[1] * s;
      const wy = y - wheel[0] * s + wheel[1] * c;
      let gap = 1e9;
      for (let u = -R; u <= R; u += R / 12) {
        const place = wx + u;
        if (place > 0) continue;
        gap = Math.min(gap, wy - Math.sqrt(Math.max(R * R - u * u, 0)) - rampHeight(track.ramp, place));
      }
      return gap;
    });
    y -= (gaps[0] + gaps[1]) / 2;
    pitch += ((gaps[1] - gaps[0]) / car.wheelbase) * 0.9; // front wheel too high: nose down
  }
  return { y, pitch };
}

/**
 * One jump.
 * options: timeStep (s), duration (s), sampleEvery (s), stopWhenCalm, and for tests startX, startY, startPitch,
 * startTurning, energy
 */
function simulate(speed, track, car, contact, options = {}) {
  const dt = options.timeStep || 1e-5;
  const duration = options.duration || 0.45;
  const pieces = piecesOf(track);
  const { mass, inertia } = car;
  const R = car.wheelRadius;
  const stiffness = contact.stiffness;

  // frame of the car: origin = centre of mass, X forward, Y up
  const axleY = -(car.comHeight - R);
  const wheels = [
    [-car.comX, axleY], // rear
    [car.wheelbase - car.comX, axleY], // front
  ];
  const body = car.outline.map((p) => [p[0] - car.comX, p[1] - car.comHeight]);
  const bodySides = body.map((p, i) => sideFrom(p, body[(i + 1) % body.length]));
  // no part of the car is further from the centre of mass than this
  const reach =
    Math.max(...body.map((p) => Math.hypot(p[0], p[1])), ...wheels.map((p) => Math.hypot(p[0], p[1]) + R)) + 0.5;

  // start: front axle 12 mm before the edge
  let x = options.startX !== undefined ? options.startX : -(car.wheelbase - car.comX) - 12;
  let y, pitch;
  if (options.startY !== undefined) [y, pitch] = [options.startY, options.startPitch];
  else ({ y, pitch } = restOnRamp(x, track, car, wheels));
  let vx = speed * Math.cos(pitch);
  let vy = -speed * Math.sin(pitch);
  let turning = options.startTurning || 0; // rad/s, > 0 = nose goes down

  const lean = contact.lean || 0; // rad; the whole track leans in the direction of the jump
  const gravityX = mass * GRAVITY * Math.sin(lean);
  const gravityY = -mass * GRAVITY * Math.cos(lean);
  const damping = 2 * contact.damping * Math.sqrt(stiffness * mass * 0.5);
  const samples = []; // [time, x, y, pitch, vx, vy, turning, energy in the contact springs]
  const touches = {}; // first touch of every kind: name -> [time, x, y, pitch]
  const sampleSteps = Math.round((options.sampleEvery || 1 / 960) / dt);
  const steps = Math.round(duration / dt);
  let largestPitch = pitch;
  let rearWheelNearRoad = false;
  let calmChecks = 0;
  let fell = false;

  let forceX, forceY, torque, springEnergy, now; // torque > 0 lifts the nose
  /** Contact force at the point (px, py): normal (nx, ny) towards the car, depth, friction value */
  const push = (px, py, nx, ny, depth, friction, name) => {
    const rx = px - x;
    const ry = py - y;
    const ux = vx + turning * ry; // speed of this point of the car
    const uy = vy - turning * rx;
    const inwards = ux * nx + uy * ny;
    springEnergy += 0.5 * stiffness * depth * depth;
    const f = stiffness * depth - damping * inwards;
    if (f <= 0) return; // a contact cannot pull
    const tx = -ny;
    const ty = nx;
    const sliding = ux * tx + uy * ty;
    const along = -friction * f * Math.max(-1, Math.min(1, sliding / STICK_SPEED));
    const fx = f * nx + along * tx;
    const fy = f * ny + along * ty;
    forceX += fx;
    forceY += fy;
    torque += rx * fy - ry * fx;
    if (name && !(name in touches)) touches[name] = [now, px, py, pitch];
  };

  for (let step = 0; step <= steps; step++) {
    const c = Math.cos(pitch); // place in the world = (x, y) + X (c, -s) + Y (s, c)
    const s = Math.sin(pitch);
    now = step * dt;
    const sample = step % sampleSteps === 0 ? [now, x, y, pitch, vx, vy, turning, 0] : null;
    if (sample) samples.push(sample);
    if (step === steps && !options.energy) break;
    forceX = gravityX;
    forceY = gravityY;
    torque = 0;
    springEnergy = 0;

    for (const piece of pieces) {
      const { box, sides, corners, hidden, touch } = piece;
      if (x + reach < box.left || x - reach > box.right || y - reach > box.high || y + reach < box.low) continue;

      // wheels: circle against polygon
      for (let j = 0; j < 2; j++) {
        const px = x + wheels[j][0] * c + wheels[j][1] * s;
        const py = y - wheels[j][0] * s + wheels[j][1] * c;
        if (px + R < box.left || px - R > box.right || py + R < box.low || py - R > box.high) continue;
        const [distance, i] = nearestSide(sides, px, py);
        if (distance > R) continue;
        if (j === 0 && piece.name !== "ramp") rearWheelNearRoad = true;
        const side = sides[i];
        const t = (px - side.x) * side.tx + (py - side.y) * side.ty;
        if (distance <= 0) {
          // centre of the wheel inside the part
          if (!hidden[i])
            push(px - side.nx * R, py - side.ny * R, side.nx, side.ny, R - distance, contact.rolling, null);
        } else if (t >= 0 && t <= side.length) {
          if (hidden[i]) continue;
          const depth = R - distance;
          push(
            px - side.nx * distance,
            py - side.ny * distance,
            side.nx,
            side.ny,
            depth,
            contact.rolling,
            touch.wheel[j],
          );
        } else {
          // the wheel rests on a corner of the part
          const corner = t < 0 ? corners[i] : corners[(i + 1) % corners.length];
          if (t < 0 ? hidden[(i + 3) % 4] : hidden[(i + 1) % 4]) continue;
          const dx = px - corner[0];
          const dy = py - corner[1];
          const l = Math.hypot(dx, dy);
          if (l < R && l > 1e-9)
            push(corner[0], corner[1], dx / l, dy / l, R - l, contact.rolling, touch.wheelOnEdge[j]);
        }
      }

      // corners of the body inside the part
      for (let i = 0; i < body.length; i++) {
        const px = x + body[i][0] * c + body[i][1] * s;
        const py = y - body[i][0] * s + body[i][1] * c;
        if (px < box.left || px > box.right || py < box.low || py > box.high) continue;
        let best = -1e9;
        let nearest = -1;
        let inside = true;
        for (let q = 0; q < sides.length; q++) {
          const distance = (px - sides[q].x) * sides[q].nx + (py - sides[q].y) * sides[q].ny;
          if (distance > 0) inside = false;
          if (!hidden[q] && distance > best) [best, nearest] = [distance, q];
        }
        if (!inside || nearest < 0) continue;
        push(px, py, sides[nearest].nx, sides[nearest].ny, -best, contact.friction, touch.body);
      }

      // corners of the part inside the body
      for (let i = 0; i < corners.length; i++) {
        if (hidden[i] || hidden[(i + 3) % 4]) continue;
        const dx = corners[i][0] - x;
        const dy = corners[i][1] - y;
        const [distance, q] = nearestSide(bodySides, dx * c - dy * s, dx * s + dy * c);
        if (distance > 0) continue;
        const nx = -(bodySides[q].nx * c + bodySides[q].ny * s);
        const ny = -(-bodySides[q].nx * s + bodySides[q].ny * c);
        push(corners[i][0], corners[i][1], nx, ny, -distance, contact.friction, touch.bodyOnEdge);
      }
    }

    if (sample) sample[7] = springEnergy;
    if (step === steps) break;
    vx += (forceX / mass) * dt;
    vy += (forceY / mass) * dt;
    turning -= (torque / inertia) * dt;
    x += vx * dt;
    y += vy * dt;
    pitch += turning * dt;
    if (pitch > largestPitch) largestPitch = pitch;
    if (options.stopWhenCalm && step % 25 === 0) {
      const edge = track.road[0][0];
      const calm =
        x > edge && Math.abs(turning) < 0.6 && Math.abs(pitch) < 0.12 && Math.abs(vy) < 25 && rearWheelNearRoad;
      calmChecks = calm ? calmChecks + 1 : 0;
      if (calmChecks * 25 * dt > 0.02 && x - car.comX > edge + 2) break; // calm for 20 ms, rear axle behind the edge
    }
    if (y < track.floor) {
      fell = true;
      break;
    }
  }
  return { samples, touches, fell, largestPitch, end: { x, y, pitch, vx, vy, turning } };
}

/** The side with the largest distance to a point (> 0 = outside) and its number: the nearest side of a convex shape */
function nearestSide(sides, px, py) {
  let best = -1e9;
  let nearest = -1;
  for (let i = 0; i < sides.length; i++) {
    const distance = (px - sides[i].x) * sides[i].nx + (py - sides[i].y) * sides[i].ny;
    if (distance > best) {
      best = distance;
      nearest = i;
    }
  }
  return [best, nearest];
}

module.exports = { simulate, GRAVITY };
