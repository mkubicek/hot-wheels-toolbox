/* Track, car and contact from a set of numbers, and one jump up to its result. Not a program, the others load it.
 *
 * Input    a set of numbers as in search_ranges.json (mm, g, s; meaning of the names: see README.md)
 * Output   makeCar(), makeTrack(), makeContact() for the engine; jump(): "past", "stuck" or "fell"
 */
"use strict";
const { simulate } = require("./engine.js");

const EDGE_HEIGHT = 265; // road surface of the upper ramp just before its rounded edge
const FAST_ENOUGH = 250; // mm/s. A slower car on the lower road counts as stuck

/** Outline of the car seen from the side. x from the rear axle, y from the ground, counter-clockwise from the tail */
function makeCar(set) {
  const wheelbase = set.wheelbase;
  const nose = wheelbase + set.front_overhang;
  const tail = -(set.length - wheelbase - set.front_overhang);
  const roof = set.roof_height || 20;
  const outline = [
    [tail, set.tail_height || 6],
    [tail + 6, set.belly_height],
    [nose - (set.nose_length || 9), set.belly_height],
    [nose, set.nose_height],
    [nose, set.nose_height + 4],
    [wheelbase + 1, set.nose_height + 8],
    [wheelbase * 0.66, roof],
    [wheelbase * 0.1, roof],
    [tail, 14],
  ];
  const mass = 35; // g, a guess. It cancels out almost everywhere
  return {
    mass,
    inertia: mass * set.gyration_radius ** 2,
    wheelbase,
    comX: set.com_x !== undefined ? set.com_x : set.com_share * wheelbase, // centre of mass before the rear axle
    comHeight: set.com_height,
    wheelRadius: set.wheel_radius,
    outline,
  };
}

/** Side view of jump 3. strip: a strip 0.8 mm thick lies on the lower road and sticks out into the gap by so many mm */
function makeTrack(set, { strip = 0 } = {}) {
  const e = EDGE_HEIGHT;
  const r = set.edge_rounding || 0;
  const slope = 0.02; // the ramp falls by 0.02 mm per mm towards its edge
  const up = (distance) => e + slope * distance;
  const start = [-160, up(160)];
  const edge = [
    [-r, up(r)],
    [-r * 0.4, up(r * 0.4) - r * 0.16],
    [0, e - r * 0.55],
  ];
  const ramp = r > 0.05 ? [start, ...edge] : [start, [0, e]];
  // the lower road falls by 0.01 mm per mm, behind 200 mm by 0.05
  const [gap, y] = [set.gap, e - set.drop];
  const road = [
    [gap, y],
    [gap + 200, y - 0.01 * 200],
    [gap + 420, y - 0.01 * 200 - 0.05 * 220],
  ];
  const extra = [];
  if (strip) {
    const thickness = 0.8;
    const [front, back] = [gap - strip, gap + 60];
    const roadAtBack = y - 0.01 * 60;
    const corners = [
      [front, y],
      [back, roadAtBack],
      [back, roadAtBack + 0.06],
      [back - 6, y - 0.01 * (60 - 6) + thickness],
      [front, y + thickness],
    ];
    extra.push({ name: "strip", corners });
  }
  return { ramp, rampThickness: 3, road, roadThickness: 3, floor: 150, extra };
}

/** leanDegrees: the whole track leans in the direction of jump 3 */
function makeContact(set, leanDegrees = 0) {
  return {
    stiffness: 6e8, // g/s²; the car sinks in by about 0.1 mm at a hard landing
    damping: set.damping, // damping ratio of the contact: 0.1 bounces a lot, 0.7 hardly
    friction: set.body_friction,
    rolling: set.rolling_resistance,
    lean: (leanDegrees * Math.PI) / 180,
  };
}

/** One jump until the car rolls calmly, has fallen, or 0.42 s are over */
function jump(speed, track, car, contact, options = {}) {
  const run = simulate(speed, track, car, contact, {
    duration: 0.42,
    timeStep: 4e-5,
    sampleEvery: 1 / 600,
    stopWhenCalm: true,
    ...options,
  });
  const turn = 2 * Math.PI;
  const pitch = ((((run.end.pitch + Math.PI) % turn) + turn) % turn) - Math.PI; // between -180 and 180 degrees
  let result = "stuck";
  if (run.fell || Math.abs(pitch) > 0.6)
    result = "fell"; // through the gap, or on its nose, tail or roof
  else if (run.end.vx > FAST_ENOUGH) result = "past";
  return { result, speedAfter: result === "fell" ? 0 : run.end.vx, run };
}

module.exports = { makeCar, makeTrack, makeContact, jump, simulate };
