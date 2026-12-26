/* The written test case (../test_case.md) in this engine: how the result depends on the speed, for 21 variants.
 *
 *     node code/simulate/jump_2d/test_case.js
 *
 * Input    nothing
 * Output   one row per variant: a letter for every speed from 600 to 1200 mm/s, every 10 mm/s
 *          (+ got past, s stuck, . fell), and the speed that separates failing from passing with the fewest wrong
 *          letters. The other two engines answer the same question: ../jump_2d_check/ and ../jump_3d/
 * Time     about 6 s
 */
"use strict";
const { jump, makeCar, makeTrack, makeContact } = require("./track_and_car.js");
const { limitSpeed, speedRow } = require("./limit_speed.js");

const BASE = {
  length: 72,
  wheelbase: 43.5,
  front_overhang: 15.5,
  belly_height: 3.2,
  nose_height: 5.7,
  com_x: 22,
  com_height: 8.4,
  wheel_radius: 5.4,
  gyration_radius: 19.6,
  damping: 0.28, // a rebound of about 0.4 of the speed
  body_friction: 0.35,
  rolling_resistance: 0.03,
  gap: 60,
  drop: 31.7,
  edge_rounding: 1.5,
};
const VARIANTS = {
  baseline: {},
  "strip 5": { strip: 5 },
  "strip 8": { strip: 8 },
  "strip 10": { strip: 10 },
  "strip 12": { strip: 12 },
  "strip 15": { strip: 15 },
  "strip 20": { strip: 20 },
  "gap 57": { gap: 57 },
  "gap 63": { gap: 63 },
  "road 2.5 higher": { drop: 29.2 },
  "road 2.5 lower": { drop: 34.2 },
  "sharp edge": { edge_rounding: 0 },
  "friction 0.15": { body_friction: 0.15 },
  "friction 0.5": { body_friction: 0.5 },
  "bounce 0.2": { damping: 0.456 },
  "bounce 0.6": { damping: 0.16 },
  "centre of mass 3 back": { com_x: 19 },
  "centre of mass 3 forward": { com_x: 25 },
  "wheelbase 41": { wheelbase: 41, com_x: 20.5, front_overhang: 16.7 },
  "wheelbase 46": { wheelbase: 46, com_x: 23, front_overhang: 14.2 },
  "upper ramp 5 longer": { gap: 55 },
};
const LETTER = { past: "+", stuck: "s", fell: "." };
const SPEEDS = speedRow(600, 1200, 10);

for (const [name, { strip, ...change }] of Object.entries(VARIANTS)) {
  const set = { ...BASE, ...change };
  const [track, car, contact] = [makeTrack(set, { strip }), makeCar(set), makeContact(set)];
  const letters = SPEEDS.map((v) => LETTER[jump(v, track, car, contact).result]);
  const limit = limitSpeed(
    letters.map((l) => (l === "+" ? 1 : 0)),
    SPEEDS,
  );
  console.log(name.padEnd(25), letters.join(""), limit);
}

// one jump at 1000 mm/s in numbers, for a comparison with the films
const speed = 1000;
const car = makeCar(BASE);
const { run, speedAfter } = jump(speed, makeTrack(BASE), car, makeContact(BASE), { sampleEvery: 1 / 1200 });
const [time, place, , pitch] = Object.entries(run.touches)
  .filter(([name]) => name.endsWith("road") && !name.startsWith("rear"))
  .map(([, touch]) => touch)
  .sort((a, b) => a[0] - b[0])[0];
const nosePassesEdge = -(BASE.front_overhang - 12) / speed; // s; the front axle starts 12 mm before the edge
const degrees = 180 / Math.PI;
const largest = Math.max(...run.samples.map((s) => s[3])) * degrees;
const later = 1000 * (time - nosePassesEdge); // ms
console.log(
  `At ${speed} mm/s the car first touches the lower road ${later.toFixed(0)} ms after its nose ` +
    `passed the edge, at x = ${place.toFixed(0)} mm, ${(pitch * degrees).toFixed(0)} degrees nose down ` +
    `(at most ${largest.toFixed(0)}). After the landing it does ${speedAfter.toFixed(0)} mm/s.`,
);
