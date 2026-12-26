/* Step 1 of the 2D study: 640 random sets of car, contact and track numbers, and the limit speed of each set.
 *
 *     node code/simulate/jump_2d/random_sets.js [processors]
 *
 * Most numbers of the car and of the contact were never measured well. So each set draws them from the range in
 * search_ranges.json. For every set the car is sent over jump 3 of track A and of track B at 29 speeds from 720 to
 * 1140 mm/s, and the speed is noted that separates failing from passing.
 *
 * Input    search_ranges.json
 * Output   out/simulate/random_sets.json: names of the numbers, one row of numbers per set, limits on A and B (mm/s),
 *          and for every speed 1 = got past, 0 = failed
 * Time     about 2 minutes of computing time, divided by the number of processors (default 2)
 * Needs    Node.js 18 or newer, no packages
 */
"use strict";
const { inWorkers, writeResult } = require("./workers.js");
const { randomNumbers, randomSet, speedRow, limitSpeed, passes } = require("./limit_speed.js");
const { makeCar, makeTrack, makeContact } = require("./track_and_car.js");
const { ranges, speeds } = require("./search_ranges.json");

const SETS_PER_PART = 160;
// The search ran in four parts with their own random seeds. choose_sets.py draws from the list, so the order of the
// parts matters. This is the order in which they were finished in the original run.
const SEEDS = [21001, 21002, 21000, 21003];

function part(seed) {
  const random = randomNumbers(seed);
  const row = speedRow(speeds.from, speeds.to, speeds.step);
  const sets = [];
  for (let i = 0; i < SETS_PER_PART; i++) {
    const set = randomSet(ranges, random);
    const trackB = { ...set, gap: set.gap + set.gap_b_minus_a, drop: set.drop + set.drop_b_minus_a };
    const [car, contact] = [makeCar(set), makeContact(set)];
    const passedA = passes(row, makeTrack(set), car, contact);
    const passedB = passes(row, makeTrack(trackB), car, contact);
    sets.push({ set, a: limitSpeed(passedA, row), b: limitSpeed(passedB, row), passedA, passedB });
  }
  return sets;
}

inWorkers(__filename, SEEDS, part, (parts, seconds) => {
  const all = parts.flat();
  const names = Object.keys(ranges);
  writeResult("random_sets.json", {
    names,
    sets: all.map((s) => names.map((name) => s.set[name])),
    limit_a: all.map((s) => s.a),
    limit_b: all.map((s) => s.b),
    passed_a: all.map((s) => s.passedA.join("")),
    passed_b: all.map((s) => s.passedB.join("")),
  });
  const share = (list, p) => list.slice().sort((x, y) => x - y)[Math.round(p * (list.length - 1))];
  for (const [track, key] of [
    ["A", "a"],
    ["B", "b"],
  ]) {
    const limits = all.map((s) => s[key]);
    const [low, middle, high] = [0.05, 0.5, 0.95].map((p) => share(limits, p));
    console.log(`track ${track}: median limit ${middle} mm/s, 90% of the sets ${low} to ${high}`);
  }
  console.log(`${all.length} sets in ${seconds} s`);
});
