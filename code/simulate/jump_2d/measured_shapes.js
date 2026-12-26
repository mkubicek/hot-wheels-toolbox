/* Step 4 of the 2D study: limit speeds with the measured side views of jump 3 of both tracks, for the 14 chosen sets.
 *
 *     node code/simulate/jump_2d/measured_shapes.js [processors]
 *
 * The simple track of the other steps has straight pieces. Here ramp and road follow the 3D models. So this answers:
 * does the measured difference in shape explain why A is harder? (No: both limits are nearly the same.)
 *
 * Input    jump_3_side_view.json (measured), chosen_sets.json of step 2
 * Output   out/simulate/measured_shapes.json: limit speeds in mm/s, one row per set, and a short table
 * Time     about 25 s of computing time, divided by the number of processors (default 2)
 */
"use strict";
const { inWorkers, readResult, writeResult } = require("./workers.js");
const { speedRow, passes } = require("./limit_speed.js");
const { makeCar, makeTrack, makeContact } = require("./track_and_car.js");
const { tracks } = require("./jump_3_side_view.json");

/** Side view with the ramp of one track and the landing shape of another. Gap and drop belong to the ramp's track. */
function measuredTrack(rampTrack, roadTrack) {
  const [a, b] = [tracks[rampTrack], tracks[roadTrack]];
  // ramp: every fourth point (20 mm), made longer at the back, and the measured edge rounded by 0.3 mm
  const edgeHeight = a.ramp.at(-1)[1];
  const ramp = a.ramp.filter((_, i) => i % 4 === 0).slice(0, -1);
  const slopeBack = (ramp[0][1] - ramp[1][1]) / (ramp[1][0] - ramp[0][0]);
  ramp.unshift([-160, ramp[0][1] + slopeBack * 80]);
  const last = ramp.at(-1);
  const slopeEdge = (last[1] - edgeHeight) / -last[0];
  ramp.push([-0.5, edgeHeight + slopeEdge * 0.5], [-0.15, edgeHeight - 0.08], [0, edgeHeight - 0.28]);
  // road: every third point, shifted to gap and drop of the ramp's track, made longer at the end
  const shiftX = a.gap - b.road[0][0];
  const shiftY = edgeHeight - a.drop - b.road[0][1];
  const road = b.road
    .filter((_, i) => i % 3 === 0 || i === b.road.length - 1)
    .map(([x, y]) => [x + shiftX, y + shiftY]);
  const [endX, endY] = road.at(-1);
  road.push([endX + 60, endY - 0.6], [endX + 300, endY - 6]);
  // the plastic is 1.75 mm (ramp) and 1.2 mm (road) thick
  return { ramp, rampThickness: 1.75, road, roadThickness: 1.2, floor: 150, extra: [] };
}

const CASES = {
  "A measured": () => measuredTrack("A", "A"),
  "B measured": () => measuredTrack("B", "B"),
  "A with the landing shape of B": () => measuredTrack("A", "B"),
  "A simple": (set) => makeTrack(set),
  "B simple": (set) => makeTrack({ ...set, gap: set.gap + set.gap_b_minus_a, drop: set.drop + set.drop_b_minus_a }),
};

/** The speed from which on every jump gets past, tried every 5 mm/s. Some sets also let slower cars scrape over the
 * edge on their belly. No car did that on film, so it does not count here. */
function preciseLimit(set, track) {
  const speeds = speedRow(760, 1040, 5);
  const passed = passes(speeds, track, makeCar(set), makeContact(set));
  return speeds[passed.lastIndexOf(0)] + 2.5;
}

const part = ({ set }) => Object.values(CASES).map((track) => preciseLimit(set, track(set)));

inWorkers(__filename, readResult("chosen_sets.json"), part, (sets, seconds) => {
  writeResult("measured_shapes.json", { cases: Object.keys(CASES), "limits[set][case]": sets });
  const middle = (list) => {
    const sorted = list.slice().sort((x, y) => x - y);
    return (sorted[(list.length - 1) >> 1] + sorted[list.length >> 1]) / 2;
  };
  Object.keys(CASES).forEach((name, i) => {
    const limits = sets.map((s) => s[i]);
    const change = middle(sets.map((s) => s[i] - s[0]));
    const range = `${Math.min(...limits)} to ${Math.max(...limits)}`;
    console.log(`${name.padEnd(30)} limit ${middle(limits)} mm/s (${range}), against A measured: ${change}`);
  });
  console.log(`${sets.length} sets in ${seconds} s`);
});
