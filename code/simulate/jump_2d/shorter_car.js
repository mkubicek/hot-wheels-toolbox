/* A later check: does the limit speed change if the car is as short as in the close-up photos?
 *
 *     node code/simulate/jump_2d/shorter_car.js [processors]
 *
 * All simulations use a car that is 69.8 mm long (code/measure/car). The close-up photos, from which the 3D model of the
 * car was drawn later, say about 68.5 mm: 0.5 mm less in front of the front axle and 0.8 mm less behind the rear axle.
 *
 * Input    chosen_sets.json of step 2
 * Output   a table on the screen: limit speeds at jump 3 of track A
 * Time     about 15 s of computing time, divided by the number of processors (default 2)
 */
"use strict";
const { inWorkers, readResult } = require("./workers.js");
const { speedRow, limitOf, safeFrom } = require("./limit_speed.js");

const SPEEDS = speedRow(640, 1060, 6);
const CARS = {
  "as it is": (set) => set,
  shortened: (set) => ({ ...set, length: set.length - 1.3, front_overhang: set.front_overhang - 0.5 }),
  "sizes of the photos": (set) => ({ ...set, length: 68.5, front_overhang: 11.6, wheelbase: 44, roof_height: 21.2 }),
};

const part = ({ set }) => Object.values(CARS).map((car) => limitOf(car(set), {}, SPEEDS, safeFrom));

inWorkers(__filename, readResult("chosen_sets.json"), part, (sets, seconds) => {
  const middle = (list) => {
    const sorted = list.slice().sort((x, y) => x - y);
    return (sorted[(list.length - 1) >> 1] + sorted[list.length >> 1]) / 2;
  };
  Object.keys(CARS).forEach((name, i) => {
    const change = sets.map((s) => s[i] - s[0]);
    const range = `${Math.min(...change)} to ${Math.max(...change)}`;
    console.log(`${name.padEnd(22)} limit ${middle(sets.map((s) => s[i]))} mm/s, change ${middle(change)} (${range})`);
  });
  console.log(`${sets.length} sets in ${seconds} s`);
});
