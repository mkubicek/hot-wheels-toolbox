/* Tools of the search: repeatable random numbers, random sets, facts of one jump, limit speed. Not a program. */
"use strict";
const { jump, makeCar, makeTrack, makeContact } = require("./track_and_car.js");

/** Repeatable random numbers between 0 and 1 (the small generator "mulberry32") */
function randomNumbers(seed) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const bellCurve = (random) => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

/**
 * One random set of numbers. ranges: name -> [lowest, highest], all values equally likely,
 * or name -> [mean, spread, lowest, highest], a bell curve that is cut off. The order of the names matters.
 */
function randomSet(ranges, random) {
  const set = {};
  for (const [name, range] of Object.entries(ranges)) {
    if (range.length === 2) set[name] = range[0] + (range[1] - range[0]) * random();
    else {
      const [mean, spread, lowest, highest] = range;
      do set[name] = mean + spread * bellCurve(random);
      while (set[name] < lowest || set[name] > highest);
    }
  }
  return set;
}

/** from, from + step, ... to */
function speedRow(from, to, step) {
  const speeds = [];
  for (let v = from; v <= to + 1e-9; v += step) speeds.push(v);
  return speeds;
}

/**
 * The speed that separates failing from passing with the fewest wrong cases. passed: 1 or 0 for every speed.
 * If several places are equally good, the lowest one counts.
 */
function limitSpeed(passed, speeds) {
  const n = speeds.length;
  let [best, limit] = [Infinity, NaN];
  for (let i = 0; i <= n; i++) {
    let wrong = 0;
    for (let j = 0; j < n; j++) wrong += j < i ? passed[j] : 1 - passed[j];
    if (wrong >= best) continue;
    best = wrong;
    if (i === 0) limit = speeds[0];
    else if (i === n) limit = speeds[n - 1] + (speeds[1] - speeds[0]);
    else limit = (speeds[i - 1] + speeds[i]) / 2;
  }
  return limit;
}

/**
 * The speed above which no two neighbouring speeds fail. In a few sets very slow cars scrape over the edge on their belly,
 * then faster ones fail again. No car did that on film, so this rule leaves the slow ones out. A single failure higher up
 * does not count.
 */
function safeFrom(passed, speeds) {
  for (let i = speeds.length - 1; i > 0; i--) {
    if (passed[i] || passed[i - 1]) continue;
    return i < speeds.length - 1 ? (speeds[i] + speeds[i + 1]) / 2 : speeds[i] + (speeds[1] - speeds[0]);
  }
  return speeds[0];
}

/** 1 or 0 for every speed */
const passes = (speeds, track, car, contact) =>
  speeds.map((v) => (jump(v, track, car, contact).result === "past" ? 1 : 0));

/** Limit speed of a set of numbers. change: gap, drop (mm), lean (degrees), strip (mm over the gap). rule: see above */
function limitOf(set, change, speeds, rule = limitSpeed) {
  const track = makeTrack(
    { ...set, gap: change.gap ?? set.gap, drop: change.drop ?? set.drop },
    { strip: change.strip },
  );
  return rule(passes(speeds, track, makeCar(set), makeContact(set, change.lean)), speeds);
}

module.exports = { randomNumbers, randomSet, speedRow, limitSpeed, safeFrom, limitOf, passes };
