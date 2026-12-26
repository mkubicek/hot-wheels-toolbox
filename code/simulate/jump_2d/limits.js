/* Step 3 of the 2D study: how the limit speed at jump 3 of track A moves when something is changed.
 *
 *     node code/simulate/jump_2d/limits.js [processors]
 *
 * Done with each of the 14 chosen sets, so that the spread shows how much the unknown numbers of the car matter.
 *
 * Input    chosen_sets.json of step 2: from out/simulate/ if it is there, otherwise from results/
 * Output   out/simulate/limit_maps.json: limits in mm/s over gap and drop, over the lean of the toy, over the length of
 *          a strip with and without lean. Speeds from 480 to 1400 mm/s, every 20 mm/s
 *          out/simulate/single_changes.json: eight single changes, finer: 640 to 1060 mm/s, every 6 mm/s
 * Time     about 3 minutes of computing time, divided by the number of processors (default 2)
 */
"use strict";
const { inWorkers, readResult, writeResult } = require("./workers.js");
const { speedRow, limitOf, safeFrom } = require("./limit_speed.js");

const GAPS = [46, 50, 54, 58, 62, 66, 70]; // mm
const DROPS = [18, 23, 28, 33, 38, 43]; // mm
const LEANS = [-3, -2, -1, 0, 1, 2, 3]; // degrees, > 0 = the toy leans in the direction of the jump
const STRIPS = [0, 4, 8, 12]; // mm over the gap
const STRIP_LEANS = [0, 2];
const CHANGES = {
  "as it is": {},
  "lean 1 degree": { lean: 1 },
  "lean 2 degrees": { lean: 2 },
  "strip 5 mm": { strip: 5 },
  "strip 8 mm": { strip: 8 },
  "strip 8 mm and lean 1 degree": { strip: 8, lean: 1 },
  "gap 2 mm narrower": { wider: -2 },
  "gap 2 mm wider": { wider: 2 },
};
const COARSE = speedRow(480, 1400, 20);
const FINE = speedRow(640, 1060, 6);

/** all limits of one set */
function part({ set }) {
  const coarse = (change) => limitOf(set, change, COARSE);
  return {
    gapDrop: GAPS.map((gap) => DROPS.map((drop) => coarse({ gap, drop }))),
    lean: LEANS.map((lean) => coarse({ lean })),
    strip: STRIPS.map((strip) => STRIP_LEANS.map((lean) => coarse({ strip, lean }))),
    changes: Object.values(CHANGES).map(({ wider = 0, ...change }) =>
      limitOf(set, { ...change, gap: set.gap + wider }, FINE, safeFrom),
    ),
  };
}

const percentile = (list, p) => {
  const sorted = list.slice().sort((x, y) => x - y);
  const place = p * (sorted.length - 1);
  const [low, high] = [sorted[Math.floor(place)], sorted[Math.ceil(place)]];
  return low + (high - low) * (place - Math.floor(place));
};

inWorkers(__filename, readResult("chosen_sets.json"), part, (sets, seconds) => {
  writeResult("limit_maps.json", {
    about: "limit speeds at jump 3 of track A in mm/s, one block per chosen set",
    gap_drop: { gaps_mm: GAPS, drops_mm: DROPS, "limits[set][gap][drop]": sets.map((s) => s.gapDrop) },
    lean: { degrees: LEANS, "limits[set][lean]": sets.map((s) => s.lean) },
    strip: { lengths_mm: STRIPS, lean_degrees: STRIP_LEANS, "limits[set][strip][lean]": sets.map((s) => s.strip) },
  });
  writeResult("single_changes.json", {
    about: "limit speeds at jump 3 of track A in mm/s, one row per chosen set",
    changes: Object.keys(CHANGES),
    "limits[set][change]": sets.map((s) => s.changes),
  });
  console.log(`Median limit in mm/s, columns: gap ${GAPS.join(", ")} mm`);
  DROPS.forEach((drop, d) => {
    console.log(
      `  drop ${drop} mm: ${GAPS.map((_, g) =>
        percentile(
          sets.map((s) => s.gapDrop[g][d]),
          0.5,
        ).toFixed(0),
      ).join("  ")}`,
    );
  });
  console.log("How much slower the car may be after a change, median (5% to 95%) of the sets in mm/s:");
  Object.keys(CHANGES).forEach((name, i) => {
    const gain = sets.map((s) => s.changes[0] - s.changes[i]);
    if (i) console.log(`  ${name}: ${[0.5, 0.05, 0.95].map((p) => percentile(gain, p).toFixed(0)).join(" ")}`);
  });
  console.log(`${sets.length} sets in ${seconds} s`);
});
