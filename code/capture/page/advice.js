// How far is the phone from the wanted view, and what should the person do next? One instruction at a time.

import { DEG, angleBetween, length, minus, rotate, toPolar, transpose, wrapAngle } from "./vectors.js";

/** The signs next to the instruction, as paths for a 52 x 52 drawing. */
export const SIGNS = {
  right: "M-17 0H17M4 -13L17 0L4 13",
  left: "M17 0H-17M-4 -13L-17 0L-4 13",
  up: "M0 17V-17M-13 -4L0 -17L13 -4",
  down: "M0 -17V17M-13 4L0 17L13 4",
  in: "M-18 -18L-6 -6M-6 -15V-6H-15M18 18L6 6M6 15V6H15",
  out: "M-5 -5L-18 -18M-18 -7V-18H-7M5 5L18 18M18 7V18H7",
  ok: "M-15 1L-4 12L16 -11",
  find: "M-18 -8V-18H-8M8 -18H18V-8M18 8V18H8M-8 18H-18V8",
};

/** The difference to the view: angle between the two directions, ratio of the distances, error of aim in degrees. */
export function difference(view, here) {
  const real = minus(here.place, view.at);
  const ideal = minus(view.eye, view.at);
  return {
    angle: angleBetween(real, ideal),
    distance: length(real) / length(ideal),
    aim: angleBetween(minus(view.at, here.place), here.forward),
  };
}

/** Good enough to take the photo? A little stricter than guide.py, so that the computer agrees. */
export function fits(view, here) {
  const off = difference(view, here);
  const near = off.angle < (view.wide ? 9 : 13);
  return near && off.distance > 0.7 && off.distance < 1.38 && off.aim < (view.wide ? 15 : 17);
}

/** Returns [sign, instruction]. */
export function advice(view, here, longestAge, objectName) {
  if (!here || here.age > longestAge) return ["find", `Point the phone at the ${objectName}`];
  const off = difference(view, here);
  const from = toPolar(here.place, view.at);
  const to = toPolar(view.eye, view.at);
  const sideways = wrapAngle(to.turn - from.turn) * Math.cos(to.height * DEG * 0.9);
  const upwards = to.height - from.height;
  const target = rotate(transpose(here.axes), minus(view.at, here.place)); // in the picture: x right, y down
  const targetSide = target[0] > 0 ? "right" : "left";
  const targetHeight = target[1] > 0 ? "down" : "up";
  const moreSideways = Math.abs(target[0]) > Math.abs(target[1]);
  const limit = view.wide ? 6 : 9;

  if (off.aim > 28) {
    if (moreSideways || target[2] < 0) return [targetSide, `Point the phone to the ${targetSide}`];
    return [targetHeight, `Point the phone ${targetHeight}`];
  }
  if (Math.abs(sideways) > limit && Math.abs(sideways) >= Math.abs(upwards) * 0.6) {
    const side = sideways > 0 ? "right" : "left";
    const angle = Math.abs(sideways);
    if (angle > 110) return [side, `Go round to the other side, to your ${side}`];
    if (angle > 50) return [side, `Walk to your ${side}`];
    if (angle > 22) return [side, `A step to your ${side}`];
    return [side, `A little to your ${side}`];
  }
  if (upwards > limit * 0.8) return ["up", upwards > 22 ? "Raise the phone a lot" : "Raise the phone"];
  if (upwards < -limit * 0.8) return ["down", upwards < -22 ? "Lower the phone a lot" : "Lower the phone"];
  if (off.distance > 1.28) return ["in", "Move closer"];
  if (off.distance < 0.76) return ["out", "Move back a little"];
  if (off.aim > 12) {
    if (moreSideways) return [targetSide, `Point a bit more to the ${targetSide}`];
    return [targetHeight, `Point a bit ${targetHeight === "down" ? "lower" : "higher"}`];
  }
  return ["ok", "Hold still"];
}
