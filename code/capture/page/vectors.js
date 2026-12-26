// Small calculations with vectors [x, y, z], 3 x 3 matrices (a list of 3 rows) and angles in degrees.

export const DEG = Math.PI / 180;

export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export const add = (a, b, times = 1) => [a[0] + b[0] * times, a[1] + b[1] * times, a[2] + b[2] * times];
export const minus = (a, b) => add(a, b, -1);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const length = (a) => Math.hypot(...a);
export const unit = (a) => add([0, 0, 0], a, 1 / (length(a) || 1));
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const angleBetween = (a, b) => Math.acos(clamp(dot(unit(a), unit(b)), -1, 1)) / DEG;

/** Brings an angle into the range -180 to 180. */
export const wrapAngle = (angle) => ((((angle + 180) % 360) + 360) % 360) - 180;

export const multiply = (A, B) =>
  A.map((row) => [0, 1, 2].map((j) => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
export const transpose = (A) => [0, 1, 2].map((i) => [A[0][i], A[1][i], A[2][i]]);
export const rotate = (A, vector) => A.map((row) => dot(row, vector));

/** By how much two rotations differ. */
export const turnBetween = (A, B) =>
  Math.acos(clamp((dot(A[0], B[0]) + dot(A[1], B[1]) + dot(A[2], B[2]) - 1) / 2, -1, 1)) / DEG;

/** Where a point is, seen from a centre: turn round the upright axis, height above it, both as angles, and distance. */
export function toPolar(point, centre) {
  const d = minus(point, centre);
  return {
    turn: Math.atan2(d[0], d[2]) / DEG,
    height: Math.atan2(d[1], Math.hypot(d[0], d[2])) / DEG,
    distance: length(d),
  };
}

export function fromPolar({ turn, height, distance }, centre) {
  const level = Math.cos(height * DEG);
  const direction = [level * Math.sin(turn * DEG), Math.sin(height * DEG), level * Math.cos(turn * DEG)];
  return add(centre, direction, distance);
}
