// Where is the phone? The computer finds the position in live pictures, a few times a second and with some delay.
// The motion sensors of the phone fill the gaps in between.
//
// A place is { place, forward, axes, age }: position in millimetres and viewing direction in the frame of the object,
// the turn of the camera (columns: right, down, forward) and how old the picture behind it is, in milliseconds.

import {
  DEG,
  add,
  angleBetween,
  clamp,
  dot,
  length,
  minus,
  multiply,
  rotate,
  transpose,
  turnBetween,
} from "./vectors.js";

const FORWARD = [0, 0, 1];

// The picture may be turned against the sensors by 0, 1, 2 or 3 quarter turns, that depends on phone and browser.
const QUARTER_TURNS = [0, 1, 2, 3].map((quarters) => {
  const c = [1, 0, -1, 0][quarters];
  const s = [0, 1, 0, -1][quarters];
  return [
    [c, -s, 0],
    [s, c, 0],
    [0, 0, 1],
  ];
});

/** The turn of the camera against the earth, y up, from the three angles of the browser. */
function attitude({ alpha, beta, gamma }) {
  const [ca, sa] = [Math.cos(alpha * DEG), Math.sin(alpha * DEG)];
  const [cb, sb] = [Math.cos(beta * DEG), Math.sin(beta * DEG)];
  const [cg, sg] = [Math.cos(gamma * DEG), Math.sin(gamma * DEG)];
  const screenTurn = (screen.orientation?.angle ?? window.orientation ?? 0) * DEG;
  const [c, s] = [Math.cos(screenTurn), Math.sin(screenTurn)];
  const phoneToEarth = [
    [ca * cg - sa * sb * sg, -sa * cb, ca * sg + sa * sb * cg],
    [sa * cg + ca * sb * sg, ca * cb, sa * sg - ca * sb * cg],
    [-cb * sg, sb, cb * cg],
  ];
  const cameraToEarth = multiply(phoneToEarth, [
    [c, -s, 0],
    [-s, -c, 0],
    [0, 0, -1],
  ]);
  return [cameraToEarth[0], cameraToEarth[2], cameraToEarth[1].map((value) => -value)];
}

export class Position {
  /** scale: 1 for an object that is photographed from 850 mm away, more for a larger one. */
  constructor(scale) {
    this.scale = scale;
    this.last = null; // the last place found in a picture
    this.wild = 0; // how many results did not fit to the one before
    this.turns = []; // [time, turn of the camera] from the sensors, the last few seconds
    this.spinning = null; // smoothed speed of turning, degrees per second
    this.pushing = null; // smoothed acceleration without gravity, m/s^2
    this.movedAt = 0; // time of the last report of the motion sensor
    this.quarter = 0; // which of the quarter turns fits
    this.quarterError = [0, 0, 0, 0];
    this.pictureTurn = 0; // how much the camera has turned, for comparison with the errors
    this.sensorsFit = 0; // above 0: the sensors agree with the pictures and may be used
    this.listening = false;
  }

  /** Starts to collect what the motion sensors say. */
  listen() {
    if (this.listening) return; // Start can be tapped several times
    this.listening = true;
    addEventListener("deviceorientation", (event) => {
      if (event.beta == null) return;
      this.turns.push([performance.now(), attitude(event)]);
      while (this.turns.length > 90) this.turns.shift();
    });
    addEventListener("devicemotion", (event) => {
      const spin = event.rotationRate;
      const push = event.acceleration;
      if (!spin || spin.alpha == null) return;
      this.spinning = (this.spinning ?? 0) * 0.8 + 0.2 * Math.hypot(spin.alpha, spin.beta, spin.gamma);
      const strength = push && push.x != null ? Math.hypot(push.x, push.y, push.z) : 0;
      this.pushing = (this.pushing ?? 0) * 0.8 + 0.2 * strength;
      this.movedAt = performance.now();
    });
  }

  /** Is the phone held still? Always true if it has no motion sensor. */
  calm(now) {
    return now - this.movedAt < 400 ? this.spinning < 9 && this.pushing < 0.8 : true;
  }

  forget() {
    this.last = null;
  }

  /** What the sensors said at this time, or null. */
  sensorTurn(time) {
    let best = null;
    for (const entry of this.turns) {
      if (!best || Math.abs(entry[0] - time) < Math.abs(best[0] - time)) best = entry;
    }
    return best && Math.abs(best[0] - time) < 250 ? best[1] : null;
  }

  /** Position and viewing direction right now, or null. */
  now() {
    const last = this.last;
    if (!last) return null;
    const time = performance.now();
    const age = time - last.time;
    if (age > 9000) return null;
    const sensor = last.fromSensor && this.sensorsFit > 0 ? this.sensorTurn(time) : null;
    if (!sensor) return age < 4500 ? { place: last.place, forward: last.forward, axes: last.axes, age } : null;
    // The sensors know how the phone has turned, not how it has moved. People keep the object in the picture, so
    // the phone is taken to swing round the point it was aimed at.
    const axes = multiply(last.fromSensor, multiply(sensor, QUARTER_TURNS[this.quarter]));
    const forward = rotate(axes, FORWARD);
    return { place: add(last.pivot, forward, -last.distance), forward, axes, age };
  }

  /** Takes in a result from the computer. pose: 12 numbers, 3 rows of [R | t]. time: when the picture was taken. */
  found(pose, time, target) {
    const last = this.last;
    if (last && time <= last.time) return;
    const axes = transpose([pose.slice(0, 3), pose.slice(4, 7), pose.slice(8, 11)]);
    const place = rotate(axes, [pose[3], pose[7], pose[11]]).map((value) => -value);
    const forward = rotate(axes, FORWARD);
    const sensor = this.sensorTurn(time - 60); // the camera picture is about 60 ms old when the page gets it

    // A single result far away from the one before is probably wrong: wait for a second one.
    const before = this.now();
    if (before && before.age < 3000 && this.wild < 1) {
      const jump = length(minus(place, before.place));
      if (jump > 420 * this.scale || angleBetween(forward, before.forward) > 40) {
        this.wild++;
        return;
      }
    }
    this.wild = 0;
    if (last && last.sensor && sensor && time - last.time < 4000) this.checkSensors(last, axes, sensor);

    const turned = sensor && multiply(sensor, QUARTER_TURNS[this.quarter]);
    const distance = clamp(dot(minus(target, place), forward), 180 * this.scale, 1500 * this.scale);
    this.last = {
      time,
      place,
      forward,
      axes,
      sensor,
      fromSensor: turned ? multiply(axes, transpose(turned)) : null, // from the earth of the sensors to the object
      distance,
      pivot: add(place, forward, distance),
    };
  }

  /** Which quarter turn explains the last movement best, and is it good enough to trust the sensors? */
  checkSensors(last, axes, sensor) {
    const moved = turnBetween(axes, last.axes);
    if (moved <= 4) return;
    this.quarterError = this.quarterError.map((error, k) => {
      const change = multiply(transpose(multiply(last.sensor, QUARTER_TURNS[k])), multiply(sensor, QUARTER_TURNS[k]));
      return error * 0.85 + Math.min(30, turnBetween(axes, multiply(last.axes, change)));
    });
    this.pictureTurn = this.pictureTurn * 0.85 + Math.min(30, moved);
    this.quarter = this.quarterError.indexOf(Math.min(...this.quarterError));
    this.sensorsFit = this.quarterError[this.quarter] < this.pictureTurn * 0.6 ? 3 : -4;
  }
}
