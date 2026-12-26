/* Tests of the 2D engine against exact formulas.
 *
 *     node code/simulate/jump_2d/check_engine.js
 *
 * Input    nothing
 * Output   one line per test, "ALL OK" at the end. The exit code is 1 if a test fails
 * Time     about 3 s
 */
"use strict";
const { simulate, GRAVITY } = require("./engine.js");

const DEGREES = 180 / Math.PI;
const CONTACT = { stiffness: 6e8, damping: 0.25, friction: 0.3, rolling: 0.03 };
const FAR_ROAD = [
  [5000, 100],
  [5100, 100],
];
const FLAT = {
  ramp: [
    [-400, 265],
    [0, 265],
  ],
  rampThickness: 3,
  road: [
    [60, 233.3],
    [420, 233.3],
  ],
  roadThickness: 3,
  floor: 150,
};
const LIKE_JUMP_3 = {
  ramp: [
    [-140, 269],
    [-60, 267.2],
    [-8, 266.4],
    [0, 265],
  ],
  rampThickness: 3,
  road: [
    [60, 233.3],
    [130, 232.6],
    [420, 230.3],
  ],
  roadThickness: 3,
  floor: 150,
};

function testCar() {
  const [wheelbase, nose, tail, belly, roof] = [43, 58, -14, 3, 20];
  const outline = [
    [tail, 5],
    [tail + 5, belly],
    [nose - 8, belly],
    [nose, 5.5],
    [nose, 9],
    [wheelbase, 13],
    [28, roof],
    [6, roof],
    [tail, 14],
  ];
  return { mass: 35, inertia: 35 * 20.5 ** 2, wheelbase, comX: 21, comHeight: 8.5, wheelRadius: 5.5, outline };
}

let allGood = true;
function check(name, value, expected, tolerance) {
  const good = Math.abs(value - expected) <= tolerance;
  allGood = allGood && good;
  const numbers = `${value.toFixed(4)}, expected ${expected.toFixed(4)} +- ${tolerance}`;
  console.log(`${good ? "ok  " : "FAIL"} ${name}: ${numbers}`);
}

function freeFlight() {
  const start = { startX: 0, startY: 2000, startPitch: 0.1, startTurning: 5 };
  const { end } = simulate(1000, FLAT, testCar(), CONTACT, { ...start, duration: 0.2, timeStep: 2e-5 });
  check("free flight, height (mm)", end.y, 2000 - 1000 * Math.sin(0.1) * 0.2 - 0.5 * GRAVITY * 0.2 ** 2, 0.05);
  check("free flight, distance (mm)", end.x, 1000 * Math.cos(0.1) * 0.2, 0.05);
  check("free flight, turned by (rad)", end.pitch, 0.1 + 5 * 0.2, 0.001);
}

function rollingOnTheFlat() {
  const longRoad = {
    ...FLAT,
    ramp: [
      [-4000, 265],
      [4000, 265],
    ],
    road: FAR_ROAD,
  };
  const { end } = simulate(1000, longRoad, testCar(), CONTACT, { duration: 0.3, timeStep: 2e-5, startX: -300 });
  check("speed after 0.3 s of rolling (mm/s)", end.vx, 1000 - CONTACT.rolling * GRAVITY * 0.3, 2);
  check("the car stays level (rad)", end.pitch, 0, 0.002);
  check("the car stays on its wheels (mm)", end.y, 265 + testCar().comHeight, 0.05);
}

/** The front hangs over the edge, the rear wheels still roll on the ramp: a pendulum about the rear axle */
function tippingOverTheEdge() {
  const car = testCar();
  const speed = 1000;
  const duration = (car.wheelbase - 1) / speed;
  const start = { startX: -(car.wheelbase - car.comX) - 4, duration, timeStep: 5e-6 };
  const { end } = simulate(speed, { ...FLAT, road: FAR_ROAD }, car, { ...CONTACT, rolling: 0 }, start);
  // the same motion from the equation of the pendulum, whose axle is free to roll: with f = angle of the centre of mass
  // above the axle, k² = inertia/mass: (k² + L² cos² f) f'' = L² cos f sin f f'² - g L cos f
  const height = car.comHeight - car.wheelRadius;
  const L = Math.hypot(car.comX, height);
  const k2 = car.inertia / car.mass;
  const startAngle = Math.atan2(height, car.comX);
  const dt = 1e-6;
  let [pitch, turning] = [0, 0];
  for (let t = 4 / speed; t < duration; t += dt) {
    const s = Math.sin(startAngle - pitch);
    const c = Math.cos(startAngle - pitch);
    const f2 = -(GRAVITY * L * c - L * L * c * s * turning * turning) / (k2 + L * L * c * c);
    turning -= f2 * dt;
    pitch += turning * dt;
  }
  // the front wheel leans on the corner a little longer than the formula assumes
  check("nose down when the rear wheel reaches the edge (degrees)", end.pitch * DEGREES, pitch * DEGREES, 1.2);
  check("turning rate then (rad/s)", end.turning, turning, 0.5);
}

function energyNeverGrows() {
  const car = testCar();
  let largestGain = 0;
  for (const speed of [750, 900, 1000, 1150]) {
    const options = { duration: 0.4, timeStep: 1e-5, sampleEvery: 1 / 20000, energy: true };
    const { samples } = simulate(speed, LIKE_JUMP_3, car, CONTACT, options);
    let lowest = Infinity;
    for (const [, , y, , vx, vy, turning, springs] of samples) {
      const moving = 0.5 * car.mass * (vx ** 2 + vy ** 2) + 0.5 * car.inertia * turning ** 2;
      const energy = moving + car.mass * GRAVITY * y + springs;
      largestGain = Math.max(largestGain, energy - lowest);
      lowest = Math.min(lowest, energy);
    }
  }
  check("largest gain of energy, share of the driving energy", largestGain / (0.5 * car.mass * 1e6), 0, 0.01);
}

function smallerTimeSteps() {
  const limits = [5e-6, 1e-5, 2e-5, 4e-5].map((timeStep) => {
    let lastFailure = 0;
    for (let speed = 800; speed <= 1050; speed += 5) {
      const { fell, end } = simulate(speed, LIKE_JUMP_3, testCar(), CONTACT, { duration: 0.4, timeStep });
      if (fell || end.vx < 250) lastFailure = speed;
    }
    return lastFailure + 5;
  });
  console.log(`     limit speed with steps of 5, 10, 20, 40 microseconds: ${limits.join(", ")} mm/s`);
  check("limit speed, 20 against 5 microseconds (mm/s)", limits[2], limits[0], 10);
}

freeFlight();
rollingOnTheFlat();
tippingOverTheEdge();
energyNeverGrows();
smallerTimeSteps();
console.log(allGood ? "ALL OK" : "SOMETHING FAILED");
process.exit(allGood ? 0 : 1);
