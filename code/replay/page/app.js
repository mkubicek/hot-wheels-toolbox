/*
Ghost replay: the toy track in 3D, a solid car for track A and a see-through car for track B, both driving their typical
run at the same time. Below them a chart of the speed along the road, which is also the time slider.

This file is bundled with three.js and put into index.html by ../build_page.py. The page then holds three more things:
  #replay  the motion of both cars, ../motion.json (its keys are explained in ../README.md)
  #track   the 3D model, packed by ../pack_model.py: all pieces with soft shadows, as compressed text
  RP       a handle for tests and films, see the end of this file

Lengths are mm in the frame of the 3D model: y points up, the table top is at y = 20.5. Times are seconds of the real
run, not of the slow motion.
*/

import CAMERA_PATH from './camera_path.json';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const $ = (selector) => document.querySelector(selector);
window.addEventListener('error', (event) => {
  // without WebGL the page would say "Loading" for ever
  if ($('#load')) $('#load').textContent = 'This browser could not open the 3D model: ' + event.message;
});
const RUN = JSON.parse($('#replay').textContent);
const Vector3 = THREE.Vector3;
const clamp = (x, low, high) => Math.min(high, Math.max(low, x));
const lerp = (a, b, share) => a + (b - a) * share;

// ---------------------------------------------------------------- colours

// speed lost per 10 cm of road, from 0 to HEAT_MAX (m/s), as colours from light to dark
// (pink, because orange and blue stand for the two tracks)
const HEAT_COLOURS = ['#fae8f6', '#f6caed', '#ef9de1', '#df6ccf', '#bf46b0', '#8d2b82', '#571a50'];
const HEAT_MAX = 0.6;
const COLOUR_A = '#c9531a';
const COLOUR_B = '#2370cd';

const heatColour = (loss, colour = new THREE.Color()) => {
  const x = clamp(loss / HEAT_MAX, 0, 1) * (HEAT_COLOURS.length - 1);
  const i = Math.min(HEAT_COLOURS.length - 2, Math.floor(x));
  return colour.set(HEAT_COLOURS[i]).lerp(new THREE.Color(HEAT_COLOURS[i + 1]), x - i);
};
const heatCss = (loss) => '#' + heatColour(loss).getHexString();

// used only if the packed model does not bring its own colours
const PLASTIC_COLOURS = {
  orange: '#fb4a14',
  blue: '#45a9e8',
  green: '#8fdc1c',
  navy: '#1e3f96',
  black: '#1b1c1f',
  dark: '#2b2e35',
  copper: '#c98046',
  silver: '#c9ccd1',
  white: '#f2f2ee',
  yellow: '#ffc61a',
  glass: '#23303f',
  red: '#c8161d',
};
const CLEAR_PLASTIC = 'car_clear'; // the shell of the car: one sees the seats through it
const NOT_ON_GHOST = /^car_(inside|print|shade)/; // the see-through car has neither seats nor print
// the print lies only 0.04 mm above the shell, so the shell is moved back a little in the depth buffer
const BEHIND_PRINT = { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 12 };

// ---------------------------------------------------------------- unpack the 3D model

// 4 bytes: length of the header; the header as JSON; then the numbers of all groups, starting at a multiple of 8
async function unpack() {
  const zipped = Uint8Array.from(atob($('#track').textContent.trim()), (letter) => letter.charCodeAt(0));
  const buf = await new Response(
    new Blob([zipped]).stream().pipeThrough(new DecompressionStream('gzip')),
  ).arrayBuffer();
  const length = new Uint32Array(buf, 0, 1)[0];
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, length)));
  const base = Math.ceil((4 + length) / 8) * 8;
  return { head, buf, base };
}

// one group = all pieces of one colour that move together
function geometry(model, group) {
  const steps = new Uint16Array(model.buf, model.base + group.pos, group.nv * 3);
  const points = new Float32Array(group.nv * 3);
  for (let i = 0; i < points.length; i++) points[i] = group.min[i % 3] + steps[i] * group.step;
  const normals = new Int8Array(model.buf, model.base + group.nor, group.nv * 3);
  const softShadow = new Uint8Array(model.buf, model.base + group.ao, group.nv);
  const colours = new Float32Array(group.nv * 3);
  for (let i = 0; i < group.nv; i++) {
    const light = softShadow[i] / 255;
    colours[3 * i] = colours[3 * i + 1] = colours[3 * i + 2] = light;
  }
  const result = new THREE.BufferGeometry();
  result.setAttribute('position', new THREE.BufferAttribute(points, 3));
  result.setAttribute('normal', new THREE.BufferAttribute(normals, 3, true));
  result.setAttribute('color', new THREE.BufferAttribute(colours, 3));
  result.setIndex(new THREE.BufferAttribute(new Uint32Array(model.buf, model.base + group.idx, group.ni), 1));
  return result;
}

// ---------------------------------------------------------------- scene and light

const canvas = $('#c');
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  powerPreference: 'high-performance',
  preserveDrawingBuffer: !!window.CAPTURE, // window.CAPTURE is set by programs that take pictures of the page
});
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 1.02;
const scene = new THREE.Scene();
const BACKGROUND = new THREE.Color('#eef0f2');
scene.background = BACKGROUND;
scene.fog = new THREE.Fog(BACKGROUND, 1900, 3600);
const reflections = new THREE.PMREMGenerator(renderer);
scene.environment = reflections.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.62;
const camera = new THREE.PerspectiveCamera(32, 1, 8, 6000);
const sun = new THREE.DirectionalLight('#fff4e6', 2.3);
const sky = new THREE.HemisphereLight('#ffffff', '#c9cdd4', 0.55);
sun.position.set(-620, 1300, 520);
sun.target.position.set(-60, 120, 20);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
Object.assign(sun.shadow.camera, { left: -640, right: 640, top: 640, bottom: -640, near: 300, far: 2600 });
sun.shadow.bias = -0.0006;
sun.shadow.normalBias = 1.1;
sun.shadow.radius = 5;
scene.add(sun, sun.target, sky);

// ---------------------------------------------------------------- materials

let modelColours = {}; // from the packed model: colour name -> { c: colour, r: roughness }
const materials = {};
const plastic = (name) => {
  const known = modelColours[name] || {};
  const metal = ['copper', 'silver', 'car_chrome'].includes(name);
  const clear = name === CLEAR_PLASTIC;
  return (materials[name] ||= new THREE.MeshPhysicalMaterial({
    color: known.c || PLASTIC_COLOURS[name] || '#888',
    roughness: metal ? 0.28 : name === 'glass' ? 0.12 : name.startsWith('car') ? (known.r ?? 0.3) : 0.4,
    metalness: metal ? 0.9 : 0,
    clearcoat: metal || name === 'black' ? 0 : name.startsWith('car') ? 0.6 : 0.35,
    clearcoatRoughness: name.startsWith('car') ? 0.1 : 0.25,
    vertexColors: true,
    transparent: clear,
    opacity: clear ? 0.86 : 1,
    ...(clear && BEHIND_PRINT),
  }));
};

// the see-through car: blue glass (c1) with a white rim (c2) where the surface turns away from the camera; k = opacity
const GHOST_LOOK = {
  uniforms: { c1: { value: new THREE.Color('#1b62d0') }, c2: { value: new THREE.Color('#ffffff') }, k: { value: 1 } },
  vertexShader: `
    varying vec3 n, v;
    void main() {
      vec4 p = modelViewMatrix * vec4(position, 1.);
      n = normalize(normalMatrix * normal);
      v = normalize(-p.xyz);
      gl_Position = projectionMatrix * p;
    }`,
  // f: 0 seen from the front, 1 at the rim; l: light from above; e: share of the rim colour
  fragmentShader: `
    uniform vec3 c1, c2;
    uniform float k;
    varying vec3 n, v;
    void main() {
      float f = 1. - abs(dot(normalize(n), normalize(v)));
      float l = .5 + .5 * normalize(n).y;
      float e = smoothstep(.50, .92, f);
      gl_FragColor = vec4(mix(c1 * (.7 + .55 * l), c2, e * .9), (.50 + .42 * e) * k);
      #include <colorspace_fragment>
    }`,
  transparent: true,
  depthWrite: false,
  depthFunc: THREE.LessEqualDepth,
};

// ---------------------------------------------------------------- cars

// returns G: the group that is moved; wheels: [{ node: name, r: radius, o: [objects that turn] }]
function buildCar(model, ghost) {
  const G = new THREE.Group();
  const wheels = [];
  G.matrixAutoUpdate = false;
  // The see-through things are drawn after everything else and each of them twice, first invisibly, only for the depth.
  // So one sees one layer of plastic and not the far side of it as well. Order: shell of the solid car, then the ghost.
  const onlyDepth = new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true, ...(!ghost && BEHIND_PRINT) });
  const gm = ghost && new THREE.ShaderMaterial(GHOST_LOOK);
  for (const group of model.head.groups.filter((one) => one.node.startsWith('car'))) {
    if (ghost && NOT_ON_GHOST.test(group.mat)) continue;
    const shape = geometry(model, group);
    const isWheel = group.node.startsWith('car_wheel');
    const holder = new THREE.Group();
    if (isWheel) {
      holder.position.fromArray(group.centre);
      shape.translate(-group.centre[0], -group.centre[1], -group.centre[2]);
      if (!wheels.some((wheel) => wheel.node === group.node))
        wheels.push({ node: group.node, r: group.r, o: [holder] });
      else wheels.find((wheel) => wheel.node === group.node).o.push(holder);
    }
    if (ghost) {
      const depth = new THREE.Mesh(shape, onlyDepth);
      const glass = new THREE.Mesh(shape, gm);
      depth.renderOrder = 6;
      glass.renderOrder = 7;
      holder.add(depth, glass);
    } else {
      const solid = new THREE.Mesh(shape, plastic(group.mat));
      solid.castShadow = true;
      solid.receiveShadow = group.mat !== 'car_inside'; // the clear shell lets the sun in
      holder.add(solid);
      if (group.mat === CLEAR_PLASTIC) {
        const depth = new THREE.Mesh(shape, onlyDepth);
        depth.renderOrder = 4;
        solid.renderOrder = 5;
        holder.add(depth);
      }
    }
    G.add(holder);
  }
  return { G, wheels, gm };
}

// ---------------------------------------------------------------- coloured stripes on the road

// Speed lost per 10 cm, on the left half of the road for A and on the right half for B. A stripe appears as the car
// passes: every point knows its time (attribute t), and the shader hides what lies in the future.
const stripeTime = { value: 0 };
const stripesOn = { value: 1 };

function heatStripe(line, track) {
  const loss = line['h' + track];
  const time = line['t' + track];
  if (!loss || !time) return null;
  const places = [];
  const colours = [];
  const times = [];
  const triangles = [];
  const colour = new THREE.Color();
  const count = line.p.length;
  let k = 0;
  for (let i = 0; i < count; i++) {
    const p = line.p[i];
    const up = line.u[i];
    const right = line.w[i];
    const from = track === 'A' ? line.wl[i] + 2.2 : 0.55;
    const to = track === 'A' ? -0.55 : line.wr[i] - 2.2;
    heatColour(loss[i] ?? 0, colour);
    for (let e = 0; e < 5; e++) {
      // five points across the stripe; line.hh = height of the road at these points, 5 for A and 5 for B
      const x = from + ((to - from) * e) / 4;
      const y = 0.5 + (line.hh ? line.hh[i][track === 'A' ? e : 5 + e] : 0);
      places.push(p[0] + up[0] * y + right[0] * x, p[1] + up[1] * y + right[1] * x, p[2] + up[2] * y + right[2] * x);
      colours.push(colour.r, colour.g, colour.b);
      times.push(time[i] == null ? 99 : time[i]); // 99 s = never
    }
    if (i && time[i] != null && time[i - 1] != null)
      for (let e = 0; e < 4; e++) triangles.push(k - 5 + e, k - 4 + e, k + e, k - 4 + e, k + 1 + e, k + e);
    k += 5;
  }
  if (!triangles.length) return null;
  const shape = new THREE.BufferGeometry();
  shape.setAttribute('position', new THREE.Float32BufferAttribute(places, 3));
  shape.setAttribute('color', new THREE.Float32BufferAttribute(colours, 3));
  shape.setAttribute('t', new THREE.Float32BufferAttribute(times, 1));
  shape.setIndex(triangles);
  const material = new THREE.ShaderMaterial({
    uniforms: { T: stripeTime, on: stripesOn },
    side: THREE.DoubleSide,
    vertexColors: true,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    // a: time at which the car passes this point, c: its colour, T: the moment shown
    vertexShader: `
      attribute float t;
      varying float a;
      varying vec3 c;
      void main() {
        a = t;
        c = color;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      uniform float T, on;
      varying float a;
      varying vec3 c;
      void main() {
        if (a > T || on < .5) discard;
        gl_FragColor = vec4(c, 1.);
        #include <colorspace_fragment>
      }`,
  });
  const stripe = new THREE.Mesh(shape, material);
  stripe.renderOrder = 2;
  return stripe;
}

// small letters A and B that lie on the stripes
function addLetters() {
  const picture = (letter, colour) => {
    const board = document.createElement('canvas');
    board.width = board.height = 128;
    const pen = board.getContext('2d');
    pen.font = '700 104px "Helvetica Neue",Arial';
    pen.textAlign = 'center';
    pen.textBaseline = 'middle';
    pen.fillStyle = colour;
    pen.fillText(letter, 64, 70);
    const texture = new THREE.CanvasTexture(board);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8;
    return texture;
  };
  // [on light stripes, on dark stripes]
  const pictures = {
    A: [picture('A', '#191919'), picture('A', '#ffffff')],
    B: [picture('B', '#191919'), picture('B', '#ffffff')],
  };
  // name of the road, and where on it (0 = start, 1 = end)
  for (const [road, shares] of [
    ['launch', [0.72]],
    ['loop', [0.12, 0.5, 0.88]],
    ['upper', [0.24, 0.52, 0.8]],
    ['lower', [0.3, 0.75]],
    ['return', [0.3, 0.62, 0.86]],
  ])
    for (const track of ['A', 'B']) {
      const line = RUN.lines[road];
      const time = line['t' + track];
      const loss = line['h' + track];
      if (!time) continue;
      for (const share of shares) {
        const i = Math.round(share * (line.p.length - 1));
        if (time[i] == null || loss[i] == null) continue;
        const from = track === 'A' ? line.wl[i] + 2.2 : 0.55;
        const to = track === 'A' ? -0.55 : line.wr[i] - 2.2;
        const size = Math.min(11, (to - from) * 0.92);
        const p = new Vector3(...line.p[i]);
        const up = new Vector3(...line.u[i]);
        const right = new Vector3(...line.w[i]);
        // tilt the letter like the road below it
        const first = track === 'A' ? 0 : 5;
        const heights = line.hh ? line.hh[i] : Array(10).fill(0);
        const slope = (heights[first + 3] - heights[first + 1]) / ((to - from) / 2);
        const letterRight = right.clone().addScaledVector(up, slope).normalize();
        const letterUp = up.clone().addScaledVector(right, -slope).normalize();
        const ahead = new Vector3().crossVectors(letterUp, letterRight);
        const letter = new THREE.Mesh(
          new THREE.PlaneGeometry(size, size),
          new THREE.MeshBasicMaterial({
            map: pictures[track][loss[i] > 0.3 ? 1 : 0],
            transparent: true,
            toneMapped: false,
            polygonOffset: true,
            polygonOffsetFactor: -4,
            polygonOffsetUnits: -4,
          }),
        );
        letter.matrixAutoUpdate = false;
        letter.matrix
          .makeBasis(letterRight, ahead, letterUp)
          .setPosition(p.addScaledVector(up, heights[first + 2] + 0.9).addScaledVector(right, (from + to) / 2));
        letter.renderOrder = 3;
        letter.userData.t = time[i];
        letter.visible = false;
        letters.push(letter);
        scene.add(letter);
      }
    }
}
const letters = []; // filled by addLetters()

// ---------------------------------------------------------------- where are the cars?

const car = {}; // A and B, from buildCar(); .now = state at the shown moment

// row of the motion table at a moment, and how far on the way to the next row
const rowAt = (motion, moment) => {
  const x = clamp(moment / RUN.dt, 0, motion.n - 1);
  const i = Math.min(motion.n - 2, Math.floor(x));
  return [i, x - i];
};
const between = (rows, i, share) => rows[i].map((value, j) => lerp(value, rows[i + 1][j], share));

const END = Math.max(RUN.cars.A.n, RUN.cars.B.n) * RUN.dt;
let time = 0;
let playing = true;
let slowMotion = 12;
let view = 'follow'; // follow, whole, bend, free after a drag with the mouse, fixed after RP.look()
let waited = 0; // seconds on the screen since the end of the run

// p: place, f: forward, u: up, v: speed (m/s), s: way along the road (mm), part: name of the road
function pose(track, moment) {
  const motion = RUN.cars[track];
  const [i, share] = rowAt(motion, moment);
  return {
    p: new Vector3(...between(motion.p, i, share)),
    f: new Vector3(...between(motion.f, i, share)).normalize(),
    u: new Vector3(...between(motion.u, i, share)).normalize(),
    v: lerp(motion.v[i], motion.v[i + 1], share),
    s: lerp(motion.s[i], motion.s[i + 1], share),
    part: motion.part[i],
  };
}

const carMatrix = new THREE.Matrix4();
function placeCar(track, moment) {
  const now = pose(track, moment);
  const right = new Vector3().crossVectors(now.f, now.u).normalize();
  const up = new Vector3().crossVectors(right, now.f);
  carMatrix.makeBasis(now.f, up, right).setPosition(now.p);
  car[track].G.matrix.copy(carMatrix);
  car[track].G.matrixWorldNeedsUpdate = true;
  for (const wheel of car[track].wheels) for (const part of wheel.o) part.rotation.z = -now.s / wheel.r;
  car[track].now = now;
  return now;
}

// ---------------------------------------------------------------- camera

// Table for the view "Follow", smoothly blended. Azimuth and elevation (degrees) are no longer used from here: they
// come from camera_path.json. Still used are distance (mm), share of car B in the aim (0.5 = the middle between both
// cars) and a shift of the aim (mm).
const marksB = RUN.cars.B.marks; // moment at which the car reaches each part of the route
const marksA = RUN.cars.A.marks;
const CAMERA_TABLE = [
  // [time, azimuth, elevation, distance, share of car B, shift of the aim]
  [0, 62, 24, 640, 0.5, [0, 40, 0]],
  [marksB.air1, 40, 20, 760, 0.5, [0, 30, 0]],
  [marksB.loop + 0.1, -30, 14, 980, 0.5, [0, 0, 0]],
  [marksB.air2 - 0.02, -100, 36, 820, 0.5, [0, 10, -10]],
  [marksB.upper + 0.1, -116, 54, 760, 0.5, [30, -6, 20]],
  [marksB.upper + 0.26, -128, 48, 680, 0.5, [0, 0, 0]],
  [marksB.ramp3 - 0.015, -152, 40, 600, 0.5, [0, 0, 0]],
  [marksB.jump3 - 0.012, -171, 28, 500, 0.5, [-14, 0, 0]],
  [marksA.jump3 + 0.03, -174, 24, 480, 0.45, [-10, 0, 0]],
  [marksA.jump3 + 0.28, -173, 28, 540, 0.4, [-10, -10, 0]],
  [marksB.lower + 0.42, -192, 38, 800, 0.5, [0, 0, 0]],
  [marksB.air4 - 0.12, -204, 40, 900, 0.65, [0, 0, 0]],
  [marksB.air4 + 0.06, -214, 38, 880, 0.85, [0, 0, 0]],
  [marksB.return + 0.4, -236, 36, 820, 1, [-30, 10, -30]],
  [END, -250, 33, 760, 1, [-20, 40, -40]],
];
function cameraTableAt(moment) {
  let i = 0;
  while (i < CAMERA_TABLE.length - 2 && moment > CAMERA_TABLE[i + 1][0]) i++;
  const a = CAMERA_TABLE[i];
  const b = CAMERA_TABLE[i + 1];
  const x = clamp((moment - a[0]) / (b[0] - a[0]), 0, 1);
  const soft = x * x * (3 - 2 * x);
  return {
    az: lerp(a[1], b[1], soft),
    el: lerp(a[2], b[2], soft),
    d: lerp(a[3], b[3], soft),
    g: lerp(a[4], b[4], soft),
    o: a[5].map((value, j) => lerp(value, b[5][j], soft)),
  };
}

// Azimuth and elevation from which both cars can be seen best, found by a separate search. A smooth curve through the
// rows [time, azimuth, elevation] of camera_path.json (cubic Hermite spline).
const bestDirection = (moment) => {
  const count = CAMERA_PATH.length;
  let i = 0;
  while (i < count - 2 && moment > CAMERA_PATH[i + 1][0]) i++;
  const p = CAMERA_PATH[i];
  const q = CAMERA_PATH[i + 1];
  const h = q[0] - p[0];
  const x = clamp((moment - p[0]) / h, 0, 1);
  const slope = (row, column) => {
    const left = CAMERA_PATH[Math.max(0, row - 1)];
    const right = CAMERA_PATH[Math.min(count - 1, row + 1)];
    return ((right[column] - left[column]) / (right[0] - left[0])) * h;
  };
  const value = (column) => {
    const m0 = slope(i, column);
    const m1 = slope(i + 1, column);
    const x2 = x * x;
    const x3 = x2 * x;
    return (2 * x3 - 3 * x2 + 1) * p[column] + (x3 - 2 * x2 + x) * m0 + (3 * x2 - 2 * x3) * q[column] + (x3 - x2) * m1;
  };
  return [value(1), value(2)];
};

// the paths of both cars, smoothed over about 0.05 s, so that the camera does not shake
const smoothPath = {};
for (const track of ['A', 'B']) {
  const motion = RUN.cars[track];
  const count = Math.ceil(END / RUN.dt) + 1;
  const width = Math.round(0.05 / RUN.dt);
  const placeAt = (i) => motion.p[clamp(i, 0, motion.n - 1)];
  const path = [];
  for (let i = 0; i < count; i++) {
    const sum = [0, 0, 0];
    let weights = 0;
    for (let j = -2 * width; j <= 2 * width; j += 2) {
      const weight = Math.exp(-0.5 * (j / width) ** 2);
      const p = placeAt(i + j);
      sum[0] += weight * p[0];
      sum[1] += weight * p[1];
      sum[2] += weight * p[2];
      weights += weight;
    }
    path.push(sum.map((value) => value / weights));
  }
  smoothPath[track] = path;
}
const smoothPlace = (track, moment) => {
  const path = smoothPath[track];
  const x = clamp(moment / RUN.dt, 0, path.length - 1);
  const i = Math.min(path.length - 2, Math.floor(x));
  return new Vector3(...between(path, i, x - i));
};

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.minDistance = 120;
controls.maxDistance = 2400;
controls.maxPolarAngle = Math.PI * 0.495;
controls.target.set(-40, 230, 20);
controls.addEventListener('start', () => setView('free'));

function lookAt(target, azimuth, elevation, distance) {
  azimuth *= Math.PI / 180;
  elevation *= Math.PI / 180;
  const aspect = camera.aspect;
  const further = aspect < 1 ? 1 / Math.max(0.52, aspect) ** 0.75 : 1; // on an upright phone
  camera.position.set(
    target.x + distance * further * Math.cos(elevation) * Math.cos(azimuth),
    target.y + distance * further * Math.sin(elevation),
    target.z + distance * further * Math.cos(elevation) * Math.sin(azimuth),
  );
  camera.lookAt(target);
}

const WHOLE_TRACK = [new Vector3(), 167, 42, 1760]; // aim, azimuth, elevation, distance
const wholeTrackAim = () => (innerWidth < 900 ? WHOLE_TRACK[0].set(20, 185, 30) : WHOLE_TRACK[0].set(-16, 246, -100));

let afterEnd = 0; // seconds since the end of the run; the camera then moves back to show the whole track
function moveCamera(moment) {
  if (view === 'follow') {
    const wanted = cameraTableAt(moment);
    [wanted.az, wanted.el] = bestDirection(moment);
    const aim = smoothPlace('A', moment)
      .lerp(smoothPlace('B', moment), wanted.g)
      .add(new Vector3(...wanted.o));
    const x = clamp(afterEnd / 3.6, 0, 1);
    const back = x * x * (3 - 2 * x);
    let azimuth = wanted.az;
    while (azimuth - WHOLE_TRACK[1] < -180) azimuth += 360;
    while (azimuth - WHOLE_TRACK[1] > 180) azimuth -= 360;
    aim.lerp(wholeTrackAim(), back);
    lookAt(
      aim,
      lerp(azimuth, WHOLE_TRACK[1], back),
      lerp(wanted.el, WHOLE_TRACK[2], back),
      lerp(wanted.d, WHOLE_TRACK[3], back),
    );
    controls.target.copy(aim);
  } else if (view === 'whole') {
    const aim = wholeTrackAim().clone();
    lookAt(aim, WHOLE_TRACK[1] + 16 * Math.sin(moment * 1.1), WHOLE_TRACK[2], WHOLE_TRACK[3]);
    controls.target.copy(aim);
  } else if (view === 'bend') {
    const aim = new Vector3(-92, 262, -205);
    lookAt(aim, -92, 70, 1010);
    controls.target.copy(aim);
  } else controls.update(); // the mouse has moved the camera
  const distance = camera.position.distanceTo(controls.target);
  scene.fog.near = Math.max(1900, distance + 650);
  scene.fog.far = scene.fog.near + 1900;
}

// ---------------------------------------------------------------- chart of the speed, also the time slider

const chart = $('#chart');
const SVG = 'http://www.w3.org/2000/svg';
const draw2d = (kind, attributes, parent = chart, text) => {
  const element = document.createElementNS(SVG, kind);
  for (const name in attributes) element.setAttribute(name, attributes[name]);
  if (text != null) element.textContent = text;
  parent.appendChild(element);
  return element;
};
let chartX = () => 0; // way along the road (mm) -> x in the chart (px)
let marker = {}; // line and dots at the shown moment; .Y: speed -> y in the chart (px)

function drawChart() {
  chart.innerHTML = '';
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  const phone = width < 620,
    left = phone ? 26 : 34;
  const right = 10;
  const wholeWay = RUN.cars.B.s[RUN.cars.B.n - 1];
  const top = 22;
  const bottom = height - 46;
  const X = (way) => left + ((width - left - right) * way) / wholeWay;
  const Y = (speed) => bottom - ((bottom - top) * speed) / 5;
  chart.setAttribute('viewBox', `0 0 ${width} ${height}`);
  chartX = X;
  for (const speed of [0, 1, 2, 3, 4]) {
    draw2d('line', {
      x1: left,
      x2: width - right,
      y1: Y(speed),
      y2: Y(speed),
      stroke: speed ? '#00000014' : '#00000040',
    });
    draw2d('text', { x: left - 6, y: Y(speed) + 4, 'text-anchor': 'end', class: 'ax' }, chart, speed);
  }
  draw2d('text', { x: left - 6, y: 14, 'text-anchor': 'end', class: 'ax' }, chart, 'm/s');

  // names of the parts of the route
  const sections = [
    ['launch', 'Ramp'],
    ['air1', 'Jump 1'],
    ['loop', 'Loop'],
    ['air2', 'Jump 2'],
    ['upper', 'Upper bend'],
    ['jump3', 'Jump 3'],
    ['lower', 'Lower bend'],
    ['air4', 'Jump 4'],
    ['return', 'Way back'],
  ];
  const motion = RUN.cars.B;
  const wayAt = (moment) => motion.s[clamp(Math.round(moment / RUN.dt), 0, motion.n - 1)];
  sections.forEach(([part, name], i) => {
    const from = X(wayAt(motion.marks[part]));
    const to = i + 1 < sections.length ? X(wayAt(motion.marks[sections[i + 1][0]])) : width - right;
    if (i) draw2d('line', { x1: from, x2: from, y1: 6, y2: bottom, stroke: '#0000001c' });
    if (to - from > name.length * 6.3 || (part === 'air4' && width > 900))  // jump 4 is short, but there is room beside it
      draw2d('text', { x: (from + to) / 2, y: 14, 'text-anchor': 'middle', class: 'sec' }, chart, name);
  });

  // speed of both cars
  for (const [track, colour, thickness] of [
    ['B', COLOUR_B, 2],
    ['A', COLOUR_A, 2.4],
  ]) {
    const one = RUN.cars[track];
    let d = '';
    for (let i = 0; i < one.n; i += 3) d += (i ? 'L' : 'M') + X(one.s[i]).toFixed(1) + ' ' + Y(one.v[i]).toFixed(1);
    draw2d('path', { d, fill: 'none', stroke: colour, 'stroke-width': thickness, 'stroke-linejoin': 'round' });
  }

  // two rows with the speed lost per 10 cm (h), in the colours of the stripes on the road
  const rows = [
    ['A', bottom + 8],
    ['B', bottom + 24],
  ];
  for (const [track, y] of rows) {
    draw2d('text', { x: left - 6, y: y + 11, 'text-anchor': 'end', class: 'ax b' }, chart, track);
    draw2d('rect', { x: left, y, width: width - left - right, height: 13, fill: '#0000000d' });
    const one = RUN.cars[track];
    let i = 0;
    while (i < one.n - 1) {
      let j = i;
      const loss = one.h[i];
      while (j < one.n - 1 && one.h[j] === loss) j++;
      if (loss != null)
        draw2d('rect', {
          x: X(one.s[i]),
          y,
          width: Math.max(0.9, X(one.s[j]) - X(one.s[i]) + 0.4),
          height: 13,
          fill: heatCss(loss),
          'shape-rendering': 'crispEdges',
        });
      i = j;
    }
  }

  marker.line = draw2d('line', { y1: 18, y2: bottom + 38, stroke: '#191919', 'stroke-width': 1 });
  for (const [track, colour] of [
    ['B', COLOUR_B],
    ['A', COLOUR_A],
  ])
    marker[track] = draw2d('circle', { r: 5.5, fill: colour, stroke: '#fff', 'stroke-width': 2 });
  marker.Y = Y;
}

// jump to the moment at which car B passes the place under the pointer
function seek(event) {
  const box = chart.getBoundingClientRect();
  const x = event.clientX - box.left;
  const motion = RUN.cars.B;
  let low = 0;
  let high = motion.n - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    chartX(motion.s[middle]) < x ? (low = middle) : (high = middle);
  }
  time = low * RUN.dt;
  waited = 0;
}
chart.addEventListener('pointerdown', (event) => {
  chart.setPointerCapture(event.pointerId);
  setPlaying(false);
  seek(event);
  chart.onpointermove = seek;
});
chart.addEventListener('pointerup', () => (chart.onpointermove = null));

// ---------------------------------------------------------------- texts and labels

const tag = { A: $('#tA'), B: $('#tB') };
const point = new Vector3();
const caption = document.querySelector('#title p');
const CAPTIONS = [
  // [shown from this moment on, text]
  [-1, caption.innerHTML],
  [0.165, 'Loop: both cars lose about 0.5&nbsp;m/s.'],
  [marksB.air2, 'Landing after jump 2: about 0.7&nbsp;m/s gone at once.'],
  [marksB.upper + 0.075, 'Upper bend: friction costs the most here. A loses 1.8&nbsp;m/s, B 1.7&nbsp;m/s.'],
  [marksB.ramp3 + 0.005, 'We estimate that jump 3 needs at least 0.91&nbsp;m/s. A arrives with 0.87, B with 1.00 (scale ±4&nbsp;%).'],
  [marksA.jump3 + 0.13, 'A gets caught on the landing edge. B rolls on.'],
  [marksB.lower + 0.42, 'From here on only B is moving. Its way back is partly calculated, not measured.'],
  [
    END - 1e-6,
    'Most speed goes at the landing after jump 2 and along the upper bend. Filmed with this car: 0 of 22 launches on A got past jump 3 and the lower bend, 24 of 24 on B.',
  ],
];
let shownCaption = 0;

function updateTexts() {
  {
    // caption, faded out and in at every change
    let k = 0;
    while (k < CAPTIONS.length - 1 && time >= CAPTIONS[k + 1][0]) k++;
    if (k !== shownCaption) {
      shownCaption = k;
      caption.innerHTML = CAPTIONS[k][1];
    }
    const untilNext = k < CAPTIONS.length - 1 ? CAPTIONS[k + 1][0] - time : 1;
    const sinceStart = k ? time - CAPTIONS[k][0] : 1;
    const opacity = clamp(Math.min(untilNext, sinceStart) / 0.007, 0, 1);
    caption.style.opacity = k === CAPTIONS.length - 1 ? 1 : opacity;
  }

  // labels A and B above the cars
  const a = car.A.now;
  const b = car.B.now;
  const width = innerWidth;
  const height = innerHeight;
  const onScreen = [];
  for (const track of ['A', 'B']) {
    point.copy(car[track].now.p).addScaledVector(car[track].now.u, 30).project(camera);
    const x = ((point.x + 1) / 2) * width;
    const y = ((1 - point.y) / 2) * height;
    onScreen.push([track, x, y]);
  }
  const dx = onScreen[1][1] - onScreen[0][1];
  const dy = onScreen[1][2] - onScreen[0][2];
  // close together: push the labels apart along the way of the cars, so that the car in front has its label in front
  const push = Math.max(0, tag.A.offsetWidth + 12 - Math.hypot(dx, dy)) / 2;
  point.copy(a.p).addScaledVector(a.u, 30).addScaledVector(a.f, 5).project(camera);
  const wayX = ((point.x + 1) / 2) * width - onScreen[0][1];
  const wayY = ((1 - point.y) / 2) * height - onScreen[0][2];
  const step = (push / (Math.hypot(wayX, wayY) || 1)) * (b.s < a.s ? -1 : 1);
  for (const label of onScreen) {
    const side = label[0] === 'A' ? -step : step;
    label[1] += side * wayX;
    label[2] += side * wayY;
    tag[label[0]].style.transform = `translate(${label[1].toFixed(1)}px,${label[2].toFixed(1)}px) translate(-50%,-100%)`;
  }
  // a label is never on top of a text box
  const boxes = ['#title', '#now', '#dock'].map((selector) => $(selector).getBoundingClientRect());
  for (const [track, x, y] of onScreen) {
    const hidden = boxes.some(
      (box) => x > box.left - 13 && x < box.right + 13 && y > box.top - 2 && y - 22 < box.bottom,
    );
    tag[track].style.opacity = hidden ? 0 : 1;
  }

  // numbers in the upper right corner
  const wayA = RUN.cars.A.s;
  const stuck = a.s > wayA[wayA.length - 1] - 0.5;
  $('#vA').textContent = stuck ? 'stuck' : a.v.toFixed(2);
  $('#vB').textContent = b.v.toFixed(2);
  // The lead in ms: how long ago car B was where car A is now. In cm it would shrink whenever both cars brake.
  const wayB = RUN.cars.B.s;
  let i = 0;
  while (i < wayB.length - 2 && wayB[i + 1] < a.s) i++;
  const passed = (i + (a.s - wayB[i]) / (wayB[i + 1] - wayB[i] || 1)) * RUN.dt;
  const lead = Math.max(0, (time - passed) * 1000);
  $('#gap').textContent = time >= END - 1e-6 ? 'home' : stuck ? 'rolling on' : `${lead.toFixed(0)} ms ahead`;
  $('#clock').textContent = `${time.toFixed(2)} s`;

  // marker in the chart
  const x = chartX(b.s);
  marker.line.setAttribute('x1', x);
  marker.line.setAttribute('x2', x);
  for (const [track, now] of [
    ['A', a],
    ['B', b],
  ]) {
    marker[track].setAttribute('cx', chartX(now.s));
    marker[track].setAttribute('cy', marker.Y(now.v));
  }
}

// ---------------------------------------------------------------- buttons and keys

const setPlaying = (on) => {
  playing = on;
  $('#play').textContent = on ? 'Pause' : 'Play';
};
const setView = (name) => {
  view = name;
  document
    .querySelectorAll('[data-m]')
    .forEach((button) => button.setAttribute('aria-pressed', button.dataset.m === name));
};
const setSlowMotion = (factor) => {
  slowMotion = +factor;
  document
    .querySelectorAll('[data-s]')
    .forEach((button) => button.setAttribute('aria-pressed', +button.dataset.s === slowMotion));
};
$('#play').onclick = () => {
  if (!playing && time >= END - 0.01) time = 0;
  waited = 0;
  setPlaying(!playing);
};
document.querySelectorAll('[data-m]').forEach((button) => (button.onclick = () => setView(button.dataset.m)));
document.querySelectorAll('[data-s]').forEach((button) => (button.onclick = () => setSlowMotion(button.dataset.s)));
$('#heat').onclick = (event) => {
  stripesOn.value = 1 - stripesOn.value;
  event.currentTarget.setAttribute('aria-pressed', !!stripesOn.value);
};
// after a click with the mouse the button gives the space bar back; detail is 0 for clicks from the keyboard
addEventListener('click', (event) => event.detail && event.target.closest('button')?.blur());
addEventListener('keydown', (event) => {
  // a button that was reached with the tab key takes the space bar itself
  if (event.code === 'Space' && !event.target.closest?.('button')) {
    event.preventDefault();
    $('#play').click();
  }
  if (event.code === 'ArrowRight' || event.code === 'ArrowLeft') {
    setPlaying(false);
    time = clamp(time + (event.code === 'ArrowRight' ? 1 : -1) * 0.01, 0, END);
  }
});

function fitWindow() {
  const width = innerWidth;
  const height = innerHeight;
  const pixelRatio = Math.min(devicePixelRatio || 1, window.CAPTURE ? 1 : 2);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  // move the middle of the picture into the space between the text above and the bar below
  const bar = $('#dock').offsetHeight;
  const above = width < 620 ? $('#title').offsetHeight + 60 : 0;
  camera.setViewOffset(width, height, 0, Math.round((bar - above) / 2), width, height);
  camera.updateProjectionMatrix();
  drawChart();
}

// ---------------------------------------------------------------- one picture after the other

let boosterWheels = [];
function draw() {
  if (time < END - 1e-6) afterEnd = 0;
  stripeTime.value = time;
  for (const letter of letters) letter.visible = stripesOn.value > 0.5 && time > letter.userData.t + 0.006;
  placeCar('A', time);
  placeCar('B', time);
  // the rollers of the motor turn by 90 radians per second, a made-up number that looks right
  for (const wheel of boosterWheels) wheel.o.quaternion.setFromAxisAngle(wheel.axis, wheel.dir * time * 90);
  moveCamera(time);
  renderer.render(scene, camera);
  updateTexts();
}

let lastPicture = 0;
function nextPicture(now) {
  const seconds = Math.min(0.05, (now - lastPicture) / 1000 || 0);
  lastPicture = now;
  if (playing && !document.hidden) {
    if (time < END) time = Math.min(END, time + seconds / slowMotion);
    else if ((waited += seconds) > 6) {
      // start again after 6 s
      time = 0;
      waited = 0;
    }
    afterEnd = waited;
  }
  draw();
  requestAnimationFrame(nextPicture);
}

// ---------------------------------------------------------------- start

(async () => {
  const model = await unpack();
  const head = model.head;
  modelColours = head.colors || {};

  // the track; the two booster wheels of the motor get a holder that turns
  for (const group of head.groups) {
    if (group.node.startsWith('car')) continue;
    const piece = new THREE.Mesh(geometry(model, group), plastic(group.mat));
    piece.castShadow = piece.receiveShadow = true;
    if (group.node.startsWith('motor_wheel') && group.centre) {
      const holder = new THREE.Group();
      holder.position.fromArray(group.centre);
      piece.geometry.translate(-group.centre[0], -group.centre[1], -group.centre[2]);
      holder.add(piece);
      scene.add(holder);
      boosterWheels.push({ o: holder, axis: new Vector3(...group.axis).normalize(), dir: group.dir || 1 });
    } else scene.add(piece);
  }

  // soft shadow of the track on the table, a square picture with n * n values
  if (head.ground) {
    const light = new Uint8Array(model.buf, model.base + head.ground.off, head.ground.n ** 2);
    const pixels = new Uint8Array(light.length * 4);
    for (let i = 0; i < light.length; i++) {
      pixels[4 * i] = pixels[4 * i + 1] = pixels[4 * i + 2] = 0;
      pixels[4 * i + 3] = 255 - light[i];
    }
    const texture = new THREE.DataTexture(pixels, head.ground.n, head.ground.n);
    texture.magFilter = texture.minFilter = THREE.LinearFilter;
    texture.needsUpdate = true;
    const size = head.ground.size;
    const shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(size, size),
      new THREE.MeshBasicMaterial({ map: texture, transparent: true, opacity: 0.55, depthWrite: false }),
    );
    shadow.rotation.x = -Math.PI / 2;
    shadow.scale.y = -1;
    shadow.material.side = THREE.DoubleSide;
    shadow.position.set(head.ground.x + size / 2, head.table + 0.1, head.ground.z + size / 2);
    shadow.renderOrder = 1;
    scene.add(shadow);
  }

  // table, and a sheet on it that shows only the shadow of the sun
  const table = new THREE.Mesh(new THREE.CircleGeometry(4000, 64), new THREE.MeshBasicMaterial({ color: BACKGROUND }));
  const sunShadow = new THREE.Mesh(new THREE.PlaneGeometry(2600, 2600), new THREE.ShadowMaterial({ opacity: 0.17 }));
  for (const sheet of [table, sunShadow]) {
    sheet.rotation.x = -Math.PI / 2;
    sheet.position.y = head.table - (sheet === table ? 0.3 : 0);
    scene.add(sheet);
  }
  sunShadow.receiveShadow = true;

  for (const road in RUN.lines)
    for (const track of ['A', 'B']) {
      const stripe = heatStripe(RUN.lines[road], track);
      if (stripe) scene.add(stripe);
    }
  addLetters();
  car.A = buildCar(model, false);
  car.B = buildCar(model, true);
  scene.add(car.A.G, car.B.G);
  fitWindow();
  addEventListener('resize', fitWindow);
  setView('follow');
  setSlowMotion(12);
  $('#load').remove();

  // Handle for tests and films: RP.set(1.2) shows the moment 1.2 s. Set window.CAPTURE = true before the page loads,
  // then the replay does not start by itself.
  window.RP = {
    look: (moment, azimuth, elevation, distance, aim) => {
      view = 'fixed';
      time = moment;
      draw();
      lookAt(new Vector3(...aim), azimuth, elevation, distance);
      renderer.render(scene, camera);
      updateTexts();
    },
    set: (moment, secondsAfterEnd = 0, shownSlowMotion = 0) => {
      time = moment;
      afterEnd = secondsAfterEnd;
      if (shownSlowMotion) $('#slow').textContent = `Slow motion ${Math.round(shownSlowMotion)}×`;
      draw();
    },
    camera: () => {
      camera.updateMatrixWorld();
      return { m: camera.matrixWorld.toArray(), fov: camera.fov, off: camera.view ? camera.view.offsetY : 0 };
    },
    END,
    mode: setView,
    ready: true,
    cam: camera,
    scene,
    renderer,
    draw,
    stop: () => {
      playing = false;
    },
  };
  if (window.CAPTURE) {
    playing = false;
    draw();
  } else requestAnimationFrame(nextPicture);
})().catch((error) => {
  $('#load').textContent = 'This browser could not open the 3D model: ' + error.message;
});
