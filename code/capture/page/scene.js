// Draws the 3D model of the object with WebGL: as a solid model that gets its colours back where photos show it, or as
// bright outlines over the camera picture.

import { add, cross, dot, minus, unit } from "./vectors.js";

// Coverage of the parts of the surface, one byte each, kept in a texture of 64 x 128
const COVERAGE_WIDTH = 64;
const COVERAGE_HEIGHT = 128;
const MOST_PARTS = COVERAGE_WIDTH * COVERAGE_HEIGHT;

const HEADER = "#version 300 es\nprecision highp float;\nprecision highp int;\n";

const MODEL_VERTEX = `
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec4 colour;
layout(location = 3) in uint part;
uniform mat4 view;
uniform vec3 origin;
uniform float unit;
uniform sampler2D coverage;
out vec3 vNormal, vColour, vPoint;
out float vCovered;

void main() {
  vPoint = origin + unit * position;
  vNormal = normal;
  vColour = colour.rgb;
  vCovered = texelFetch(coverage, ivec2(int(part) % ${COVERAGE_WIDTH}, int(part) / ${COVERAGE_WIDTH}), 0).r;
  gl_Position = view * vec4(vPoint, 1.0);
}`;

// Parts without a photo are pale, parts with enough photos have their real colour.
const SOLID_FRAGMENT = `
in vec3 vNormal, vColour, vPoint;
in float vCovered;
uniform vec3 eye;
out vec4 result;

void main() {
  vec3 normal = normalize(vNormal);
  vec3 toEye = normalize(eye - vPoint);
  if (dot(normal, toEye) < 0.0) normal = -normal;
  float light = 0.5 + 0.42 * max(0.0, dot(normal, normalize(vec3(0.35, 1.0, 0.25)))) + 0.22 * max(0.0, dot(normal, toEye));
  vec3 real = pow(vColour, vec3(0.85)) * 1.18;
  vec3 pale = mix(vec3(dot(vColour, vec3(0.3, 0.59, 0.11))) * 0.45 + 0.42, real, 0.22);
  result = vec4(mix(pale, real, smoothstep(0.1, 0.95, vCovered)) * light, 1.0);
}`;

// First step for the outlines: the plain colour of each part, all equally bright.
const FLAT_FRAGMENT = `
in vec3 vNormal, vColour, vPoint;
in float vCovered;
out vec4 result;

void main() {
  float brightest = max(vColour.r, max(vColour.g, vColour.b));
  result = vec4(vColour / max(brightest, 0.2), 1.0);
}`;

// Second step: a line wherever the distance or the colour jumps between neighbouring pixels.
const OUTLINE_VERTEX = `
void main() {
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;
const OUTLINE_FRAGMENT = `
uniform sampler2D colours, depths;
uniform float lineWidth, near, far;
out vec4 result;

float distanceAt(ivec2 pixel) {
  float depth = texelFetch(depths, pixel, 0).r;
  return depth >= 1.0 ? far : 2.0 * far * near / (far + near - (2.0 * depth - 1.0) * (far - near));
}

void main() {
  ivec2 here = ivec2(gl_FragCoord.xy);
  ivec2 last = textureSize(colours, 0) - 1;
  float distanceHere = distanceAt(here);
  vec3 colourHere = texelFetch(colours, here, 0).rgb;
  float background = far * 8.0 / 9.0;
  float edge = 0.0;
  for (int i = 0; i < 8; i++) {
    float angle = float(i) * 0.785398;
    ivec2 there = clamp(here + ivec2(round(vec2(cos(angle), sin(angle)) * lineWidth)), ivec2(0), last);
    float distanceThere = distanceAt(there);
    float jump = abs(distanceThere - distanceHere) / min(distanceThere, distanceHere);
    edge = max(edge, smoothstep(0.035, 0.07, jump));
    if (distanceThere < background && distanceHere < background) {
      edge = max(edge, smoothstep(0.42, 0.7, length(texelFetch(colours, there, 0).rgb - colourHere)));
    }
  }
  result = vec4(vec3(0.93, 1.0, 0.72), 1.0) * edge * 0.95;
}`;

// A soft round patch of light on the table.
const FLOOR_VERTEX = `
uniform mat4 view;
uniform vec3 middle;
uniform float radius;
out vec2 place;

void main() {
  place = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
  gl_Position = view * vec4(middle.x + place.x * radius, middle.y, middle.z + place.y * radius, 1.0);
}`;
const FLOOR_FRAGMENT = `
in vec2 place;
out vec4 result;

void main() {
  float strength = (1.0 - smoothstep(0.5, 1.0, length(place))) * 0.55;
  result = vec4(vec3(0.30, 0.40, 0.56) * strength, strength);
}`;

/** Reads the model that tools/build_guide.py has packed. The layout is explained there, in phone_model(). */
export async function loadModel(address) {
  const answer = await fetch(address);
  if (!answer.ok) throw Error(`no model: ${answer.status}`);
  const block = await answer.arrayBuffer();
  const headerLength = new DataView(block).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(block, 4, headerLength)));
  let offset = 4 + headerLength;
  const take = (Kind, count) => {
    const numbers = new Kind(block, offset, count);
    offset += Math.ceil(numbers.byteLength / 4) * 4;
    return numbers;
  };
  const model = {
    table: header.table,
    middle: header.mid,
    origin: header.lo,
    unit: header.scale,
    positions: take(Uint16Array, header.nv * 3),
    normals: take(Int8Array, header.nv * 3),
    colours: take(Uint8Array, header.nv * 4),
    parts: take(Uint16Array, header.nv),
    triangles: take(Uint32Array, header.nf * 3),
  };
  const highest = [0, 0, 0];
  model.positions.forEach((value, i) => (highest[i % 3] = Math.max(highest[i % 3], value)));
  model.floor = [
    model.origin[0] + (model.unit * highest[0]) / 2,
    model.table,
    model.origin[2] + (model.unit * highest[2]) / 2,
  ];
  return model;
}

/** Projection and view in one matrix, column by column, as WebGL wants it. */
function viewMatrix(eye, target, verticalAngle, aspect, near, far) {
  const back = unit(minus(eye, target));
  const right = unit(cross(Math.abs(back[1]) > 0.999 ? [0, 0, -1] : [0, 1, 0], back));
  const up = cross(back, right);
  const zoom = 1 / Math.tan(verticalAngle / 2);
  const a = (far + near) / (near - far);
  const b = (2 * far * near) / (near - far);
  const column = (i) => [(zoom / aspect) * right[i], zoom * up[i], a * back[i], -back[i]];
  const depth = -dot(back, eye);
  return new Float32Array([
    ...column(0),
    ...column(1),
    ...column(2),
    (zoom / aspect) * -dot(right, eye),
    zoom * -dot(up, eye),
    a * depth + b,
    -depth,
  ]);
}

export class Scene {
  /** scale: 1 for an object that is photographed from 850 mm away, more for a larger one. */
  constructor(canvas, model, scale, outline) {
    this.canvas = canvas;
    this.model = model;
    this.outline = outline;
    this.near = 20 * scale;
    this.far = 9000 * scale;
    this.floorRadius = 900 * scale;
    const gl = canvas.getContext("webgl2", { alpha: true, antialias: !outline, premultipliedAlpha: true });
    this.gl = gl;
    if (!gl) return;
    this.modelProgram = this.program(MODEL_VERTEX, outline ? FLAT_FRAGMENT : SOLID_FRAGMENT);
    if (outline) this.outlineProgram = this.program(OUTLINE_VERTEX, OUTLINE_FRAGMENT);
    else this.floorProgram = this.program(FLOOR_VERTEX, FLOOR_FRAGMENT);
    this.uploadModel();
  }

  program(vertexSource, fragmentSource) {
    const gl = this.gl;
    const program = gl.createProgram();
    const add = (kind, source) => {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, HEADER + source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    };
    add(gl.VERTEX_SHADER, vertexSource);
    add(gl.FRAGMENT_SHADER, fragmentSource);
    gl.linkProgram(program);
    const uniforms = {};
    for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
      const name = gl.getActiveUniform(program, i).name;
      uniforms[name] = gl.getUniformLocation(program, name);
    }
    return { program, uniforms };
  }

  uploadModel() {
    const gl = this.gl;
    const model = this.model;
    this.vertexArray = gl.createVertexArray();
    gl.bindVertexArray(this.vertexArray);
    const upload = (numbers) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, numbers, gl.STATIC_DRAW);
    };
    upload(model.positions);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, false, 0, 0);
    upload(model.normals);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.BYTE, true, 0, 0);
    upload(model.colours);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    upload(model.parts);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_SHORT, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, model.triangles, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    this.coverage = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.coverage);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R8, COVERAGE_WIDTH, COVERAGE_HEIGHT);
    this.noSmoothing();
    this.paint(new Uint8Array(MOST_PARTS));
  }

  noSmoothing() {
    const gl = this.gl;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }

  /** covered: 0 to 255 for each part of the surface. */
  paint(covered) {
    const gl = this.gl;
    if (!gl) return;
    const all = new Uint8Array(MOST_PARTS);
    all.set(covered.subarray(0, MOST_PARTS));
    gl.bindTexture(gl.TEXTURE_2D, this.coverage);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, COVERAGE_WIDTH, COVERAGE_HEIGHT, gl.RED, gl.UNSIGNED_BYTE, all);
    this.lastDrawing = "";
  }

  /** Colour and depth of the model go into these textures first; the outlines are found in them. */
  makeTargets(width, height) {
    const gl = this.gl;
    this.frameBuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.frameBuffer);
    const target = (format, attachment) => {
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texStorage2D(gl.TEXTURE_2D, 1, format, width, height);
      this.noSmoothing();
      gl.framebufferTexture2D(gl.FRAMEBUFFER, attachment, gl.TEXTURE_2D, texture, 0);
      return texture;
    };
    this.colourTarget = target(gl.RGBA8, gl.COLOR_ATTACHMENT0);
    this.depthTarget = target(gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT);
  }

  draw(eye, target, verticalAngle) {
    const gl = this.gl;
    const canvas = this.canvas;
    if (!gl) return;
    const sharpness = Math.min(devicePixelRatio || 1, 2);
    const width = Math.round(canvas.clientWidth * sharpness);
    const height = Math.round(canvas.clientHeight * sharpness);
    if (width < 8 || height < 8) return;

    // Nothing to do if the picture would be the same as before
    const drawing = [width, height, ...eye, ...target, verticalAngle].map((v) => v.toFixed(3)).join();
    if (drawing === this.lastDrawing) return;
    this.lastDrawing = drawing;

    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      this.frameBuffer = null;
    }
    if (this.outline && !this.frameBuffer) this.makeTargets(width, height);

    const view = viewMatrix(eye, target, verticalAngle, width / height, this.near, this.far);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.outline ? this.frameBuffer : null);
    gl.viewport(0, 0, width, height);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    this.drawModel(view, eye);
    if (this.outline) this.drawOutline(Math.max(1, sharpness * 0.9));
    else this.drawFloor(view);
  }

  drawModel(view, eye) {
    const gl = this.gl;
    const { program, uniforms } = this.modelProgram;
    gl.useProgram(program);
    gl.uniformMatrix4fv(uniforms.view, false, view);
    gl.uniform3fv(uniforms.origin, this.model.origin);
    gl.uniform1f(uniforms.unit, this.model.unit);
    if (uniforms.eye) gl.uniform3fv(uniforms.eye, eye);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.coverage);
    if (uniforms.coverage) gl.uniform1i(uniforms.coverage, 0);
    gl.bindVertexArray(this.vertexArray);
    gl.drawElements(gl.TRIANGLES, this.model.triangles.length, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
  }

  drawFloor(view) {
    const gl = this.gl;
    const { program, uniforms } = this.floorProgram;
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(program);
    gl.uniformMatrix4fv(uniforms.view, false, view);
    gl.uniform3fv(uniforms.middle, this.model.floor);
    gl.uniform1f(uniforms.radius, this.floorRadius);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  drawOutline(lineWidth) {
    const gl = this.gl;
    const { program, uniforms } = this.outlineProgram;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.disable(gl.DEPTH_TEST);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(program);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTarget);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colourTarget);
    gl.uniform1i(uniforms.colours, 0);
    gl.uniform1i(uniforms.depths, 1);
    gl.uniform1f(uniforms.lineWidth, lineWidth);
    gl.uniform1f(uniforms.near, this.near);
    gl.uniform1f(uniforms.far, this.far);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}
