// The page on the phone: shows which photo is missing, takes it by itself when the phone is in the right place, and
// sends it to the computer. Everything runs in the browser of the phone. It talks only to the computer it came from.

import { advice, difference, fits, SIGNS } from "./advice.js";
import { Position } from "./position.js";
import { Scene, loadModel } from "./scene.js";
import { forget, getName, getPhoto, nameKeys, photoKeys, saveName, savePhoto } from "./storage.js";
import { DEG, add, clamp, fromPolar, length, minus, toPolar, wrapAngle } from "./vectors.js";

const $ = (selector) => document.querySelector(selector);
const home = location.pathname.replace(/\/*$/, "/"); // "/<access key>/"
const wait = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

const LIVE_SIDE = 720; // pixels of the longer side of a live picture
const LIVE_PAUSE = 300; // milliseconds from one live picture to the next

// ---------- what the page knows ----------

let plan = null; // the wanted views and the name of the object, from the computer
let model = null; // the 3D model
let position = null; // where the phone is
let scale = 1; // size of the object compared with the track, which is photographed from 850 mm away
let longSideAngle = 0; // opening angle of the camera along the longer side of a photo

let item = ""; // which copy of the object is photographed
let state = null; // photos and finished views of this item, from the computer
let covered = null; // how completely the photos show each part of the surface, 0 to 255
let current = -1; // the view that is wanted next, or -1
let direction = 1; // which way the person walks round the object: 1 to the right, -1 to the left
let lastTurn = null; // where the last wide photo was taken, as an angle round the object

let stream = null; // the camera, while it is on
let taking = false; // a photo is being taken right now
let queue = []; // photos on their way to the computer
let sending = 0; // how many of them are being sent right now, at most 2
let onTheWay = new Set(); // views whose photo is taken but not yet confirmed
let waiting = 0; // full-size photos that still have to be sent

const stored = {
  get item() {
    try {
      return localStorage.getItem("photo-capture-item");
    } catch {
      return null;
    }
  },
  set item(value) {
    try {
      localStorage.setItem("photo-capture-item", value);
    } catch {
      // a private window has no storage: the choice is only forgotten
    }
  },
};

// ---------- talking to the computer ----------

const send = (path, options = {}, body) =>
  fetch(`${home}${path}?${new URLSearchParams(options)}`, { method: "POST", body });

/** Shows up in the terminal of the computer. Only for finding faults. */
const log = (entry) => send("api/log", {}, JSON.stringify(entry)).catch(() => {});

const showOffline = (offline) => ($("#offline").hidden = !offline);

/** Takes over a new state from the computer, unless it is older than the one we have. */
function takeOver(newer) {
  if (newer.item !== item) return; // a late answer about the other copy
  if (state && state.item === newer.item && Number(newer.version) < Number(state.version)) return;
  state = newer;
  if (newer.cover) {
    const now = Uint8Array.from(atob(newer.cover), (letter) => letter.charCodeAt(0));
    coverageBefore = covered && covered.length === now.length ? covered : new Uint8Array(now.length);
    covered = now;
    coverageSince = performance.now();
  }
  showProgress();
}

async function askState() {
  if (document.hidden || sending) return;
  const asked = item;
  try {
    const options = new URLSearchParams({ item: asked, version: state?.version || "" });
    const answer = await fetch(`${home}api/state?${options}`);
    if (answer.ok && asked === item && !sending) {
      takeOver(await answer.json());
      showOffline(false);
    }
  } catch {
    showOffline(true);
  }
}

async function change(path, options) {
  try {
    const answer = await send(path, { item, ...options });
    if (answer.ok) takeOver(await answer.json());
  } catch {
    showOffline(true);
  }
}

/** Sends small live pictures all the time and learns from the answers where the phone is. */
async function watch(delay) {
  await wait(delay);
  const second = delay > 0; // two of these run side by side; the second one helps only when it is useful
  const video = $("#video");
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d", { willReadFrequently: false });
  let failures = 0;
  while (stream) {
    if (document.hidden || !video.videoWidth || taking) {
      await wait(120);
      continue;
    }
    if (second && sending && position.sensorsFit > 0) {
      await wait(LIVE_PAUSE);
      continue;
    }
    const start = performance.now();
    const factor = LIVE_SIDE / Math.max(video.videoWidth, video.videoHeight);
    canvas.width = Math.round(video.videoWidth * factor);
    canvas.height = Math.round(video.videoHeight * factor);
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const picture = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.55));
    try {
      const near = placeAsText(position.now());
      const answer = await (await send("api/look", near ? { near } : {}, picture)).json();
      failures = 0;
      const target = current >= 0 ? plan.views[current].at : model.middle;
      if (answer.pose) position.found(answer.pose, start, target);
      if (!queue.length) showOffline(false);
    } catch {
      failures++;
      if (failures > 1) showOffline(true);
      await wait(900);
    }
    await wait(Math.max(30, LIVE_PAUSE - (performance.now() - start)));
  }
}

const placeAsText = (here) => here && here.place.map(Math.round).join();

// ---------- which view next? ----------

const openViews = () =>
  plan && state
    ? plan.views
        .map((_, i) => i)
        .filter((i) => !state.done.includes(i) && !state.skipped.includes(i) && !onTheWay.has(i))
    : [];

/** How far it is to a view, in degrees round the object. Turning back counts extra. */
function effort(i, here) {
  const view = plan.views[i];
  if (!here) return i;
  if (!view.wide) return length(minus(view.eye, here.place)) / (8 * scale);
  const turn = wrapAngle(toPolar(view.eye, view.at).turn - toPolar(here.place, view.at).turn);
  return Math.abs(turn) + (turn * direction < -4 ? 45 : 0);
}

/** Chooses the closest open view of the first unfinished round. Changes its mind only if another is clearly closer. */
function chooseView() {
  const open = openViews();
  const here = position.now();
  if (!open.length) {
    current = -1;
    return;
  }
  const round = Math.min(...open.map((i) => plan.views[i].g));
  const inRound = open.filter((i) => plan.views[i].g === round);
  const best = inRound.reduce((a, b) => (effort(b, here) < effort(a, here) ? b : a));
  if (!inRound.includes(current) || effort(best, here) + (here ? 14 : 0) < effort(current, here)) {
    current = best;
    demonstration = null;
  }
}

// ---------- text and voice ----------

let sign = "";
let note = null; // { headline, detail, sign, until }: a message that hides the instructions for a moment
const NO_MAP = "This guide has no map, so I can't tell where the phone is or what is missing.";
let voice = false;
let spoken = "";
let spokenAt = 0;

function show(headline, detail = "", newSign = "") {
  if ($("#headline").textContent !== headline) $("#headline").textContent = headline;
  if ($("#detail").textContent !== detail) $("#detail").textContent = detail;
  $("#message").classList.toggle("plain", !newSign);
  if (newSign && newSign !== sign) {
    sign = newSign;
    $("#sign-path").setAttribute("d", SIGNS[newSign]);
    $("#sign").classList.toggle("ok", newSign === "ok");
  }
}

function speak(text) {
  const now = performance.now();
  if (!voice || (text === spoken && now - spokenAt < 7000) || now - spokenAt < 1700) return;
  spoken = text;
  spokenAt = now;
  try {
    speechSynthesis.cancel();
    const speech = new SpeechSynthesisUtterance(text);
    speech.lang = "en-US";
    speech.rate = 1.08;
    speechSynthesis.speak(speech);
  } catch {
    // no voice on this phone: the text is enough
  }
}

function tell(headline, detail, newSign, milliseconds = 2600) {
  note = { headline, detail, sign: newSign, until: performance.now() + milliseconds };
  if (!stream) show(headline, detail);
  speak(headline);
}

const capital = (text) => text[0].toUpperCase() + text.slice(1);
const title = (name) => (plan.items.length > 1 ? `${capital(plan.object)} ${name}` : `The ${plan.object}`);
const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

/** Buttons, progress bar and, while the camera is off, the text. */
function showProgress() {
  document.querySelectorAll("#items button").forEach((button) => {
    button.setAttribute("aria-pressed", button.dataset.item === item);
  });
  if (!state || !plan) return;
  chooseView();
  const all = plan.views.length - state.skipped.length;
  const open = openViews().length;
  const running = Boolean(stream);
  $("#progress").style.width = `${(100 * (all - open)) / Math.max(all, 1)}%`;
  $("#count").textContent = `${all - open} of ${all}` + (queue.length ? ` · ${queue.length} sending` : "");
  $("#remove").disabled = !state.last;
  $("#skip").disabled = current < 0;
  $("#caption").textContent = running && current >= 0 ? "Next photo" : "";

  if (running && open) return; // the instructions are shown by animate()
  if (running && !queue.length && !taking) {
    stop();
    return;
  }
  if (!running && note && performance.now() < note.until) return; // a message stays for a moment
  if (!running && waiting && !queue.length) {
    show(
      open ? `${plural(open, "view")} still missing` : `${title(item)} is complete`,
      `Now sending the full-size photos: ${waiting} to go. Keep this page open if you can.`,
    );
  } else if (!open) {
    const next = plan.items[plan.items.indexOf(item) + 1];
    const carryOn = !running && next ? ` Carry on with ${title(next)}.` : "";
    show(
      `${title(item)} is complete`,
      `${plural(state.photos, "photo")}. Every wanted view is there.${carryOn}`,
      running ? "ok" : "",
    );
  } else if (state.photos) {
    show(`${plural(open, "view")} still missing`, `${plural(state.photos, "photo")} so far. Tap Start to carry on.`);
  } else {
    show(
      `${plural(open, "photo")} to take`,
      plan.has_map
        ? "Follow the model: it turns to the next view, and the photo takes itself when you are there."
        : NO_MAP,
    );
  }
}

// ---------- moving pictures ----------

let solid = null; // the scene with the coloured model
let outline = null; // the scene with the lines over the camera picture
let photoAspect = 0.75; // width / height of the camera picture
let coverageBefore = null; // the colours fade from the old coverage to the new one
let coverageSince = 0;
let demonstration = null; // the model turns from where the phone is to the wanted view, again and again
let fitsSince = 0; // since when the phone has been in a good place
let fitsUntil = 0;
let movingUntil = 0;

/** Vertical opening angle of a picture. The longer side always sees the same angle. */
const verticalAngle = (aspect) => (aspect < 1 ? longSideAngle : 2 * Math.atan(Math.tan(longSideAngle / 2) / aspect));

/** Vertical opening angle that shows a whole photo on the canvas of the model. */
function wholePhotoAngle() {
  const canvas = $("#solid");
  const aspect = (canvas.clientWidth || 3) / (canvas.clientHeight || 4);
  const vertical = verticalAngle(photoAspect);
  return aspect < photoAspect ? 2 * Math.atan((Math.tan(vertical / 2) * photoAspect) / aspect) : vertical;
}

function animate(now) {
  requestAnimationFrame(animate);
  if (document.hidden) return;
  if (coverageBefore && covered) {
    const part = clamp((now - coverageSince) / 700, 0, 1);
    solid.paint(covered.map((value, i) => coverageBefore[i] + (value - coverageBefore[i]) * part));
    if (part >= 1) coverageBefore = null;
  }
  if (!stream || current < 0) {
    showTurningModel(now);
    return;
  }

  const view = plan.views[current];
  const here = position.now();
  const off = here && here.age < 4000 ? difference(view, here) : null;
  showWantedView(now, view, here, off);

  const video = $("#video");
  outline.draw(view.eye, view.at, verticalAngle((video.videoWidth || 3) / (video.videoHeight || 4)));
  $("#outline").style.opacity = off ? clamp(1.25 - off.angle / (view.wide ? 24 : 32), 0, 0.95) : 0;

  const reached = viewReached(view, here, now);
  $("#camera").classList.toggle("ok", reached !== undefined);
  showInstruction(now, view, here, reached !== undefined);
  releaseShutter(now, reached);
}

function showTurningModel(now) {
  const centre = add(model.middle, [0, -25 * scale, 25 * scale]);
  const eye = { turn: (now / 70) % 360, height: 24 + 8 * Math.sin(now / 5200), distance: 1080 * scale };
  solid.draw(fromPolar(eye, centre), centre, Math.min(wholePhotoAngle(), 1.05));
  $("#outline").style.opacity = 0;
}

/** Turns the model from the place of the phone to the wanted view. Close to the goal it stays there. */
function showWantedView(now, view, here, off) {
  const goal = toPolar(view.eye, view.at);
  const arrived = off && off.angle < 9;
  if (!demonstration || now - demonstration.start > demonstration.length) {
    const from = off
      ? toPolar(here.place, view.at)
      : { turn: goal.turn - 35 * direction, height: goal.height - 6, distance: goal.distance };
    const turn = wrapAngle(goal.turn - from.turn);
    const way = Math.max(Math.abs(turn), Math.abs(goal.height - from.height) * 1.4);
    const duration = clamp(500 + way * 13, 500, 2200);
    demonstration = {
      start: now,
      duration,
      length: arrived ? 600 : 300 + duration + 1500,
      turn: goal.turn - turn,
      height: clamp(from.height, -3, 80),
      distance: clamp(from.distance, goal.distance * 0.7, goal.distance * 1.5),
    };
  }
  let eye = goal;
  if (!arrived) {
    const noMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const time = noMotion ? 1 : clamp((now - demonstration.start - 300) / demonstration.duration, 0, 1);
    const part = time * time * (3 - 2 * time); // starts and ends gently
    const between = (from, to) => from + (to - from) * part;
    eye = {
      turn: between(demonstration.turn, goal.turn),
      height: between(demonstration.height, goal.height),
      distance: between(demonstration.distance, goal.distance),
    };
  }
  solid.draw(fromPolar(eye, view.at), view.at, wholePhotoAngle());
}

/** The number of the wanted view, or of any other open one, that a photo from here would fulfil. */
function viewReached(view, here, now) {
  const longestAge = position.calm(now) ? 3200 : 1700;
  if (!here || here.age >= longestAge || taking || queue.length >= 12) return undefined;
  return fits(view, here) ? current : openViews().find((i) => fits(plan.views[i], here));
}

function showInstruction(now, view, here, reached) {
  if (note && now >= note.until) note = null;
  if (note) {
    show(note.headline, note.detail, note.sign);
    return;
  }
  if (taking) return;
  if (!plan.has_map) {
    show("Take photos from all sides", NO_MAP, "find");
    return;
  }
  const longestAge = position.sensorsFit > 0 ? 8000 : 4000;
  const [newSign, text] = reached ? ["ok", "Hold still"] : advice(view, here, longestAge, plan.object);
  const group = plan.groups[view.g];
  show(text, newSign === "find" ? "Looking for it" : `${group.name}: ${group.hint.toLowerCase()}`, newSign);
  speak(text);
}

/** Takes the photo by itself once the phone has been in a good place and calm for a moment. */
function releaseShutter(now, reached) {
  if (reached === undefined) {
    if (now - fitsUntil > 500) fitsSince = 0;
    return;
  }
  fitsUntil = now;
  if (!fitsSince) fitsSince = now;
  if (!position.calm(now)) movingUntil = now;
  const longEnough = now - fitsSince > 250;
  const calm = now - movingUntil > 150 || now - fitsSince > 1100; // some hands are never calm
  if (longEnough && calm) shoot(reached);
}

// ---------- sending photos ----------
// A light copy goes out at once, so that the answer comes fast. The full-size photo waits in the storage of the phone
// and follows when nothing else is going on.

let copyCanvas = null;
let copying = Promise.resolve();
const refused = new Set(); // full-size photos the computer did not want
let delivery = null; // set while full-size photos are being sent

/** One after the other: an unpacked photo needs about 50 MB, and many can be chosen from the library at once. */
function lightCopy(photo) {
  copying = copying.then(() => makeLightCopy(photo));
  return copying;
}

async function makeLightCopy(photo) {
  if (photo.type !== "image/jpeg") return photo; // the computer swaps a light copy only for a JPEG
  try {
    const image = await createImageBitmap(photo);
    copyCanvas ||= document.createElement("canvas");
    copyCanvas.width = image.width;
    copyCanvas.height = image.height;
    copyCanvas.getContext("2d").drawImage(image, 0, 0);
    image.close();
    const copy = await new Promise((resolve) => copyCanvas.toBlob(resolve, "image/jpeg", 0.7));
    return copy && copy.size > 200_000 && copy.size < photo.size * 0.75 ? copy : photo;
  } catch (error) {
    log({ lightCopy: String(error) });
    return photo;
  }
}

/** source: guided, frame or library. view: number of the wanted view or -1. near: rough position as text. */
async function submit(photo, source, view, near) {
  const entry = { blob: null, item, source, view, near, key: 0, light: false };
  queue.push(entry);
  showProgress();
  const copy = await lightCopy(photo);
  if (copy !== photo) {
    try {
      entry.key = Date.now() + Math.random();
      await savePhoto(entry.key, { blob: photo, item: entry.item, source, view, near, home });
      entry.light = true;
    } catch (error) {
      entry.key = 0;
      log({ savePhoto: String(error) });
    }
  }
  entry.blob = entry.light ? copy : photo;
  sendNext();
}

async function sendNext() {
  const entry = sending < 2 && queue.find((candidate) => candidate.blob && !candidate.busy);
  if (!entry) return;
  entry.busy = true;
  sending++;
  sendNext(); // perhaps there is room for a second one

  const view = entry.view >= 0 ? plan.views[entry.view] : null;
  const close = view && !view.wide;
  const options = { item: entry.item, stage: close ? "close" : "wide", source: entry.source };
  if (close) options.spot = `v${entry.view}`;
  if (entry.light) options.light = 1;
  if (entry.near) options.near = entry.near;
  let answer = null;
  let result = null;
  while (!result) {
    try {
      answer = await send("api/photo", options, entry.blob);
      result = await answer.json();
    } catch {
      showOffline(true);
      await wait(2500);
    }
  }
  showOffline(false);
  sending--;
  queue.splice(queue.indexOf(entry), 1);
  onTheWay.delete(entry.view);

  if (!entry.key && answer.status >= 500) {
    // the computer could not write. Photos without a light copy are not in the storage of the phone yet
    const { blob, item, source, view, near } = entry;
    entry.key = Date.now() + Math.random();
    await savePhoto(entry.key, { blob, item, source, view, near, home }).catch(() => (entry.key = 0));
  }
  if (entry.key) {
    if (answer.ok && !entry.light) {
      forget(entry.key); // the computer has the full-size photo already
    } else if (answer.ok) {
      saveName(entry.key, { item: entry.item, id: result.shot.id, home })
        .then(countWaiting)
        .catch(() => {});
    } else if (answer.status !== 404 && answer.status < 500) {
      forget(entry.key); // 404 = the computer does not know this item or this key. Then the photo stays here.
    }
  }
  if (entry.item === item) {
    if (!answer.ok) {
      const stays = entry.key && answer.status >= 500;
      tell(result.error || "That photo was not saved", stays ? "It waits on this phone. Reload the page to send it again." : "Take it again.", "find");
    } else {
      takeOver(result);
      if (result.shot.why === "blurry") {
        tell("That one was blurry", "Hold still a moment longer next time.", "find");
      } else if (!result.good && plan.has_map) {
        const hint = `I couldn't tell where it was taken from. Get more of the ${plan.object} into the picture.`;
        tell("Saved, but not placed", hint, "find");
      }
    }
  }
  showProgress();
  sendNext();
}

async function countWaiting() {
  waiting = (await nameKeys()).length - refused.size;
  showProgress();
}

/** After a reload: photos that were taken but not sent yet go back into the queue. */
async function recover() {
  try {
    const known = new Set(await nameKeys());
    for (const key of (await photoKeys()).filter((candidate) => !known.has(candidate))) {
      const photo = await getPhoto(key);
      if (photo.home !== home || !plan.items.includes(photo.item)) continue; // waits for the app with this data folder and item
      const copy = await lightCopy(photo.blob);
      queue.push({ ...photo, blob: copy, light: copy !== photo.blob, key });
      if (photo.item === item && photo.view >= 0) onTheWay.add(photo.view);
    }
    await countWaiting();
    sendNext();
  } catch (error) {
    log({ recover: String(error) });
  }
}

const nothingElseToDo = () => !queue.length && !taking && !(stream && openViews().length);

async function deliverFullSize() {
  if (delivery || !waiting || !nothingElseToDo()) return;
  delivery = new AbortController(); // the button Start stops a delivery that is going on
  try {
    while (nothingElseToDo()) {
      const key = (await nameKeys()).find((candidate) => !refused.has(candidate));
      if (key === undefined) break;
      const { home: from, ...name } = await getName(key);
      if (from !== home) {
        refused.add(key); // belongs to another data folder of the app, waits until that one is used again
        await countWaiting();
        continue;
      }
      const photo = await getPhoto(key);
      if (photo) {
        const address = `${home}api/original?${new URLSearchParams(name)}`;
        const answer = await fetch(address, { method: "POST", body: photo.blob, signal: delivery.signal });
        const result = (await answer.json()).ok;
        if (result !== "swapped" && result !== "already here") {
          refused.add(key);
          log({ original: name, answer: result || answer.status });
          await countWaiting();
          continue;
        }
      }
      await forget(key);
      await countWaiting();
    }
  } catch {
    await wait(2500);
  }
  delivery = null;
}

// ---------- camera ----------

// Phones with several lenses offer them under different names, in the language of the phone. Wanted is the plain main
// camera at the back: the combined ones change the lens by themselves, and then the size of the picture is wrong.
const FRONT = /front|vorder|avant|delantera|frontal|anterior|truedepth|facetime/;
const SEVERAL_LENSES = /ultra|dual|doppel|doble|double|triple|dreifach|tele|wide|weit|angular|angle/;

let imageCapture = null; // takes real photos where the browser can do it, else a video frame has to do
let photoSize = null;
let photoReported = false;

async function openCamera(deviceId) {
  if (stream) stream.getTracks().forEach((track) => track.stop());
  const which = deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: "environment" } };
  const opened = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { ...which, width: { ideal: 4032 }, height: { ideal: 3024 } },
  });
  const track = opened.getVideoTracks()[0];
  $("#video").srcObject = opened;
  await $("#video")
    .play()
    .catch(() => {});

  imageCapture = null;
  photoSize = null;
  photoReported = false;
  if ("ImageCapture" in window) {
    try {
      imageCapture = new ImageCapture(track);
      const can = await imageCapture.getPhotoCapabilities();
      if (can.imageWidth?.max) photoSize = { imageWidth: can.imageWidth.max, imageHeight: can.imageHeight.max };
    } catch (error) {
      log({ photoCapabilities: String(error) });
    }
  }
  track.onended = () => {
    stop();
    show("The camera stopped", "Tap Start to carry on.");
  };
  stream = opened;
  const { width, height } = track.getSettings();
  log({ camera: track.label, video: [width, height], realPhotos: Boolean(imageCapture) });
  return track;
}

function setAspect() {
  const video = $("#video");
  if (!video.videoWidth) return;
  photoAspect = Number((video.videoWidth / video.videoHeight).toFixed(4));
  document.documentElement.style.setProperty("--aspect", photoAspect);
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia) {
    show(
      "This page can't use the camera here",
      "Take the photos with the camera app, then tap Use photos from the library.",
    );
    return;
  }
  $("#start").disabled = true;
  delivery?.abort();
  // iPhones ask for permission to use the motion sensors, and only right after a tap
  const permissions = [window.DeviceOrientationEvent, window.DeviceMotionEvent].map((sensor) =>
    sensor?.requestPermission ? sensor.requestPermission().catch((error) => String(error)) : "not needed",
  );
  beep();
  try {
    log({ motionSensors: await Promise.all(permissions) });
    position.listen();
    const track = await openCamera();
    const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(
      (device) => device.kind === "videoinput" && device.label && !FRONT.test(device.label.toLowerCase()),
    );
    const plain = cameras.find((device) => !SEVERAL_LENSES.test(device.label.toLowerCase()));
    if (plain && plain.label !== track.label) await openCamera(plain.deviceId);
    setAspect();
    $("#stage").classList.remove("idle");
    $("#start-buttons").hidden = true;
    $("#controls").hidden = false;
    $("#shoot").disabled = false;
    showProgress();
    if (plan.has_map) {
      watch(0);
      watch(450);
    }
    setTimeout(() => {
      const { turns, quarter, quarterError, pictureTurn, sensorsFit } = position;
      log({ sensorReports: turns.length, quarter, quarterError, pictureTurn, sensorsFit });
    }, 25000);
  } catch (error) {
    log({ camera: String(error) });
    stop();
    if (error.name === "NotAllowedError") {
      show("The browser may not use the camera on this page", "Allow it when asked, or use photos from the library.");
    } else {
      show("The camera didn't open", "Close other camera apps and tap Start again.");
    }
  }
  $("#start").disabled = false;
  keepScreenOn();
}

function stop() {
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  position.forget();
  $("#stage").classList.add("idle");
  $("#start-buttons").hidden = false;
  $("#controls").hidden = true;
  showProgress();
}

function keepScreenOn() {
  navigator.wakeLock?.request("screen").catch(() => {});
}

let sound = null;
function beep() {
  try {
    sound ||= new (window.AudioContext || window.webkitAudioContext)();
    sound.resume();
    for (const [pitch, delay] of [
      [880, 0],
      [1320, 0.09],
    ]) {
      const tone = sound.createOscillator();
      const volume = sound.createGain();
      const start = sound.currentTime + delay;
      tone.frequency.value = pitch;
      volume.gain.setValueAtTime(0.12, start);
      volume.gain.exponentialRampToValueAtTime(0.001, start + 0.12);
      tone.connect(volume).connect(sound.destination);
      tone.start(start);
      tone.stop(start + 0.13);
    }
  } catch {
    // no sound: the flash on the screen is enough
  }
}

/** One photo in full size, or a frame of the video if the browser cannot take photos. */
async function takePhoto() {
  if (imageCapture) {
    for (const size of [photoSize, undefined]) {
      try {
        const photo = size ? imageCapture.takePhoto(size) : imageCapture.takePhoto();
        const tooLate = wait(7000).then(() => {
          throw Error("timeout");
        });
        return await Promise.race([photo, tooLate]);
      } catch (error) {
        log({ takePhoto: String(error), size: size || null });
      }
    }
  }
  imageCapture = null;
  const video = $("#video");
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.95));
}

/** Takes a photo for this view. Without a number, for whichever open view it fits. */
async function shoot(view) {
  if (taking || !stream) return;
  taking = true;
  $("#shoot").disabled = true;
  const here = position.now();
  try {
    const photo = await takePhoto();
    if (!photo) throw Error("empty photo");
    const flash = $("#flash");
    flash.classList.remove("on");
    void flash.offsetWidth; // makes the browser start the flash from the beginning
    flash.classList.add("on");
    beep();
    if (view === undefined && here) view = openViews().find((i) => fits(plan.views[i], here));
    if (view >= 0) {
      onTheWay.add(view);
      noteDirection(plan.views[view]);
    }
    if (!photoReported) {
      photoReported = true;
      createImageBitmap(photo).then((image) => {
        const kilobytes = Math.round(photo.size / 1024);
        log({ photo: [image.width, image.height], kilobytes, by: imageCapture ? "takePhoto" : "video frame" });
        image.close();
      });
    }
    note = { headline: "Got it", detail: "", sign: "ok", until: performance.now() + 650 };
    fitsSince = 0;
    submit(photo, imageCapture ? "guided" : "frame", view ?? -1, placeAsText(here));
  } catch (error) {
    log({ shoot: String(error) });
    tell("That photo didn't work", "Try again.", "find");
  }
  taking = false;
  $("#shoot").disabled = !stream;
}

/** Remembers which way round the person walks. */
function noteDirection(view) {
  if (!view.wide) return;
  const turn = toPolar(view.eye, view.at).turn;
  if (lastTurn !== null) {
    const step = wrapAngle(turn - lastTurn);
    if (Math.abs(step) > 4 && Math.abs(step) < 60) direction = step > 0 ? 1 : -1;
  }
  lastTurn = turn;
}

// ---------- buttons ----------

function chooseItem(chosen) {
  if (item === chosen) return;
  item = chosen;
  stored.item = chosen;
  state = null;
  current = -1;
  lastTurn = null;
  position.forget();
  onTheWay = new Set(queue.filter((entry) => entry.item === item).map((entry) => entry.view));
  show("Loading");
  showProgress();
  askState();
}

function makeItemButtons() {
  if (plan.items.length < 2) return;
  for (const name of plan.items) {
    const button = document.createElement("button");
    button.dataset.item = name;
    button.textContent = title(name);
    button.onclick = () => chooseItem(name);
    $("#items").append(button);
  }
}

$("#start").onclick = start;
$("#shoot").onclick = () => shoot();
$("#model").onclick = () => stream && $("#stage").classList.toggle("swapped");
$("#library").onclick = () => $("#files").click();
$("#files").onchange = (event) => {
  const byTime = (a, b) =>
    a.lastModified - b.lastModified || a.name.localeCompare(b.name, undefined, { numeric: true });
  const files = [...event.target.files].sort(byTime);
  files.forEach((file) => submit(file, "library", -1));
  if (files.length) tell(`Sending ${plural(files.length, "photo")}`, "Keep this page open.");
  event.target.value = "";
};
$("#skip").onclick = () => {
  if (current < 0) return;
  change("api/skip", { view: current, on: 1 });
  tell("Skipped", "Here is the next one.", "ok", 1100);
};
$("#remove").onclick = () => {
  const id = state?.last;
  if (!id) return;
  const button = $("#remove");
  const reset = () => {
    delete button.dataset.sure;
    button.textContent = "Remove last";
  };
  if (button.dataset.sure) {
    reset();
    change("api/use", { id, on: 0 });
    tell("Removed", "It is kept in the not-used folder.", "ok", 1600);
  } else {
    button.dataset.sure = 1;
    button.textContent = "Tap again to remove";
    setTimeout(reset, 2600);
  }
};
$("#voice").onclick = () => {
  voice = !voice;
  $("#voice").setAttribute("aria-pressed", voice);
  spoken = "";
  spokenAt = 0;
  if (voice) speak("Voice on");
};
$("#video").addEventListener("resize", setAspect);
$("#video").addEventListener("loadedmetadata", setAspect);
document.addEventListener("visibilitychange", () => {
  if (document.hidden || !plan) return;
  askState();
  if (!stream) return;
  if (stream.getVideoTracks()[0].readyState === "ended") openCamera().catch(stop);
  keepScreenOn();
});
addEventListener("beforeunload", (event) => {
  if (queue.length) event.preventDefault();
});

// ---------- start of the page ----------

while (!model) {
  try {
    plan = await (await fetch(`${home}api/plan`)).json();
    model = await loadModel(`${home}api/model`);
  } catch (error) {
    showOffline(true);
    log({ load: String(error) });
    await wait(2000);
  }
}
showOffline(false);
scale = plan.distance / 850;
longSideAngle = plan.long_side_angle * DEG;
position = new Position(scale);
item = plan.items.includes(stored.item) ? stored.item : plan.items[0];
makeItemButtons();
solid = new Scene($("#solid"), model, scale, false);
outline = new Scene($("#outline"), model, scale, true);
$("#start").disabled = false;
await askState();
recover();
setInterval(askState, 4000);
setInterval(deliverFullSize, 3000);
requestAnimationFrame(animate);
