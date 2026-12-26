/* Spreads a list of jobs over several processors and writes the result. Not a program, the others load it. */
"use strict";
const fs = require("fs");
const path = require("path");
const { Worker, isMainThread, parentPort, workerData } = require("worker_threads");

const OUT = path.join(__dirname, "..", "..", "..", "out", "simulate"); // git ignores this folder

/**
 * Calls work(job) for every job in worker threads that load the same file again, then done(answers, seconds).
 * The answers have the order of the jobs. The number of threads is the last word of the command line, or 2.
 */
function inWorkers(file, jobs, work, done) {
  if (!isMainThread) {
    parentPort.on("message", (i) => parentPort.postMessage([i, work(workerData[i])]));
    return;
  }
  const threads = Math.min(jobs.length, Number(process.argv.at(-1)) || 2);
  const started = Date.now();
  const answers = new Array(jobs.length);
  let [next, finished] = [0, 0];
  for (let t = 0; t < threads; t++) {
    const worker = new Worker(file, { workerData: jobs });
    const giveWork = () => (next < jobs.length ? worker.postMessage(next++) : worker.terminate());
    worker.on("message", ([i, answer]) => {
      answers[i] = answer;
      giveWork();
      if (++finished === jobs.length) done(answers, ((Date.now() - started) / 1000).toFixed(0));
    });
    worker.on("error", (error) => {
      throw error;
    });
    giveWork();
  }
}

function writeResult(name, content) {
  fs.mkdirSync(OUT, { recursive: true });
  fs.writeFileSync(path.join(OUT, name), JSON.stringify(content) + "\n");
}

/** A result of an earlier step: the fresh one from out/simulate if there is one, otherwise the one in results/ */
function readResult(name) {
  const fresh = path.join(OUT, name);
  return JSON.parse(fs.readFileSync(fs.existsSync(fresh) ? fresh : path.join(__dirname, "results", name), "utf8"));
}

module.exports = { inWorkers, writeResult, readResult, OUT };
