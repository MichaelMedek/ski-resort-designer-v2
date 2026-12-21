/*
Loading card and progress bars, driven by real progress: bytes while files load, stages while the planner works.
Each operation lists its stages in order; the bar moves through them and never goes back.
*/
import { itemAt } from "./strict.mjs";
import { requireElement } from "./crash.mjs";

const PERCENT = 100;

export const STAGE_LABEL = Object.freeze({
  runtime: "Runtime",
  packages: "numpy/scipy",
  planner: "Planner ready",
  data: "Resort data",
  cells: "Nearby lifts and runs",
  terrain: "Terrain",
  runs: "Draping slopes",
  classify: "Classifying slopes",
  lifts: "Building lifts",
  network: "Building the network",
  fields: "Computing run fields",
  candidates: "Evaluating candidates",
  rounds: "Building systems",
  connect: "Connecting resorts",
});

/**
 * A progress stage the planner, the workers and the downloads report.
 * @typedef {keyof typeof STAGE_LABEL} Stage
 */

/**
 * The stages the app reports itself (runtime and data downloads); every other stage is one of the planner's progress
 * stages, which a unit test checks against the planner's enum both ways.
 * @type {readonly Stage[]}
 */
export const CLIENT_STAGES = ["runtime", "packages", "planner", "data", "cells", "terrain"];

/**
 * The stages of booting.
 * @type {readonly Stage[]}
 */
export const BOOT_STAGES = ["runtime", "packages", "planner"];
/**
 * The stages of loading resorts or a design.
 * @type {readonly Stage[]}
 */
export const LOAD_STAGES = ["data", "cells", "terrain", "runs", "classify", "lifts", "network"];
/**
 * An extension beyond the loaded terrain downloads it first; any other action that needs terrain shows that alone.
 * @type {Readonly<Record<"connect" | "extend", readonly Stage[]>>}
 */
export const LASSO_STAGES = Object.freeze({
  connect: ["terrain", "connect"],
  extend: ["terrain", "fields", "candidates", "rounds"],
});
/**
 * The stages of a terrain download alone.
 * @type {readonly Stage[]}
 */
export const TERRAIN_STAGES = ["terrain"];

/**
 * Whether a reported stage name is a known stage.
 * @param {string} stage - the reported name
 * @returns {stage is Stage} true for a stage of the label table
 */
const isStage = (stage) => Object.hasOwn(STAGE_LABEL, stage);

/**
 * The bytes of one file of a download stage.
 * @typedef {object} FileBytes
 * @property {number} received - decoded bytes so far
 * @property {number} total - its decoded size, 0 while unknown (never known for a compressed body, whose Content-Length counts other bytes)
 * @property {boolean} isDone - whether it is complete
 */

/**
 * The share of one file that has arrived: its received bytes of its size, or nothing until it is complete while its size is unknown.
 * @param {FileBytes} file - the file
 * @returns {number} the share, from 0 to 1
 */
const fileShare = (file) => {
  if (file.isDone) {
    return 1;
  }
  if (file.total === 0) {
    return 0;
  }
  return Math.min(file.received, file.total) / file.total;
};

/**
 * The percentage of a stage that downloads several files at once: every file holds an equal share of the stage, filled by its real bytes. A share never shrinks, since a file's received bytes only grow and its size, once known, stays, so the bar only advances, and it is full once every file has arrived whole.
 * @param {readonly FileBytes[]} files - the stage's files
 * @returns {number} the percentage
 */
const filesPct = (files) =>
  files.length === 0 ? PERCENT : (PERCENT * files.reduce((sum, file) => sum + fileShare(file), 0)) / files.length;

/**
 * The byte progress of a stage that downloads the given number of files at once; it reports the whole stage, which its files fill by their real bytes.
 * @param {number} count - the number of files
 * @param {(pct: number) => void} report - receives the stage's percentage
 * @returns {{onBytes: (file: number) => (received: number, total: number) => void, complete: (file: number) => void}} the byte callback of each file and its completion
 */
export const stageBytes = (count, report) => {
  /**
   * @type {FileBytes[]}
   */
  const files = Array.from({ length: count }, () => ({ received: 0, total: 0, isDone: false }));
  report(filesPct(files));
  return {
    onBytes: (file) => (received, total) => {
      const entry = itemAt(files, file);
      entry.received = received;
      entry.total = total;
      report(filesPct(files));
    },
    complete: (file) => {
      itemAt(files, file).isDone = true;
      report(filesPct(files));
    },
  };
};

/**
 * The step list of a stage list, with the stages before `current` done and `current` active.
 * @param {readonly Stage[]} stages - the operation's stages
 * @param {number} current - index of the active stage
 * @returns {HTMLLIElement[]} one list item per stage
 */
const stepItems = (stages, current) =>
  stages.map((stage, position) => {
    const item = document.createElement("li");
    item.textContent = STAGE_LABEL[stage];
    if (position < current) {
      item.className = "done";
    } else if (position === current) {
      item.className = "active";
    }
    return item;
  });

/**
 * A progress bar over a fixed stage list.
 * @param {HTMLElement} element - holds [data-steps], a <progress> and [data-slow]
 * @returns {{start: (list: readonly Stage[]) => void, update: (stage: string, pct: number) => void, slow: () => void, finish: () => void}} the bar's operations
 */
export const createProgress = (element) => {
  /**
   * The operation's stages, the bar's value and the furthest step reached; neither ever goes back.
   * @type {{stages: ReadonlyArray<Stage>, value: number, reached: number}}
   */
  const run = { stages: [], value: 0, reached: 0 };
  const bar = requireElement(element, "progress", HTMLProgressElement);
  const steps = requireElement(element, "[data-steps]", HTMLElement);
  const slow = requireElement(element, "[data-slow]", HTMLElement);
  return {
    start(list) {
      run.stages = list;
      run.value = 0;
      run.reached = 0;
      bar.value = 0;
      slow.hidden = true;
      element.hidden = false;
      steps.replaceChildren(...stepItems(run.stages, 0));
    },
    update(stage, pct) {
      if (!isStage(stage)) {
        throw new Error(`unknown progress stage ${stage}`);
      }
      // A known stage outside this operation's list belongs to a re-derivation inside it and moves no bar.
      const position = run.stages.indexOf(stage);
      if (position === -1) {
        return;
      }
      run.value = Math.max(run.value, (position + Math.min(PERCENT, pct) / PERCENT) / run.stages.length);
      bar.value = run.value;
      run.reached = Math.max(run.reached, pct >= PERCENT ? position + 1 : position);
      steps.replaceChildren(...stepItems(run.stages, run.reached));
    },
    slow() {
      slow.hidden = false;
    },
    finish() {
      bar.value = 1;
      element.hidden = true;
    },
  };
};
