/*
Loading card and progress bars, driven by real progress: bytes while files load, stages while the planner works.
Each operation lists its stages in order; the bar moves through them and never goes back.
*/
import { itemAt } from "./strict.mjs";
import { requireElement } from "./crash.mjs";

export const PERCENT = 100;

export const STAGE_LABEL = Object.freeze({
  runtime: "Runtime",
  packages: "numpy/scipy",
  planner: "Planner ready",
  data: "Resort data",
  terrain: "Terrain",
  joins: "Judging joining routes",
  runs: "Draping slopes",
  classify: "Classifying slopes",
  lifts: "Building lifts",
  network: "Building the network",
  fields: "Computing run fields",
  candidates: "Evaluating candidates",
  rounds: "Building systems",
  connect: "Connecting resorts",
  landscape: "Downloading forests and lakes",
  signs: "Planning signposts and earthwork",
  pistes: "Laying pistes and trees",
  view: "Drawing lifts, flying in",
  tiles: "Grading the terrain",
});
// Owner rule: a loading step's label has at most this many words, so every step reads at a glance.
const MOST_STAGE_WORDS = 5;
const longLabels = Object.entries(STAGE_LABEL).filter(([, label]) => label.split(/\s+/u).length > MOST_STAGE_WORDS);
if (longLabels.length > 0) {
  throw new Error(
    `loading steps of more than ${String(MOST_STAGE_WORDS)} words: ${longLabels.map(([stage]) => stage).join(", ")}`,
  );
} else if (longLabels.length === 0) {
  // Every step reads at a glance.
} else {
  throw new Error("unreachable: some loading steps are long or none");
}

/**
 * A progress stage the planner, the workers and the downloads report.
 * @typedef {keyof typeof STAGE_LABEL} Stage
 */

/**
 * The stages of booting.
 * @type {readonly Stage[]}
 */
export const BOOT_STAGES = ["runtime", "packages", "planner"];
/**
 * The stages the planner reports while it derives the design: classifying slopes, building lifts and the network.
 * @type {readonly Stage[]}
 */
export const DERIVE_STAGES = ["classify", "lifts", "network"];
/**
 * The stages of loading resorts or a design: the downloads, then draping the slopes and deriving the design.
 * @type {readonly Stage[]}
 */
export const LOAD_STAGES = ["data", "terrain", "joins", "runs", ...DERIVE_STAGES];
/**
 * The stages of a lasso tool, which works on the loaded terrain only and so downloads nothing.
 * @type {Readonly<Record<"connect" | "extend", readonly Stage[]>>}
 */
export const LASSO_STAGES = Object.freeze({
  connect: ["connect"],
  extend: ["fields", "candidates", "rounds"],
});
/**
 * The stages of growing the terrain at an edge: its download, then deriving the design on the grown terrain.
 * @type {readonly Stage[]}
 */
export const GROW_STAGES = ["terrain", ...DERIVE_STAGES];
/**
 * The stages of entering the ski scene: its landscape's download, then the planner's signs and earthwork, then the parts of the scene, which load at once and are listed in the order they finish: its pistes with its trees, rocks and snow cannons, its models with the camera's flight to the guest, and last, the longest, its graded terrain tiles with the forest floor.
 * @type {readonly Stage[]}
 */
export const SKI_STAGES = ["landscape", "signs", "pistes", "view", "tiles"];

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
 * @property {boolean} isStarted - whether its first bytes arrived, and with them its response headers, which fix its size or leave it unknown for good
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
  } else if (file.total === 0) {
    return 0;
  } else if (file.total !== 0) {
    return Math.min(file.received, file.total) / file.total;
  } else {
    throw new Error("unreachable: a file is done, of unknown size or under way");
  }
};

/**
 * The weight a file of unknown size takes in its stage: the mean size of the files whose size is known, and an equal weight while no size is known; read once per report, so a report stays linear in the files.
 * @param {readonly FileBytes[]} files - the stage's files
 * @returns {number} the weight, positive
 */
const unsizedWeight = (files) => {
  const sized = files.filter((file) => file.total > 0);
  if (sized.length > 0) {
    return sized.reduce((sum, file) => sum + file.total, 0) / sized.length;
  } else if (sized.length === 0) {
    return 1;
  } else {
    throw new Error("unreachable: some file has a size or none has");
  }
};

/**
 * The weight of one file in its stage: its size where known, else the weight of a file of unknown size.
 * @param {FileBytes} file - the file
 * @param {number} unsized - the weight of a file of unknown size
 * @returns {number} the weight, positive
 */
const fileWeight = (file, unsized) => {
  if (file.total > 0) {
    return file.total;
  } else if (file.total <= 0) {
    return unsized;
  } else {
    throw new Error("unreachable: a file has a size or not");
  }
};

/**
 * The percentage of a stage that downloads several files at once: every file holds the share of the stage its bytes have of all the stage's bytes, filled by its real bytes; a file of unknown size (a compressed body, whose Content-Length counts other bytes than the reader) weighs as much as the mean sized file and fills only once it is complete. The weights are fixed once every file has started, so the stage moves only from then on and never goes back, and it is full once every file has arrived whole.
 * @param {readonly FileBytes[]} files - the stage's files
 */
const filesPct = (files) => {
  const isEmpty = files.length === 0;
  const isWeighed = files.every((file) => file.isStarted || file.isDone);
  if (isEmpty) {
    return PERCENT;
  } else if (!isWeighed) {
    return 0;
  } else if (isWeighed) {
    const unsized = unsizedWeight(files);
    const weights = files.map((file) => fileWeight(file, unsized));
    const arrived = files.reduce((sum, file, position) => sum + itemAt(weights, position) * fileShare(file), 0);
    return (PERCENT * arrived) / weights.reduce((sum, weight) => sum + weight, 0);
  } else {
    throw new Error("unreachable: a stage has no files, files still to start or all weighed");
  }
};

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
  const files = Array.from({ length: count }, () => ({ received: 0, total: 0, isStarted: false, isDone: false }));
  report(filesPct(files));
  return {
    onBytes: (file) => (received, total) => {
      const entry = itemAt(files, file);
      entry.received = received;
      entry.total = total;
      entry.isStarted = true;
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
    } else if (position > current) {
      // A stage still to come is a plain step.
    } else {
      throw new Error("unreachable: a stage comes before, at or after the active one");
    }
    return item;
  });

/**
 * The bar's value and furthest step reached after one report; neither ever goes back.
 * @param {readonly Stage[]} stages - the operation's stages
 * @param {{value: number, reached: number}} bar - the value and the furthest step so far
 * @param {Stage} stage - the reported stage
 * @param {number} pct - its percentage
 * @returns {{value: number, reached: number}} the value and the furthest step after the report
 */
export const advanced = (stages, bar, stage, pct) => {
  // A known stage outside this operation's list belongs to a re-derivation inside it and moves no bar.
  const position = stages.indexOf(stage);
  if (position === -1) {
    return bar;
  } else if (position !== -1) {
    return {
      value: Math.max(bar.value, (position + Math.min(PERCENT, pct) / PERCENT) / stages.length),
      // A complete stage counts its step as done.
      reached: Math.max(bar.reached, position + Number(pct >= PERCENT)),
    };
  } else {
    throw new Error("unreachable: a stage belongs to the operation or not");
  }
};

/**
 * A progress bar over a fixed stage list.
 * @param {HTMLElement} element - holds [data-steps], a <progress> and [data-slow]
 * @returns {{start: (list: readonly Stage[]) => void, update: (stage: string, pct: number) => void, slow: () => void, finish: () => void}} the bar's operations
 */
export const createProgress = (element) => {
  /**
   * The operation's number on this bar, its stages, the bar's value and the furthest step reached; neither ever goes back within one operation.
   * @type {{operation: number, stages: ReadonlyArray<Stage>, value: number, reached: number}}
   */
  const run = { operation: 0, stages: [], value: 0, reached: 0 };
  const bar = requireElement(element, "progress", HTMLProgressElement);
  const steps = requireElement(element, "[data-steps]", HTMLElement);
  const slow = requireElement(element, "[data-slow]", HTMLElement);
  return {
    start(list) {
      // Each operation is numbered on the card, so the end-to-end tests tell apart two operations that follow each other within one frame, as when leaving 🏂 Ski by a search ends the scene's loading and starts the search's.
      run.operation += 1;
      element.dataset["operation"] = String(run.operation);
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
      } else if (isStage(stage)) {
        const next = advanced(run.stages, run, stage, pct);
        run.value = next.value;
        run.reached = next.reached;
        bar.value = run.value;
        steps.replaceChildren(...stepItems(run.stages, run.reached));
      } else {
        throw new Error("unreachable: a progress stage is known or not");
      }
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
