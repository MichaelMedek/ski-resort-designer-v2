/*
The route pool's scheduling, free of workers, so node --test drives it with simulated route workers: the memory budget that admits route workers and sets how deep the ski scene's terrain tiles go, the hand-out of a batch's route jobs with acknowledged withdrawals, and the gate a route worker passes each job through.
A job belongs to exactly one worker at a time: it is handed out once, and handed out again only after the route worker holding it confirmed that it withdrew the job before starting it; a job that started first answers with its result, so every job is routed once and answered once.
*/
import { defined, itemAt, unreachable } from "./strict.mjs";
import { SKI_TERRAIN_ZOOMS } from "./drape.mjs";

// Route jobs queued ahead in each route worker (CHOICE architecture): while the planner computes a job of its own it handles no message, so every route worker holds jobs to start on meanwhile; an idle worker claims queued jobs that have not started, so a deep queue never leaves the tail of a batch waiting on one worker.
export const JOBS_AHEAD = 3;
// The memory budget of the route workers, evaluated again with every terrain window they receive: each costs its booted Pyodide runtime with numpy, scipy and the planner plus the working set of the longest route job a sketch may ask for, 0.6 GiB (MEAS: renderer memory 443-471 MiB above the page after a route worker boots, and 134-167 MiB more after a route_path job on the longest learning run, Hochzeiger's Panorama-Abfahrt), plus four copies of its terrain window (MEAS: 4.1 times the window's bytes, fitted over windows of 1.7, 18.6 and 74.2 MiB; the structured clone the message delivers, the to_py copy and the numpy copy of the glue, and the replaced window while the new one is built, in a WebAssembly heap that never shrinks); together they may take half the device memory the browser reports (CHOICE architecture); a browser may round or clamp that report, and one that reports none is taken as a 4 GiB device, the smallest common one (CHOICE).
const ROUTE_WORKER_GIB = 0.6;
const WINDOW_COPIES = 4;
const BYTES_PER_GIB = 1_073_741_824;
const MEMORY_SHARE = 0.5;
const ASSUMED_DEVICE_GIB = 4;
// The same budget holds the ski scene at its deeper terrain zoom or not: the tab's memory in the scene at that zoom, 3 GiB (MEAS: footprint of the renderer and GPU processes 3008-3175 MiB at its peak while Ischgl's scene loads at a lift's bottom, 2907-3117 MiB once loaded, 1789-2001 MiB above the page before, in headless Chrome at 1600 × 1000 px without route workers, which the budget admits on their own; the shallower zoom takes the same within that spread).
const SKI_DEEP_SCENE_GIB = 3;
// The planner itself as the claimant of a job a route worker holds.
const PLANNER = "planner";

/**
 * The one reply of a route worker to a request: its result, or, for a route job it was asked to withdraw before the job started, the confirmation that it never runs it.
 * @typedef {{kind: "result", result: unknown} | {kind: "withdrawn"}} MemberReply
 */
/**
 * One route worker as a batch sees it.
 * @typedef {object} Lane
 * @property {() => boolean} isReady - whether it has booted
 * @property {(argsJson: string, onReply: (reply: MemberReply) => void) => number} send - send it a route job; returns the request id, and onReply receives the job's one reply
 * @property {(requestId: number) => void} withdraw - ask it to withdraw a job it holds
 */
/**
 * A job of a batch queued in a route worker.
 * @typedef {object} QueuedJob
 * @property {number} position - the job's position in the batch
 * @property {number} requestId - the id of its request
 * @property {Claimant | null} claimant - the worker that claimed the job, which its route worker was asked to withdraw, null while nobody did
 */
/**
 * A worker that claims a job another route worker holds: a route worker, or the planner itself.
 * @typedef {Lane | typeof PLANNER} Claimant
 */
/**
 * A route batch while the pool answers it.
 * @typedef {object} BatchRun
 * @property {string[]} jobs - the jobs as JSON argument strings
 * @property {(done: number) => void} tick - report the number of answered jobs
 * @property {string[]} answers - the answers in job order, empty while unanswered
 * @property {number} taken - jobs handed out for the first time
 * @property {number | null} claimed - the job the planner claimed once its route worker confirmed the withdrawal, for the planner to route; it holds one claim at a time
 * @property {Set<Claimant>} claimants - the workers whose claim is not confirmed or overtaken by the job's result yet
 * @property {number} done - jobs answered
 * @property {boolean} isPlannerScheduled - whether the planner is due to route a job in the next task
 * @property {(answers: string[]) => void} resolve - complete the batch
 * @property {readonly Lane[]} lanes - the route workers
 * @property {Map<Lane, QueuedJob[]>} queues - the open jobs of each route worker, in the order it runs them
 * @property {(argsJson: string) => string} route - the planner routes one job itself
 * @property {(task: () => void) => void} schedule - run a task after the messages that arrived meanwhile
 */

/**
 * The device memory the browser reports, and a 4 GiB device for one that reports none.
 * @param {object} host - the browser's navigator
 * @returns {number} the device memory in GiB
 */
export const deviceGib = (host) => {
  if (!("deviceMemory" in host)) {
    return ASSUMED_DEVICE_GIB;
  } else if (typeof host.deviceMemory !== "number") {
    throw new TypeError(`navigator.deviceMemory is ${String(host.deviceMemory)}, no number`);
  } else if (typeof host.deviceMemory === "number") {
    return host.deviceMemory;
  } else {
    throw new Error("unreachable: a browser reports its device memory or not");
  }
};

/**
 * The memory the app may take on a device.
 * @param {number} memoryGib - the device memory in GiB
 * @returns {number} the budget in GiB
 */
const budgetGib = (memoryGib) => MEMORY_SHARE * memoryGib;

/**
 * The zoom of the ski scene's deepest terrain tiles on a device: the deeper one where the memory budget holds its scene, else the shallower.
 * @param {number} memoryGib - the device memory in GiB
 * @returns {number} the zoom
 */
export const skiTerrainZoom = (memoryGib) => {
  const holds = budgetGib(memoryGib) >= SKI_DEEP_SCENE_GIB;
  if (holds) {
    return SKI_TERRAIN_ZOOMS.deep;
  } else if (!holds) {
    return SKI_TERRAIN_ZOOMS.shallow;
  } else {
    throw unreachable(holds);
  }
};

/**
 * The memory one route worker takes with the largest terrain window its heap held.
 * @param {number} heapBytes - the bytes of that window, 0 without one
 * @returns {number} its memory in GiB
 */
const workerGib = (heapBytes) => ROUTE_WORKER_GIB + (WINDOW_COPIES * heapBytes) / BYTES_PER_GIB;

/**
 * The route pool the memory budget admits with a new terrain window: one route worker per further logical core at most, the running ones first, each at the largest window its heap held including the new one (a WebAssembly heap never shrinks), then new ones at the new window alone. So a design with less terrain than the one before gets back the route workers a larger window retired, while the surviving heaps keep their size.
 * @param {object} device - the device, the running route workers and the window
 * @param {number} device.cores - the logical cores
 * @param {number} device.memoryGib - the device memory in GiB
 * @param {readonly number[]} device.heaps - the bytes of the largest window each running route worker held, in pool order
 * @param {number} device.windowBytes - the bytes of the new window, 0 without one
 * @returns {{kept: number, added: number}} how many running route workers stay, the first ones, and how many new ones start
 */
export const admittedPool = ({ cores, memoryGib, heaps, windowBytes }) => {
  const budget = budgetGib(memoryGib);
  const slots = Math.max(0, cores - 1);
  const used = { gib: 0, kept: 0, added: 0 };
  for (const heap of heaps) {
    const cost = workerGib(Math.max(heap, windowBytes));
    const isFull = used.kept === slots || used.gib + cost > budget;
    if (isFull) {
      break;
    } else if (!isFull) {
      used.gib += cost;
      used.kept += 1;
    } else {
      throw new Error("unreachable: the pool is full or not");
    }
  }
  const fresh = workerGib(windowBytes);
  while (used.kept + used.added < slots && used.gib + fresh <= budget) {
    used.gib += fresh;
    used.added += 1;
  }
  return { kept: used.kept, added: used.added };
};

/**
 * The open jobs of one route worker in a batch.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker
 * @returns {QueuedJob[]} its open jobs, in the order it runs them
 */
const queueOf = (batch, lane) =>
  defined(batch.queues.get(lane), "a route worker outside the pool took part in a batch");

/**
 * The open jobs of a route worker that are still its own: those no other worker claimed.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker
 * @returns {QueuedJob[]} its own open jobs, in the order it runs them
 */
const ownJobs = (batch, lane) => queueOf(batch, lane).filter((queued) => queued.claimant === null);

/**
 * The next job never handed out.
 * @param {BatchRun} batch - the batch
 * @returns {number | null} the position of the job, null when every job was handed out
 */
const freeJob = (batch) => {
  if (batch.taken === batch.jobs.length) {
    return null;
  } else if (batch.taken !== batch.jobs.length) {
    const position = batch.taken;
    batch.taken += 1;
    return position;
  } else {
    throw new Error("unreachable: every job was handed out or not");
  }
};

/**
 * Record one answer of a batch; each job is answered once, by the one worker that owns it.
 * @param {BatchRun} batch - the batch
 * @param {number} position - the position of the job
 * @param {string} text - its JSON answer
 */
const finish = (batch, position, text) => {
  if (itemAt(batch.answers, position) !== "") {
    throw new Error(`route job ${String(position)} was answered twice`);
  } else if (itemAt(batch.answers, position) === "") {
    batch.answers[position] = text;
    batch.done += 1;
    batch.tick(batch.done);
    if (batch.done === batch.jobs.length) {
      batch.resolve(batch.answers);
    } else if (batch.done !== batch.jobs.length) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  } else {
    throw new Error("unreachable: a job is answered already or not");
  }
};

/**
 * Claim a job for a worker whose queue holds the given number of jobs, once every job was handed out: the route worker with the longest queue of its own jobs, at least two longer, is asked to withdraw the last of them, which has not started while a job runs before it, so the queues end level instead of passing jobs back and forth. The job stays the route worker's until it confirms the withdrawal; if it started the job first, the job's result answers it instead. A worker holds one claim at a time.
 * @param {BatchRun} batch - the batch
 * @param {Claimant} claimant - the worker that claims
 * @param {number} length - its queue length, 0 for the planner, which routes one job at a time
 */
const claim = (batch, claimant, length) => {
  const isFree = !batch.claimants.has(claimant);
  const [victim] = batch.lanes
    .filter((lane) => isFree && lane !== claimant && ownJobs(batch, lane).length > length + 1)
    .toSorted((first, second) => ownJobs(batch, second).length - ownJobs(batch, first).length);
  if (victim === undefined) {
    // The worker holds a claim already, or no route worker has a job to spare.
  } else if (victim !== undefined) {
    const queued = itemAt(ownJobs(batch, victim), -1);
    queued.claimant = claimant;
    batch.claimants.add(claimant);
    victim.withdraw(queued.requestId);
  } else {
    throw unreachable(victim);
  }
};

/**
 * Send one job to a route worker.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker
 * @param {number} position - the position of the job
 */
const sendJob = (batch, lane, position) => {
  /**
   * @type {QueuedJob}
   */
  const queued = { position, requestId: 0, claimant: null };
  queued.requestId = lane.send(itemAt(batch.jobs, position), (reply) => {
    jobReply(batch, lane, queued, reply);
  });
  queueOf(batch, lane).push(queued);
};

/**
 * Let the planner route a job in the next task, unless it is due to already.
 * @param {BatchRun} batch - the batch
 */
const schedulePlanner = (batch) => {
  if (batch.isPlannerScheduled) {
    // The planner is due to route already.
  } else if (!batch.isPlannerScheduled) {
    batch.isPlannerScheduled = true;
    batch.schedule(() => {
      routeLocally(batch);
    });
  } else {
    throw new Error("unreachable: the planner is scheduled or not");
  }
};

/**
 * Top up one booted route worker to the given number of open jobs while jobs were never handed out, then claim one for it.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker
 * @param {number} depth - the number of open jobs to top it up to
 */
const feed = (batch, lane, depth) => {
  const queue = queueOf(batch, lane);
  while (lane.isReady() && queue.length < depth) {
    const position = freeJob(batch);
    if (position === null) {
      claim(batch, lane, queue.length);
      return;
    } else if (position !== null) {
      sendJob(batch, lane, position);
    } else {
      throw unreachable(position);
    }
  }
};

/**
 * Hand out the jobs never handed out, one more to every route worker per round up to JOBS_AHEAD, so a short batch reaches every idle worker before any queue fills; then let the planner route or claim one. Once the last job is answered nothing is left to do.
 * @param {BatchRun} batch - the batch
 */
const pump = (batch) => {
  if (batch.done === batch.jobs.length) {
    // The last job is answered: nothing is left to do.
  } else if (batch.done !== batch.jobs.length) {
    for (let depth = 1; depth <= JOBS_AHEAD; depth += 1) {
      for (const lane of batch.lanes) {
        feed(batch, lane, depth);
      }
    }
    schedulePlanner(batch);
  } else {
    throw new Error("unreachable: every job is answered or not");
  }
};

/**
 * Whether a claimant is a route worker rather than the planner.
 * @param {Claimant | null} claimant - the claimant, null for none
 * @returns {claimant is Lane} true for a route worker
 */
const isLane = (claimant) => typeof claimant === "object" && claimant !== null;

/**
 * Hand a job its route worker confirmed withdrawn to the worker that claimed it.
 * @param {BatchRun} batch - the batch
 * @param {number} position - the position of the job
 * @param {Claimant | null} claimant - the worker that claimed it
 */
const handOver = (batch, position, claimant) => {
  if (claimant === PLANNER) {
    batch.claimed = position;
  } else if (isLane(claimant)) {
    sendJob(batch, claimant, position);
  } else if (claimant === null) {
    throw new Error(`route job ${String(position)} was withdrawn unclaimed`);
  } else {
    throw unreachable(claimant);
  }
};

/**
 * Settle a route job that left its route worker's queue: release its claim, answer or hand it over, and hand out more jobs.
 * @param {BatchRun} batch - the batch
 * @param {QueuedJob} queued - the job
 * @param {MemberReply} reply - the reply
 */
const settleReply = (batch, queued, reply) => {
  const { claimant } = queued;
  if (claimant !== null) {
    batch.claimants.delete(claimant);
  } else if (claimant === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  if (reply.kind === "result") {
    finish(batch, queued.position, JSON.stringify(reply.result));
  } else if (reply.kind === "withdrawn") {
    handOver(batch, queued.position, claimant);
  } else {
    throw unreachable(reply);
  }
  pump(batch);
};

/**
 * The one reply to a route job: its result answers the job; a confirmed withdrawal hands the job to the worker that claimed it.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker that held the job
 * @param {QueuedJob} queued - the job
 * @param {MemberReply} reply - the reply
 */
function jobReply(batch, lane, queued, reply) {
  const queue = queueOf(batch, lane);
  const at = queue.indexOf(queued);
  if (at === -1) {
    throw new Error(`route job ${String(queued.position)} answered outside its queue`);
  } else if (at !== -1) {
    queue.splice(at, 1);
    settleReply(batch, queued, reply);
  } else {
    throw new Error("unreachable: a job is in its queue or not");
  }
}

/**
 * The job the planner routes next: the one it claimed, otherwise the next one never handed out; it takes the claim.
 * @param {BatchRun} batch - the batch
 * @returns {number | null} the position of the job, null when none is left for the planner
 */
const plannerJob = (batch) => {
  const { claimed } = batch;
  batch.claimed = null;
  const hasClaim = claimed !== null;
  const hasNoClaim = !hasClaim;
  if (hasClaim) {
    return claimed;
  } else if (hasNoClaim) {
    return freeJob(batch);
  } else {
    throw new Error("unreachable: the planner holds a claim or none");
  }
};

/**
 * The planner routes one job itself per task, so the route workers' answers are handled and replaced in between: a job it claimed, else one never handed out while every booted route worker's queue is full; with neither, it claims one.
 * @param {BatchRun} batch - the batch
 */
function routeLocally(batch) {
  batch.isPlannerScheduled = false;
  const position = plannerJob(batch);
  if (position === null) {
    claim(batch, PLANNER, 0);
  } else if (position !== null) {
    finish(batch, position, batch.route(itemAt(batch.jobs, position)));
    pump(batch);
  } else {
    throw unreachable(position);
  }
}

/**
 * The answers of a batch's route jobs in job order, spread over the route workers and the planner.
 * @param {object} run - the batch and its workers
 * @param {string[]} run.jobs - the jobs as JSON argument strings
 * @param {(done: number) => void} run.tick - report the number of answered jobs
 * @param {readonly Lane[]} run.lanes - the route workers
 * @param {(argsJson: string) => string} run.route - the planner routes one job itself, as JSON
 * @param {(task: () => void) => void} run.schedule - run a task after the messages that arrived meanwhile
 * @returns {Promise<string[]>} the JSON answers
 */
export const runBatch = async ({ jobs, tick, lanes, route, schedule }) =>
  new Promise((resolve) => {
    if (jobs.length === 0) {
      resolve([]);
    } else if (jobs.length > 0) {
      /**
       * @type {BatchRun}
       */
      const batch = {
        jobs,
        tick,
        answers: jobs.map(() => ""),
        taken: 0,
        claimed: null,
        claimants: new Set(),
        done: 0,
        isPlannerScheduled: false,
        resolve,
        lanes,
        queues: new Map(lanes.map((lane) => [lane, []])),
        route,
        schedule,
      };
      pump(batch);
    } else {
      throw new Error("unreachable: a batch holds jobs or none");
    }
  });

/**
 * The gate a route worker passes each of its requests through: a job withdrawn before it starts is answered as withdrawn and never runs, and a withdrawal that comes after it started is void. A job leaves the gate when it starts, so no id outlives its job.
 * @returns {{arrive: (id: number) => void, withdraw: (id: number) => void, start: (id: number) => boolean}} arrive records a request, withdraw marks it withdrawn while it waits, start lets it start and returns whether it was withdrawn instead
 */
export const createJobGate = () => {
  /**
   * @type {Set<number>}
   */
  const waiting = new Set();
  /**
   * @type {Set<number>}
   */
  const withdrawn = new Set();
  return {
    arrive: (id) => {
      waiting.add(id);
    },
    withdraw: (id) => {
      if (waiting.has(id)) {
        withdrawn.add(id);
      } else if (!waiting.has(id)) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    },
    start: (id) => {
      waiting.delete(id);
      return withdrawn.delete(id);
    },
  };
};
