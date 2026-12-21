/*
The route pool's scheduling, free of workers, so node --test drives it with simulated route workers: the memory budget that admits route workers, the hand-out of a batch's route jobs with acknowledged withdrawals, and the gate a route worker passes each job through.
A job belongs to exactly one worker at a time: it is handed out once, and handed out again only after the route worker holding it confirmed that it withdrew the job before starting it; a job that started first answers with its result, so every job is routed once and answered once.
*/
import { itemAt } from "./strict.mjs";

// Route jobs queued ahead in each route worker (CHOICE architecture): while the planner computes a job of its own it handles no message, so every route worker holds jobs to start on meanwhile; an idle worker claims queued jobs that have not started, so a deep queue never leaves the tail of a batch waiting on one worker.
export const JOBS_AHEAD = 3;
// The memory budget of the route workers, evaluated again with every terrain window they receive: each holds its own Pyodide runtime with numpy, scipy and the planner and the working set of one route job, 0.3 GiB (MEAS: a 269 MiB WebAssembly heap after a 1500 x 1500 window and one route job, so the window of that measurement is counted twice, on the safe side), plus four copies of its terrain window (ENG: the structured clone the message delivers, the to_py copy and the numpy copy of the glue, and the replaced window still held while the new one is built; a WebAssembly heap never shrinks, so its high-water mark counts); together they may take half the device memory the browser reports (CHOICE architecture); browsers clamp that report (Chrome at 8 GiB), and one that reports none is taken as a 4 GiB device, the smallest common one (CHOICE).
const ROUTE_WORKER_GIB = 0.3;
const WINDOW_COPIES = 4;
const BYTES_PER_GIB = 1_073_741_824;
const MEMORY_SHARE = 0.5;
export const ASSUMED_DEVICE_GIB = 4;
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
 * One route worker per further logical core, as many as the memory budget holds with the terrain window each of them holds.
 * @param {object} device - the device and the window
 * @param {number} device.cores - the logical cores
 * @param {number} device.memoryGib - the device memory in GiB
 * @param {number} device.windowBytes - the bytes of the largest terrain window the route workers held, 0 without one
 * @returns {number} the number of route workers
 */
export const admittedWorkers = ({ cores, memoryGib, windowBytes }) =>
  Math.max(
    0,
    Math.min(
      cores - 1,
      Math.floor((MEMORY_SHARE * memoryGib) / (ROUTE_WORKER_GIB + (WINDOW_COPIES * windowBytes) / BYTES_PER_GIB)),
    ),
  );

/**
 * The open jobs of one route worker in a batch.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker
 * @returns {QueuedJob[]} its open jobs, in the order it runs them
 * @throws {Error} when the route worker is not one of the batch's
 */
const queueOf = (batch, lane) => {
  const queue = batch.queues.get(lane);
  if (queue === undefined) {
    throw new Error("a route worker outside the pool took part in a batch");
  }
  return queue;
};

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
  }
  const position = batch.taken;
  batch.taken += 1;
  return position;
};

/**
 * Record one answer of a batch; each job is answered once, by the one worker that owns it.
 * @param {BatchRun} batch - the batch
 * @param {number} position - the position of the job
 * @param {string} text - its JSON answer
 * @throws {Error} when the job is answered already
 */
const finish = (batch, position, text) => {
  if (itemAt(batch.answers, position) !== "") {
    throw new Error(`route job ${String(position)} was answered twice`);
  }
  batch.answers[position] = text;
  batch.done += 1;
  batch.tick(batch.done);
  if (batch.done === batch.jobs.length) {
    batch.resolve(batch.answers);
  }
};

/**
 * Claim a job for a worker whose queue holds the given number of jobs, once every job was handed out: the route worker with the longest queue of its own jobs, at least two longer, is asked to withdraw the last of them, which has not started while a job runs before it, so the queues end level instead of passing jobs back and forth. The job stays the route worker's until it confirms the withdrawal; if it started the job first, the job's result answers it instead. A worker holds one claim at a time.
 * @param {BatchRun} batch - the batch
 * @param {Claimant} claimant - the worker that claims
 * @param {number} length - its queue length, 0 for the planner, which routes one job at a time
 */
const claim = (batch, claimant, length) => {
  if (batch.claimants.has(claimant)) {
    return;
  }
  const [victim] = batch.lanes
    .filter((lane) => lane !== claimant && ownJobs(batch, lane).length > length + 1)
    .toSorted((first, second) => ownJobs(batch, second).length - ownJobs(batch, first).length);
  if (victim === undefined) {
    return;
  }
  const queued = itemAt(ownJobs(batch, victim), -1);
  queued.claimant = claimant;
  batch.claimants.add(claimant);
  victim.withdraw(queued.requestId);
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
    return;
  }
  batch.isPlannerScheduled = true;
  batch.schedule(() => {
    routeLocally(batch);
  });
};

/**
 * Top up one booted route worker to JOBS_AHEAD open jobs while jobs were never handed out, then claim one for it.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker
 */
const feed = (batch, lane) => {
  const queue = queueOf(batch, lane);
  while (lane.isReady() && queue.length < JOBS_AHEAD) {
    const position = freeJob(batch);
    if (position === null) {
      claim(batch, lane, queue.length);
      return;
    }
    sendJob(batch, lane, position);
  }
};

/**
 * Hand out the jobs never handed out, then let the planner route or claim one; once the last job is answered nothing is left to do.
 * @param {BatchRun} batch - the batch
 */
const pump = (batch) => {
  if (batch.done === batch.jobs.length) {
    return;
  }
  for (const lane of batch.lanes) {
    feed(batch, lane);
  }
  schedulePlanner(batch);
};

/**
 * The one reply to a route job: its result answers the job; a confirmed withdrawal hands the job to the worker that claimed it.
 * @param {BatchRun} batch - the batch
 * @param {Lane} lane - the route worker that held the job
 * @param {QueuedJob} queued - the job
 * @param {MemberReply} reply - the reply
 * @throws {Error} when the job is not in its route worker's queue, or a job nobody claimed was withdrawn
 */
function jobReply(batch, lane, queued, reply) {
  const queue = queueOf(batch, lane);
  const at = queue.indexOf(queued);
  if (at === -1) {
    throw new Error(`route job ${String(queued.position)} answered outside its queue`);
  }
  queue.splice(at, 1);
  const { claimant } = queued;
  if (claimant !== null) {
    batch.claimants.delete(claimant);
  }
  if (reply.kind === "result") {
    finish(batch, queued.position, JSON.stringify(reply.result));
  } else if (claimant === PLANNER) {
    batch.claimed = queued.position;
  } else if (claimant === null) {
    throw new Error(`route job ${String(queued.position)} was withdrawn unclaimed`);
  } else {
    sendJob(batch, claimant, queued.position);
  }
  pump(batch);
}

/**
 * The planner routes one job itself per task, so the route workers' answers are handled and replaced in between: a job it claimed, else one never handed out while every booted route worker's queue is full; with neither, it claims one.
 * @param {BatchRun} batch - the batch
 */
function routeLocally(batch) {
  batch.isPlannerScheduled = false;
  const position = batch.claimed === null ? freeJob(batch) : batch.claimed;
  batch.claimed = null;
  if (position === null) {
    claim(batch, PLANNER, 0);
    return;
  }
  finish(batch, position, batch.route(itemAt(batch.jobs, position)));
  pump(batch);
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
      return;
    }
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
      }
    },
    start: (id) => {
      waiting.delete(id);
      return withdrawn.delete(id);
    },
  };
};
