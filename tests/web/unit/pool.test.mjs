// The route pool's scheduling against simulated route workers whose messages arrive late and in every order: each job is routed once and answered once, a withdrawal never duplicates a job, and the memory budget admits fewer route workers for larger terrain windows.
import {
  JOBS_AHEAD,
  admittedPool,
  createJobGate,
  deviceGib,
  runBatch,
  skiTerrainZoom,
} from "../../../docs/js/pool.mjs";
import { SKI_TERRAIN_ZOOMS } from "../../../docs/js/drape.mjs";
import assert from "node:assert/strict";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/pool.mjs").Lane} Lane
 * @typedef {import("../../../docs/js/pool.mjs").MemberReply} MemberReply
 * @typedef {{time: number, order: number, task: () => void}} SimEvent one event of simulated time
 */

const SEEDS = 300;
const MODULUS = 2_147_483_648;

/**
 * A seeded generator of uniform numbers in [0, 1), so every simulated order can be replayed.
 * @param {number} seed - the seed
 * @returns {() => number} the generator
 */
const seeded = (seed) => {
  const state = { value: seed };
  return () => {
    state.value = (state.value * 1_103_515_245 + 12_345) % MODULUS;
    return state.value / MODULUS;
  };
};

/**
 * Whether one event comes before another: the earlier time, then the earlier scheduling.
 * @param {SimEvent} first - one event
 * @param {SimEvent} second - the other
 * @returns {boolean} true when the first comes first
 */
const isBefore = (first, second) => {
  const isTie = first.time === second.time;
  const isApart = !isTie;
  if (isTie) {
    return first.order < second.order;
  } else if (isApart) {
    return first.time < second.time;
  } else {
    throw new Error("unreachable: two times tie or not");
  }
};

/**
 * A discrete event loop of simulated time: messages and job ends are events at their times, in order.
 * @returns {{later: (delay: number, task: () => void) => void, now: () => number, run: () => void}} schedule a task after a delay, read the time, and run every event
 */
const eventLoop = () => {
  /**
   * @type {SimEvent[]}
   */
  const events = [];
  const clock = { now: 0, order: 0 };
  return {
    later: (delay, task) => {
      clock.order += 1;
      events.push({ time: clock.now + delay, order: clock.order, task });
    },
    now: () => clock.now,
    run: () => {
      for (;;) {
        const [first] = events.toSorted((one, other) => {
          const before = isBefore(one, other);
          if (before) {
            return -1;
          } else if (!before) {
            return 1;
          } else {
            throw new Error("unreachable: one event comes first or not");
          }
        });
        if (first === undefined) {
          return;
        } else if (first !== undefined) {
          events.splice(events.indexOf(first), 1);
          clock.now = first.time;
          first.task();
        } else {
          throw new Error("unreachable: an event is pending or not");
        }
      }
    },
  };
};

/**
 * The job number a route job carries.
 * @param {string} argsJson - the job
 * @returns {number} its number
 */
const jobOf = (argsJson) => {
  /** @type {unknown} */
  const args = JSON.parse(argsJson);
  return /** @type {{job: number}} */ (args).job;
};

/**
 * A simulated route worker: it runs its jobs one at a time in arrival order through the same gate as the real one, and every message to and from it takes a random time, in order each way, as messages between two workers do.
 * @param {object} options - the simulation
 * @param {ReturnType<typeof eventLoop>} options.loop - the event loop
 * @param {() => number} options.random - the random numbers
 * @param {number[]} options.runs - the number of every job routed, once per run
 * @param {number} options.readyAt - when it has booted
 * @param {{confirmed: number, late: number}} options.withdrawals - counts confirmed withdrawals and those that came after their job started
 * @returns {Lane} the route worker
 */
const simulatedLane = ({ loop, random, runs, readyAt, withdrawals }) => {
  const gate = createJobGate();
  /**
   * @type {{id: number, job: number, onReply: (reply: MemberReply) => void}[]}
   */
  const queue = [];
  const state = { isRunning: false, isReady: false, nextId: 1, head: 0 };
  const sent = { inbound: 0, outbound: 0 };
  loop.later(readyAt, () => {
    state.isReady = true;
  });
  /**
   * Deliver a message after a random time, never before an earlier message of the same direction.
   * @param {"inbound" | "outbound"} direction - to or from the route worker
   * @param {() => void} task - the delivery
   */
  const deliver = (direction, task) => {
    sent[direction] = Math.max(sent[direction], loop.now() + random() * 3);
    loop.later(sent[direction] - loop.now(), task);
  };
  const start = () => {
    const next = queue[state.head];
    if (next === undefined || state.isRunning) {
      // Nothing waits, or the worker is busy: the end of its run starts the next job.
    } else if (!state.isRunning) {
      state.head += 1;
      const isWithdrawn = gate.start(next.id);
      if (isWithdrawn) {
        withdrawals.confirmed += 1;
        deliver("outbound", () => {
          next.onReply({ kind: "withdrawn" });
        });
        start();
      } else if (!isWithdrawn) {
        state.isRunning = true;
        runs.push(next.job);
        loop.later(1 + random() * 4, () => {
          state.isRunning = false;
          deliver("outbound", () => {
            next.onReply({ kind: "result", result: { path: next.job } });
          });
          start();
        });
      } else {
        throw new Error("unreachable: a job is withdrawn or not");
      }
    } else {
      throw new Error("unreachable: a job waits for an idle worker or not");
    }
  };
  return {
    isReady: () => state.isReady,
    send: (argsJson, onReply) => {
      const id = state.nextId;
      state.nextId += 1;
      deliver("inbound", () => {
        gate.arrive(id);
        queue.push({ id, job: jobOf(argsJson), onReply });
        start();
      });
      return id;
    },
    withdraw: (requestId) => {
      deliver("inbound", () => {
        if (queue.slice(state.head).every((waiting) => waiting.id !== requestId)) {
          withdrawals.late += 1;
        } else if (queue.slice(state.head).some((waiting) => waiting.id === requestId)) {
          // The other case leaves everything as it is.
        } else {
          throw new Error("unreachable: the condition holds or not");
        }
        gate.withdraw(requestId);
      });
    },
  };
};

/**
 * When a simulated route worker has booted: the first at once, every other after a random time.
 * @param {number} k - its number
 * @param {() => number} random - the random numbers
 * @returns {number} the time
 */
const bootTime = (k, random) => {
  if (k === 0) {
    return 0;
  } else if (k !== 0) {
    return random() * 10;
  } else {
    throw new Error("unreachable: a worker is the first or not");
  }
};

await test("every route job is routed once and answered once, in job order, however late withdrawals and results arrive", async () => {
  const withdrawals = { confirmed: 0, late: 0 };
  for (let seed = 1; seed <= SEEDS; seed += 1) {
    const random = seeded(seed);
    const loop = eventLoop();
    /** @type {number[]} */
    const runs = [];
    const lanes = Array.from({ length: seed % 5 }, (_, k) =>
      simulatedLane({ loop, random, runs, readyAt: bootTime(k, random), withdrawals }),
    );
    const jobs = Array.from({ length: 1 + Math.floor(random() * 40) }, (_, job) => JSON.stringify({ job }));
    /** @type {number[]} */
    const ticks = [];
    const answers = runBatch({
      jobs,
      tick: (done) => {
        ticks.push(done);
      },
      lanes,
      route: (argsJson) => {
        runs.push(jobOf(argsJson));
        return JSON.stringify({ path: jobOf(argsJson) });
      },
      schedule: (task) => {
        loop.later(0.5, task);
      },
    });
    loop.run();
    assert.deepEqual(
      await answers,
      jobs.map((_, job) => JSON.stringify({ path: job })),
      `seed ${String(seed)}`,
    );
    assert.deepEqual(
      runs.toSorted((first, second) => first - second),
      jobs.map((_, job) => job),
      `seed ${String(seed)}: a job ran twice or never`,
    );
    assert.deepEqual(
      ticks,
      jobs.map((_, k) => k + 1),
    );
  }
  // The simulated orders take jobs over before they start, and race withdrawals against jobs that already started.
  assert.ok(withdrawals.confirmed > 0 && withdrawals.late > 0, JSON.stringify(withdrawals));
});

await test("a batch without jobs is answered at once", async () => {
  const answers = await runBatch({
    jobs: [],
    tick: () => {
      throw new Error("no job to tick");
    },
    lanes: [],
    route: () => {
      throw new Error("no job to route");
    },
    schedule: () => {
      throw new Error("nothing to schedule");
    },
  });
  assert.deepEqual(answers, []);
});

await test("a route worker withdraws a job only before it starts, and keeps no withdrawal past its job", () => {
  const gate = createJobGate();
  gate.arrive(1);
  gate.withdraw(1);
  assert.equal(gate.start(1), true);
  // Once started the job is gone, so the same withdrawal does not linger.
  assert.equal(gate.start(1), false);
  gate.arrive(2);
  assert.equal(gate.start(2), false);
  // A withdrawal after the start is void: the job answers with its result.
  gate.withdraw(2);
  gate.arrive(3);
  assert.equal(gate.start(3), false);
  // A withdrawal of a request the worker never received is void too.
  gate.withdraw(4);
  gate.arrive(4);
  assert.equal(gate.start(4), false);
});

await test("the memory budget sets the ski scene's terrain zoom: the deeper one where half the device memory holds its scene, the assumed 4 GiB device where the browser reports none", () => {
  assert.equal(skiTerrainZoom(32), SKI_TERRAIN_ZOOMS.deep);
  assert.equal(skiTerrainZoom(8), SKI_TERRAIN_ZOOMS.deep);
  assert.equal(skiTerrainZoom(4), SKI_TERRAIN_ZOOMS.shallow);
  assert.equal(skiTerrainZoom(2), SKI_TERRAIN_ZOOMS.shallow);
  assert.equal(skiTerrainZoom(1), SKI_TERRAIN_ZOOMS.shallow);
  assert.equal(skiTerrainZoom(deviceGib({})), SKI_TERRAIN_ZOOMS.shallow);
  assert.equal(skiTerrainZoom(deviceGib({ deviceMemory: 8 })), SKI_TERRAIN_ZOOMS.deep);
  assert.throws(() => deviceGib({ deviceMemory: "8" }), TypeError);
  const zooms = [0.25, 0.5, 1, 2, 4, 8].map((memoryGib) => skiTerrainZoom(memoryGib));
  assert.ok(
    zooms.every((zoom, k) => k === 0 || zoom >= Number(zooms[k - 1])),
    zooms.join(", "),
  );
});

await test("the memory budget admits one route worker per further core and fewer as the terrain window grows", () => {
  const gib = 2 ** 30;
  assert.equal(admittedPool({ cores: 8, memoryGib: 8, heaps: [], windowBytes: 0 }).added, 6);
  assert.equal(admittedPool({ cores: 4, memoryGib: 8, heaps: [], windowBytes: 0 }).added, 3);
  // A 0.2 GiB window costs each route worker four copies more than its runtime.
  assert.equal(admittedPool({ cores: 16, memoryGib: 8, heaps: [], windowBytes: 0.2 * gib }).added, 2);
  assert.equal(admittedPool({ cores: 16, memoryGib: 4, heaps: [], windowBytes: gib }).added, 0);
  assert.equal(admittedPool({ cores: 1, memoryGib: 64, heaps: [], windowBytes: 0 }).added, 0);
  const sizes = [0, 1e7, 1e8, 3e8, 1e9].map(
    (windowBytes) => admittedPool({ cores: 32, memoryGib: 8, heaps: [], windowBytes }).added,
  );
  assert.ok(
    sizes.every((size, k) => k === 0 || size <= Number(sizes[k - 1])),
    sizes.join(", "),
  );
});

await test("a short batch gives every idle route worker one job before any queue fills", () => {
  /** @type {number[][]} */
  const sent = [[], [], []];
  /** @type {Lane[]} */
  const lanes = sent.map((jobs) => ({
    isReady: () => true,
    send: (argsJson) => {
      jobs.push(jobOf(argsJson));
      return jobs.length;
    },
    withdraw: () => {
      throw new Error("no withdrawal while jobs were never handed out");
    },
  }));
  // Regression: the first route worker took JOBS_AHEAD jobs and left the others idle.
  void runBatch({
    jobs: [0, 1, 2].map((job) => JSON.stringify({ job })),
    tick: () => {
      // The simulated workers never answer.
    },
    lanes,
    route: () => {
      throw new Error("the planner routes nothing while every worker is idle");
    },
    schedule: () => {
      // The planner never gets its turn here.
    },
  });
  assert.deepEqual(sent, [[0], [1], [2]]);
  const many = [[], []].map(() => /** @type {number[]} */ ([]));
  void runBatch({
    jobs: Array.from({ length: 2 * JOBS_AHEAD + 1 }, (_, job) => JSON.stringify({ job })),
    tick: () => {
      // The simulated workers never answer.
    },
    lanes: many.map((jobs) => ({
      isReady: () => true,
      send: (argsJson) => {
        jobs.push(jobOf(argsJson));
        return jobs.length;
      },
      withdraw: () => {
        throw new Error("no withdrawal while jobs were never handed out");
      },
    })),
    route: () => "{}",
    schedule: () => {
      // The planner never gets its turn here.
    },
  });
  assert.deepEqual(
    many.map((jobs) => jobs.length),
    [JOBS_AHEAD, JOBS_AHEAD],
  );
});

await test("a fresh design with less terrain gets back the route workers a larger window retired, while surviving heaps keep their size", () => {
  const gib = 2 ** 30;
  // A large window retires route workers: each running heap now holds it.
  const large = admittedPool({ cores: 8, memoryGib: 8, heaps: [0, 0, 0, 0, 0, 0], windowBytes: 0.2 * gib });
  assert.deepEqual(large, { kept: 2, added: 0 });
  // Regression: a smaller design never got them back. Its new route workers cost the small window, the survivors their peak.
  const heaps = [0.2 * gib, 0.2 * gib];
  const small = admittedPool({ cores: 8, memoryGib: 8, heaps, windowBytes: 0.01 * gib });
  assert.deepEqual(small, { kept: 2, added: 1 });
  assert.deepEqual(admittedPool({ cores: 8, memoryGib: 8, heaps: [], windowBytes: 0 }), { kept: 0, added: 6 });
  assert.deepEqual(admittedPool({ cores: 3, memoryGib: 64, heaps: [0, 0], windowBytes: 0 }), { kept: 2, added: 0 });
  assert.deepEqual(admittedPool({ cores: 1, memoryGib: 64, heaps: [], windowBytes: 0 }), { kept: 0, added: 0 });
});
