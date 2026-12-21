// The route pool's scheduling against simulated route workers whose messages arrive late and in every order: each job is routed once and answered once, a withdrawal never duplicates a job, and the memory budget admits fewer route workers for larger terrain windows.
import { admittedWorkers, createJobGate, runBatch } from "../../../docs/js/pool.mjs";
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
const isBefore = (first, second) =>
  first.time === second.time ? first.order < second.order : first.time < second.time;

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
        const [first] = events.toSorted((one, other) => (isBefore(one, other) ? -1 : 1));
        if (first === undefined) {
          return;
        }
        events.splice(events.indexOf(first), 1);
        clock.now = first.time;
        first.task();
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
      return;
    }
    state.head += 1;
    if (gate.start(next.id)) {
      withdrawals.confirmed += 1;
      deliver("outbound", () => {
        next.onReply({ kind: "withdrawn" });
      });
      start();
      return;
    }
    state.isRunning = true;
    runs.push(next.job);
    loop.later(1 + random() * 4, () => {
      state.isRunning = false;
      deliver("outbound", () => {
        next.onReply({ kind: "result", result: { path: next.job } });
      });
      start();
    });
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
        }
        gate.withdraw(requestId);
      });
    },
  };
};

await test("every route job is routed once and answered once, in job order, however late withdrawals and results arrive", async () => {
  const withdrawals = { confirmed: 0, late: 0 };
  for (let seed = 1; seed <= SEEDS; seed += 1) {
    const random = seeded(seed);
    const loop = eventLoop();
    /** @type {number[]} */
    const runs = [];
    const lanes = Array.from({ length: seed % 5 }, (_, k) =>
      simulatedLane({ loop, random, runs, readyAt: k === 0 ? 0 : random() * 10, withdrawals }),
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

await test("the memory budget admits one route worker per further core and fewer as the terrain window grows", () => {
  const gib = 2 ** 30;
  assert.equal(admittedWorkers({ cores: 8, memoryGib: 8, windowBytes: 0 }), 7);
  assert.equal(admittedWorkers({ cores: 16, memoryGib: 8, windowBytes: 0 }), 13);
  // A 0.2 GiB window costs each route worker four copies more than its runtime.
  assert.equal(admittedWorkers({ cores: 16, memoryGib: 8, windowBytes: 0.2 * gib }), 3);
  assert.equal(admittedWorkers({ cores: 16, memoryGib: 4, windowBytes: gib }), 0);
  assert.equal(admittedWorkers({ cores: 1, memoryGib: 64, windowBytes: 0 }), 0);
  const sizes = [0, 1e7, 1e8, 3e8, 1e9].map((windowBytes) => admittedWorkers({ cores: 32, memoryGib: 8, windowBytes }));
  assert.ok(
    sizes.every((size, k) => k === 0 || size <= Number(sizes[k - 1])),
    sizes.join(", "),
  );
});
