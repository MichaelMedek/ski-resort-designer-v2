/*
Planner worker: boots the vendored Pyodide runtime with numpy, scipy and the skicore wheel, then answers the protocol requests {id, method, args, buf} with {id, result} or {id, error}, one at a time, in arrival order; progress is {progress: stage, pct}, pct = -1 fatal. Planning happens only in Python; this file is glue.
The planner also boots one route worker (this file in route mode) per further core, as many as the memory budget holds, retires the last ones when the terrain grows beyond it and starts new ones when a design with less terrain leaves room: each holds the same terrain, and every route batch an extension hands out is spread over the route workers and the planner itself.
A route worker holds no design, only terrain, so every loaded design file renews its session, before the design's window arrives when it brings one.
*/
import { loadPyodide } from "../vendor/pyodide/pyodide.mjs";
import { WITH_BUFFER } from "./protocol.mjs";
import { checkedVendored, fetchWithRetry } from "./hf.mjs";
import { lookup } from "./planner.mjs";
import { ASSUMED_DEVICE_GIB, admittedPool, createJobGate, runBatch } from "./pool.mjs";
import { messageOf, unreachable } from "./strict.mjs";

const VENDOR = new URL("../vendor/", import.meta.url);
const RULES = new URL("../rules.json", import.meta.url);
const RULES_PATH = "rules.json";
const PERCENT = 100;
const GLUE = `
import numpy as _np
from skicore.api import dispatch as _dispatch, new_session as _new_session, steps as _step_gen

def _session(rules_json, js_progress):
    def progress(stage, pct):
        js_progress(stage, pct)
    return _new_session(rules_json=rules_json, progress=progress)

def _array(*, buf):
    if buf is None:
        return None
    elif buf is not None:
        return _np.frombuffer(buf.to_py(), dtype=_np.float32).copy()
    else:
        msg = "unreachable: a request carries a terrain buffer or none"
        raise ValueError(msg)

def _call(session, method, args_json, buf):
    return _dispatch(session=session, method=method, args_json=args_json, buf=_array(buf=buf))

def _steps(session, method, args_json, buf):
    return _step_gen(session=session, method=method, args_json=args_json, buf=_array(buf=buf))
`;

const IS_ROUTE_WORKER = new URL(location.href).searchParams.has("route");
const IS_PLANNER = !IS_ROUTE_WORKER;
// The route jobs of this route worker, withdrawn while they wait or started.
const jobGate = createJobGate();

/**
 * A runtime download stage.
 * @typedef {"runtime" | "packages" | "planner"} RuntimeStage
 */
/**
 * One request of the protocol.
 * @typedef {object} WorkerRequest
 * @property {number} id - request id
 * @property {string} method - planner method
 * @property {import("./rpc.mjs").Arguments} args - its arguments
 * @property {Float32Array | null} buf - the terrain buffer
 */
/**
 * A route batch the planner hands out: JSON route_path jobs and a tick per answered job.
 * @typedef {object} RouteBatch
 * @property {{toJs: () => string[]}} jobs - the jobs as JSON argument strings
 * @property {(done: number) => void} tick - report the number of answered jobs
 * @property {() => void} destroy - release the proxy
 */
/**
 * The planner's steps of one request: route batches, then the JSON reply.
 * @typedef {object} StepGenerator
 * @property {(answers?: string) => IteratorResult<RouteBatch, string>} next - send the answers of the last batch
 * @property {() => void} destroy - release the proxy
 */
/**
 * The Python session, opaque to JavaScript.
 * @typedef {import("../vendor/pyodide/pyodide.mjs").PyodideAPI["globals"]} PySession
 */
/**
 * The globals of the runtime, a Python dictionary.
 * @typedef {InstanceType<import("../vendor/pyodide/pyodide.mjs").PyodideAPI["ffi"]["PyDict"]>} PyDict
 */
/**
 * The glue's entry points on one booted session.
 * @typedef {object} Planner
 * @property {PySession} session - the planner session
 * @property {(session: PySession, method: string, argsJson: string, buf: Float32Array | undefined) => string} call - one request in one go
 * @property {(session: PySession, method: string, argsJson: string, buf: Float32Array | undefined) => StepGenerator} steps - one request as steps
 */
/**
 * @typedef {import("./pool.mjs").MemberReply} MemberReply
 */
/**
 * One route worker of the pool.
 * @typedef {object} PoolMember
 * @property {Worker} worker - the route worker
 * @property {Map<number, (reply: MemberReply) => void>} pending - its open requests
 * @property {boolean} ready - whether it has booted
 * @property {number} heapBytes - the bytes of the largest terrain it held, which its WebAssembly heap keeps
 */
/**
 * A message of a route worker: a planner message, or the confirmation of a withdrawn job.
 * @typedef {import("./rpc.mjs").PlannerMessage | {id: number, withdrawn: true}} MemberMessage
 */
/**
 * The route workers.
 * @typedef {object} Pool
 * @property {() => void} renew - give every route worker a fresh session without terrain
 * @property {(demMeta: unknown, buf: Float32Array) => void} broadcast - forward the terrain, to as many route workers as the memory budget holds with it
 * @property {(jobs: string[], tick: (done: number) => void) => Promise<string[]>} run - answer a batch
 */
/**
 * One runtime file as the planner downloaded it: its URL, its bytes and its content type.
 * @typedef {{url: string, bytes: Uint8Array<ArrayBuffer>, contentType: string}} RuntimeFile
 */
/**
 * The runtime files the planner downloaded, held in memory for the route workers it starts: the app stores nothing persistently and downloads no file twice, so a route worker boots from these bytes, never from the network. A route worker's own list holds the files it was handed.
 * @type {RuntimeFile[]}
 */
const runtimeFiles = [];

/**
 * The runtime files a route worker is handed by the planner, its first message; the planner downloads its own.
 * @type {PromiseWithResolvers<RuntimeFile[]>}
 */
const handover = Promise.withResolvers();

/**
 * One runtime file: the planner downloads it with the bounded retry and keeps it for its route workers; a route worker takes the copy it was handed.
 * @param {string} url - the file's URL
 * @param {(bytes: number) => void} onBytes - receives the bytes downloaded so far
 * @param {() => void} onSlow - receives the watchdog notice
 * @returns {Promise<RuntimeFile>} the file
 */
const runtimeFile = async (url, onBytes, onSlow) => {
  if (IS_ROUTE_WORKER) {
    const file = runtimeFiles.find((held) => held.url === url);
    if (file === undefined) {
      throw new Error(`the planner handed the route worker no runtime file ${url}`);
    } else if (file !== undefined) {
      onBytes(file.bytes.byteLength);
      return file;
    } else {
      throw unreachable(file);
    }
  } else if (IS_PLANNER) {
    const { bytes, contentType } = await fetchWithRetry({ url, range: null, onBytes, onSlow });
    if (contentType === null) {
      throw new Error(`${url} has no content type`);
    } else if (contentType !== null) {
      const file = { url, bytes, contentType };
      runtimeFiles.push(file);
      return file;
    } else {
      throw unreachable(contentType);
    }
  } else {
    throw new Error("unreachable: a worker is the planner or a route worker");
  }
};

/**
 * The session factory is kept so a route worker can replace its session with a fresh one.
 * @type {{planner: Planner | null, renew: (() => PySession) | null, pool: Pool | null, queue: Promise<void>}}
 */
const runtime = { planner: null, renew: null, pool: null, queue: Promise.resolve() };

/**
 * Stop the app: a fatal progress message reaches the crash screen.
 * @param {string} message - what failed
 */
const fatal = (message) => {
  postMessage({ progress: `planner worker: ${message}`, pct: -1 });
};

/**
 * A callback whose reports move nothing: the bytes of the runtime listing, the messages of the package loader and the reply of a route worker to a new terrain window, which it applies before any later job.
 */
const ignoreReport = () => {
  // Nothing waits for these reports.
};

/**
 * Pyodide maps JS undefined, not null, to None.
 * @param {Float32Array | null} buf - the terrain buffer of a request
 * @returns {Float32Array | undefined} the buffer as the glue receives it
 */
const pyBuffer = (buf) => {
  if (buf === null) {
    return undefined;
  } else if (buf instanceof Float32Array) {
    return buf;
  } else {
    throw unreachable(buf);
  }
};

/**
 * An entry point the glue defines, as the opaque value Pyodide returns for it.
 * @param {PyDict} globals - the globals of the runtime
 * @param {string} name - the name of the entry point
 * @returns {unknown} the proxy of the Python function
 */
const glueEntry = (globals, name) => globals.get(name);

/**
 * The runtime stage a vendored file belongs to, for the loading card's byte progress.
 * @param {string} path - path inside the vendor folder
 * @returns {RuntimeStage} its stage
 */
const stageOf = (path) => {
  if (path.startsWith("pyodide/") && path.endsWith(".whl")) {
    return "packages";
  } else if (path.startsWith("pyodide/")) {
    return "runtime";
  } else if (!path.startsWith("pyodide/")) {
    return "planner";
  } else {
    throw new Error("unreachable: a vendored file is a package, of the runtime or of the planner");
  }
};

/**
 * The vendor path a runtime request names; any other URL is a broken contract.
 * @param {URL} url - the requested URL
 * @param {Readonly<Record<string, {size: number, sha256: string}>>} files - the vendored files
 * @returns {string} the vendor path, or rules.json
 */
const vendorPath = (url, files) => {
  if (!url.href.startsWith(VENDOR.href)) {
    if (url.href !== RULES.href) {
      throw new Error(`the runtime requested a foreign URL ${url.href}`);
    } else if (url.href === RULES.href) {
      return RULES_PATH;
    } else {
      throw new Error("unreachable: a URL outside the vendor folder is rules.json or foreign");
    }
  } else if (url.href.startsWith(VENDOR.href)) {
    const path = url.href.slice(VENDOR.href.length);
    if (path !== RULES_PATH && !Object.hasOwn(files, path)) {
      throw new Error(`the runtime requested an unvendored file ${url.href}`);
    } else if (path === RULES_PATH || Object.hasOwn(files, path)) {
      return path;
    } else {
      throw new Error("unreachable: a file of the vendor folder is vendored or not");
    }
  } else {
    throw new Error("unreachable: a URL lies in the vendor folder or not");
  }
};

/**
 * The bytes of a runtime download: a vendored file must match the SHA-256 its manifest pins, which replaces the integrity check Pyodide asks this fetch for; rules.json is the app's own file, not vendored.
 * @param {Readonly<Record<string, {size: number, sha256: string}>>} files - the vendored files
 * @param {string} path - the file's vendor path, or rules.json
 * @param {Uint8Array<ArrayBuffer>} bytes - its bytes
 * @returns {Promise<Uint8Array<ArrayBuffer>>} the bytes
 */
const pinnedBytes = async (files, path, bytes) => {
  const isRules = path === RULES_PATH;
  const isVendored = !isRules;
  if (isRules) {
    return bytes;
  } else if (isVendored) {
    return checkedVendored({ path, bytes, sha256: lookup(files, path, "vendored file").sha256 });
  } else {
    throw new Error("unreachable: a runtime file is rules.json or vendored");
  }
};

/**
 * The URL a fetch call names, as a request or as a string.
 * @param {RequestInfo | URL} input - the fetch input
 */
const requestHref = (input) => {
  if (input instanceof Request) {
    return input.url;
  } else if (!(input instanceof Request)) {
    return String(input);
  } else {
    throw new Error("unreachable: a fetch input is a request or not");
  }
};

/**
 * Route every runtime download through the bounded retry and report bytes per stage. The Response keeps the original content type, above all application/wasm for streaming compilation.
 * @param {Readonly<Record<string, {size: number, sha256: string}>>} files - the vendored files, their sizes and digests
 */
const instrumentFetch = (files) => {
  const totals = { runtime: 0, packages: 0, planner: 0 };
  /**
   * @type {Map<string, number>}
   */
  const received = new Map();
  for (const [path, info] of Object.entries(files)) {
    totals[stageOf(path)] += info.size;
  }
  /**
   * Report the bytes of one stage.
   * @param {RuntimeStage} stage - the stage
   */
  const report = (stage) => {
    const sum = [...received]
      .filter(([path]) => stageOf(path) === stage)
      .reduce((total, [, bytes]) => total + bytes, 0);
    postMessage({ progress: stage, pct: Math.min(PERCENT, (PERCENT * sum) / totals[stage]) });
  };
  self.fetch = async (input) => {
    const url = new URL(requestHref(input), location.href);
    const path = vendorPath(url, files);
    /**
     * Bytes of this file so far.
     * @param {number} bytes - received bytes
     */
    const onBytes = (bytes) => {
      received.set(path, bytes);
      if (path !== RULES_PATH) {
        report(stageOf(path));
      } else if (path === RULES_PATH) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    };
    const onSlow = () => {
      postMessage({ slow: stageOf(path) });
    };
    const { bytes, contentType } = await runtimeFile(url.href, onBytes, onSlow);
    // The Response takes a copy, so the bytes kept for the route workers stay whole.
    return new Response(await pinnedBytes(files, path, bytes.slice()), {
      status: 200,
      headers: { "content-type": contentType },
    });
  };
};

/**
 * The vendored files of VERSIONS.json, with the runtime downloads instrumented.
 * @returns {Promise<Readonly<Record<string, {size: number, sha256: string}>>>} path, size and digest of every vendored file
 */
const readManifest = async () => {
  const listing = await runtimeFile(new URL("VERSIONS.json", VENDOR).href, ignoreReport, () => {
    postMessage({ slow: "runtime" });
  });
  /**
   * @type {unknown}
   */
  const parsed = JSON.parse(new TextDecoder().decode(listing.bytes));
  const manifest =
    /**
     * @type {{files: Readonly<Record<string, {size: number, sha256: string}>>}}
     */
    (parsed);
  instrumentFetch(manifest.files);
  return manifest.files;
};

/**
 * The glue's entry points on a new session, and the factory of further fresh sessions.
 * @param {import("../vendor/pyodide/pyodide.mjs").PyodideAPI} py - the booted runtime with the glue defined
 * @param {string} rules - rules.json
 * @returns {{planner: Planner, renew: () => PySession}} the planner and the session factory
 */
const plannerOf = (py, rules) => {
  const { globals } = py;
  if (!(globals instanceof py.ffi.PyDict)) {
    throw new TypeError("the Pyodide globals are no dictionary");
  } else if (globals instanceof py.ffi.PyDict) {
    const newSession =
      /**
       * @type {(rulesJson: string, progress: (stage: string, pct: number) => void) => PySession}
       */
      (glueEntry(globals, "_session"));
    /**
     * A fresh session with the same rules and progress callback.
     * @returns {PySession} the session
     */
    const renew = () =>
      newSession(rules, (stage, pct) => {
        postMessage({ progress: stage, pct });
      });
    const planner = {
      session: renew(),
      call:
        /**
         * @type {Planner["call"]}
         */
        (glueEntry(globals, "_call")),
      steps:
        /**
         * @type {Planner["steps"]}
         */
        (glueEntry(globals, "_steps")),
    };
    return { planner, renew };
  } else {
    throw new Error("unreachable: the Pyodide globals are a dictionary or not");
  }
};

/**
 * The one planner wheel of the vendored runtime.
 * @param {Readonly<Record<string, {size: number, sha256: string}>>} files - the vendored files
 * @returns {string} the wheel's vendor path
 */
const skicoreWheel = (files) => {
  const wheels = Object.keys(files).filter((path) => path.startsWith("skicore/"));
  const [wheel] = wheels;
  if (wheel === undefined || wheels.length !== 1) {
    throw new Error(`expected one skicore wheel in the vendored runtime, found ${String(wheels.length)}`);
  } else if (wheel !== undefined) {
    return wheel;
  } else {
    throw unreachable(wheel);
  }
};

/**
 * Load the runtime, the packages and the planner wheel, and start a session.
 * @returns {Promise<{planner: Planner, renew: () => PySession}>} the planner and the session factory
 */
const bootRuntime = async () => {
  const files = await readManifest();
  const wheel = skicoreWheel(files);
  const py = await loadPyodide({
    indexURL: new URL("pyodide/", VENDOR).href,
    lockFileURL: new URL("pyodide/pyodide-lock.json", VENDOR).href,
  });
  postMessage({ progress: "runtime", pct: PERCENT });
  await py.loadPackage(["numpy", "scipy"], {
    messageCallback: ignoreReport,
    errorCallback: (message) => {
      fatal(`package load: ${message}`);
    },
  });
  postMessage({ progress: "packages", pct: PERCENT });
  await py.loadPackage(new URL(wheel, VENDOR).href, { messageCallback: ignoreReport });
  const response = await fetch(RULES, { cache: "no-store" });
  const rules = await response.text();
  py.runPython(GLUE);
  const booted = plannerOf(py, rules);
  postMessage({ progress: "planner", pct: PERCENT });
  return booted;
};

// The planner loads the runtime, the packages and the planner wheel as soon as it starts, in parallel with everything the page loads before its boot request; only its boot call waits for that request. A route worker boots once the planner has handed it the runtime files.
const runtimeLoad = (async () => {
  if (IS_ROUTE_WORKER) {
    const handed = await handover.promise;
    runtimeFiles.push(...handed);
    // The settled promise keeps its value for good, so the handed list is emptied to release the bytes with the files.
    handed.length = 0;
  } else if (!IS_ROUTE_WORKER) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  const booted = await bootRuntime();
  if (IS_ROUTE_WORKER) {
    // A route worker starts no worker, so the runtime files it booted from leave its memory.
    runtimeFiles.length = 0;
  } else if (!IS_ROUTE_WORKER) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return booted;
})();

const poolIds = { next: 1 };

/**
 * Send one request to a route worker.
 * @param {PoolMember} member - the route worker
 * @param {{method: string, args: unknown, buf: Float32Array | null}} request - the request
 * @param {(reply: MemberReply) => void} onReply - receives its one reply
 * @returns {number} the id of the request
 */
const sendTo = (member, { method, args, buf }, onReply) => {
  const id = poolIds.next;
  poolIds.next += 1;
  member.pending.set(id, onReply);
  member.worker.postMessage({ id, method, args, buf });
  return id;
};

/**
 * The open request a route worker answers, which it answers once.
 * @param {PoolMember} member - the route worker
 * @param {number} id - the id of the request
 * @returns {(reply: MemberReply) => void} the receiver of its reply
 */
const answered = (member, id) => {
  const done = member.pending.get(id);
  if (done === undefined) {
    throw new Error(`a route worker answered the unknown request ${String(id)}`);
  } else if (done !== undefined) {
    member.pending.delete(id);
    return done;
  } else {
    throw unreachable(done);
  }
};

/**
 * One message of a route worker; a failure in any of them is fatal.
 * @param {PoolMember} member - the route worker
 * @param {MemberMessage} data - its message
 */
const memberMessage = (member, data) => {
  if ("progress" in data) {
    if (data.pct === -1) {
      fatal(`route worker: ${data.progress}`);
    } else if (data.pct !== -1) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  } else if ("slow" in data) {
    // A stalled runtime download of a route worker shows the same watchdog message as the planner's own.
    postMessage({ slow: data.slow });
  } else if ("error" in data) {
    fatal(`route worker: ${data.error.message}`);
  } else if ("withdrawn" in data) {
    answered(member, data.id)({ kind: "withdrawn" });
  } else if ("result" in data) {
    answered(member, data.id)({ kind: "result", result: data.result });
  } else {
    throw unreachable(data);
  }
};

/**
 * Start one route worker and boot it with the planner's own boot arguments.
 * @param {import("./rpc.mjs").Arguments} bootArgs - the arguments the planner booted with
 * @returns {PoolMember} the route worker, ready once its boot is answered
 */
const createMember = (bootArgs) => {
  const worker = new Worker(new URL("worker.mjs?route", import.meta.url), { type: "module" });
  // The runtime files go first, copied, so the route worker boots from memory while the planner keeps its own.
  worker.postMessage({ runtime: runtimeFiles });
  /**
   * @type {PoolMember}
   */
  const member = { worker, pending: new Map(), ready: false, heapBytes: 0 };
  worker.addEventListener(
    "message",
    /**
     * One message of the route worker.
     * @param {MessageEvent<MemberMessage>} event - the message
     */
    ({ data }) => {
      memberMessage(member, data);
    },
  );
  worker.addEventListener("error", (event) => {
    fatal(`route worker: ${event.message}`);
  });
  sendTo(member, { method: "boot", args: bootArgs, buf: null }, () => {
    member.ready = true;
  });
  return member;
};

/**
 * The device memory the browser reports in GiB, or the assumed device where it reports none.
 * @returns {number} the device memory in GiB
 */
const deviceGib = () => {
  if (!("deviceMemory" in navigator)) {
    return ASSUMED_DEVICE_GIB;
  } else if (typeof navigator.deviceMemory !== "number") {
    throw new TypeError(`navigator.deviceMemory is ${String(navigator.deviceMemory)}, no number`);
  } else if (typeof navigator.deviceMemory === "number") {
    return navigator.deviceMemory;
  } else {
    throw new Error("unreachable: the browser reports a device memory, none, or no number");
  }
};

/**
 * The route pool the memory budget admits on this device with new terrain of the given bytes.
 * @param {readonly PoolMember[]} members - the running route workers
 * @param {number} windowBytes - the bytes of the new terrain, 0 without any
 * @returns {{kept: number, added: number}} how many running route workers stay, the first ones, and how many new ones start
 */
const admitted = (members, windowBytes) =>
  admittedPool({
    cores: navigator.hardwareConcurrency,
    memoryGib: deviceGib(),
    heaps: members.map((member) => member.heapBytes),
    windowBytes,
  });

/**
 * One route worker as a batch sees it.
 * @param {PoolMember} member - the route worker
 * @returns {import("./pool.mjs").Lane} its lane
 */
const laneOf = (member) => ({
  isReady: () => member.ready,
  send: (argsJson, onReply) => {
    /**
     * @type {unknown}
     */
    const args = JSON.parse(argsJson);
    return sendTo(member, { method: "route_path", args, buf: null }, onReply);
  },
  withdraw: (requestId) => {
    member.worker.postMessage({ id: requestId, method: "withdraw", args: {}, buf: null });
  },
});

/**
 * The route workers: each boots on its own and answers route_path requests, in order, on the terrain the planner forwarded to it before. The pool holds as many as the memory budget admits: terrain beyond what the budget holds for all of them retires the last ones, and terrain that leaves room, as a design with less terrain does, starts new ones, while each running one keeps the heap of the largest terrain it held.
 * @param {Planner} planner - the planner, which routes jobs itself while every route worker's queue is full
 * @param {import("./rpc.mjs").Arguments} bootArgs - the arguments the planner booted with
 * @returns {Pool} the pool
 */
const createPool = (planner, bootArgs) => {
  /**
   * @type {PoolMember[]}
   */
  const members = Array.from({ length: admitted([], 0).added }, () => createMember(bootArgs));
  // The terrain the route workers hold, so the same terrain is never sent again; a renewed session holds none.
  const held = { meta: "" };
  /**
   * Fit the pool to the budget with the new terrain; no batch runs meanwhile, since the planner answers one request at a time and broadcasts after its reply.
   * @param {number} windowBytes - the bytes of the new terrain
   */
  const admit = (windowBytes) => {
    const { kept, added } = admitted(members, windowBytes);
    for (const member of members.splice(kept)) {
      member.worker.terminate();
    }
    members.push(...Array.from({ length: added }, () => createMember(bootArgs)));
    for (const member of members) {
      member.heapBytes = Math.max(member.heapBytes, windowBytes);
    }
  };
  return {
    // A loaded design replaces the planner's session, and with it the terrain the route workers must hold.
    renew() {
      held.meta = "";
      for (const member of members) {
        sendTo(member, { method: "renew", args: {}, buf: null }, ignoreReport);
      }
    },
    // New terrain reaches every route worker the budget admits with it, before any later route job.
    broadcast(demMeta, buf) {
      const meta = JSON.stringify(demMeta);
      if (meta === held.meta) {
        // The route workers hold this terrain already.
      } else if (meta !== held.meta) {
        held.meta = meta;
        admit(buf.byteLength);
        for (const member of members) {
          sendTo(member, { method: "set_dem", args: { dem_meta: demMeta }, buf }, ignoreReport);
        }
      } else {
        throw new Error("unreachable: the route workers hold the terrain or not");
      }
    },
    // The answers of the jobs of a batch in job order.
    run: async (jobs, tick) =>
      runBatch({
        jobs,
        tick,
        lanes: members.map((member) => laneOf(member)),
        route: (argsJson) => planner.call(planner.session, "route_path", argsJson, undefined),
        schedule: (task) => {
          setTimeout(task, 0);
        },
      }),
  };
};

/**
 * Answer the route batches of the steps of one request with the pool until the reply arrives.
 * @param {Pool} pool - the route workers
 * @param {StepGenerator} generator - the steps of the request
 * @param {IteratorResult<RouteBatch, string>} step - the current step
 * @returns {Promise<string>} the JSON reply
 */
const drive = async (pool, generator, step) => {
  if (step.done === true) {
    return step.value;
  } else if (step.done === false || step.done === undefined) {
    const batch = step.value;
    const answers = await pool.run(batch.jobs.toJs(), (done) => {
      batch.tick(done);
    });
    batch.destroy();
    return drive(pool, generator, generator.next(`[${answers.join(",")}]`));
  } else {
    throw new Error("unreachable: a step is the reply or a route batch");
  }
};

/**
 * One request through the steps of the planner: every route batch it hands out is answered by the pool.
 * @param {Planner} planner - the planner
 * @param {WorkerRequest} request - the request
 * @returns {Promise<string>} the JSON reply
 */
const runSteps = async (planner, request) => {
  const { pool } = runtime;
  if (pool === null) {
    throw new Error("the planner worker has no route pool");
  } else if (pool !== null) {
    const generator = planner.steps(
      planner.session,
      request.method,
      JSON.stringify(request.args),
      pyBuffer(request.buf),
    );
    const text = await drive(pool, generator, generator.next());
    generator.destroy();
    return text;
  } else {
    throw unreachable(pool);
  }
};

/**
 * The planner of this worker, set up for the boot request once the runtime it started loading at once has loaded.
 * @param {WorkerRequest} request - the request
 * @returns {Promise<Planner>} the booted planner
 */
const plannerFor = async ({ method, args }) => {
  if (method === "boot") {
    const { planner, renew } = await runtimeLoad;
    runtime.planner = planner;
    runtime.renew = renew;
    if (IS_PLANNER) {
      runtime.pool = createPool(planner, args);
    } else if (!IS_PLANNER) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  } else if (method !== "boot") {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  if (runtime.planner === null) {
    throw new Error(`${method} arrived before boot`);
  } else if (runtime.planner !== null) {
    return runtime.planner;
  } else {
    throw unreachable(runtime.planner);
  }
};

/**
 * Replace a route worker's session with a fresh one, which holds no design and no terrain yet.
 * @param {Planner} planner - the planner of the route worker
 * @returns {Record<string, never>} the empty reply
 */
const renewSession = (planner) => {
  if (!IS_ROUTE_WORKER || runtime.renew === null) {
    throw new Error("only a booted route worker renews its session");
  } else if (runtime.renew !== null) {
    planner.session.destroy();
    planner.session = runtime.renew();
    return {};
  } else {
    throw unreachable(runtime.renew);
  }
};

/**
 * The JSON reply of one planner request: a route worker answers it in one go, the planner through its steps, whose route batches the pool answers.
 * @param {Planner} planner - the planner
 * @param {WorkerRequest} request - the request
 * @returns {Promise<string>} the JSON reply
 */
const replyText = async (planner, request) => {
  if (IS_ROUTE_WORKER) {
    return planner.call(planner.session, request.method, JSON.stringify(request.args), pyBuffer(request.buf));
  } else if (IS_PLANNER) {
    return runSteps(planner, request);
  } else {
    throw new Error("unreachable: a worker is the planner or a route worker");
  }
};

/**
 * Hand what a state reply changed to the route workers: every loaded design renews them, with or without terrain, before its window reaches them.
 * @param {Pool} pool - the route workers
 * @param {string} method - the request's method
 * @param {WorkerRequest["args"]} args - its arguments
 * @param {WorkerRequest["buf"]} buf - its terrain buffer, if any
 */
const relay = (pool, method, args, buf) => {
  const isLoad = method === "load_project";
  if (isLoad) {
    pool.renew();
  } else if (!isLoad) {
    // Any other state keeps the route workers' sessions.
  } else {
    throw new Error("unreachable: a request loads a design or not");
  }
  const isWindow = buf !== null && WITH_BUFFER.has(method);
  if (isWindow) {
    pool.broadcast(args["dem_meta"], buf);
  } else if (!isWindow) {
    // The request brought no new terrain window.
  } else {
    throw new Error("unreachable: a request brings a terrain window or not");
  }
};

/**
 * The reply of one request; a new terrain window also reaches every route worker.
 * @param {WorkerRequest} request - the request
 * @returns {Promise<import("./rpc.mjs").Reply | Record<string, never>>} the reply
 */
const answer = async (request) => {
  const { method, args, buf } = request;
  const planner = await plannerFor(request);
  if (method === "renew") {
    return renewSession(planner);
  } else if (method !== "renew") {
    const text = await replyText(planner, request);
    /**
     * @type {unknown}
     */
    const parsed = JSON.parse(text);
    const result =
      /**
       * @type {import("./rpc.mjs").Reply}
       */
      (parsed);
    const { pool } = runtime;
    const isRelayed = pool !== null && "state" in result;
    if (isRelayed) {
      relay(pool, method, args, buf);
    } else if (!isRelayed) {
      // No route workers run, or the reply changed no state they hold.
    } else {
      throw new Error("unreachable: a reply reaches the route workers or not");
    }
    return result;
  } else {
    throw new Error("unreachable: a request renews the session or not");
  }
};

/**
 * The error type of a failure: a broken contract or an internal error.
 * @param {unknown} error - what the request threw
 * @returns {"contract" | "internal"} the type
 */
const failureType = (error) => {
  const isContract = typeof error === "object" && error !== null && "type" in error && error.type === "ContractError";
  if (isContract) {
    return "contract";
  } else if (!isContract) {
    return "internal";
  } else {
    throw new Error("unreachable: a failure breaks a contract or not");
  }
};

/**
 * Answer one request with its result or its error.
 * @param {WorkerRequest} request - the request
 */
const handle = async (request) => {
  try {
    postMessage({ id: request.id, result: await answer(request) });
  } catch (error) {
    postMessage({
      id: request.id,
      error: { type: failureType(error), message: messageOf(error), where: request.method },
    });
  }
};

/**
 * Answer a request once every earlier one is answered.
 * @param {Promise<void>} previous - the answers of the earlier requests
 * @param {WorkerRequest} request - the request
 */
const after = async (previous, request) => {
  await previous;
  if (IS_ROUTE_WORKER) {
    // One task passes first, so a withdrawal that arrived meanwhile is read before the job starts; from here on the job has started, and a later withdrawal leaves it to its result.
    await new Promise((resolve) => {
      setTimeout(resolve, 0);
    });
    const isWithdrawn = jobGate.start(request.id);
    if (isWithdrawn) {
      postMessage({ id: request.id, withdrawn: true });
    } else if (!isWithdrawn) {
      await handle(request);
    } else {
      throw new Error("unreachable: a job was withdrawn before it started or not");
    }
  } else if (IS_PLANNER) {
    await handle(request);
  } else {
    throw new Error("unreachable: a worker is the planner or a route worker");
  }
};

addEventListener(
  "message",
  /**
   * Requests are answered one at a time, in arrival order.
   * @param {MessageEvent<WorkerRequest | {runtime: RuntimeFile[]}>} event - the request, or a route worker's runtime files
   */
  ({ data }) => {
    if ("runtime" in data) {
      handover.resolve(data.runtime);
    } else if (IS_ROUTE_WORKER && data.method === "withdraw") {
      // Only a job that has not started is withdrawn; one that started answers with its result, so every job gets exactly one reply.
      jobGate.withdraw(data.id);
    } else if (!IS_ROUTE_WORKER || data.method !== "withdraw") {
      if (IS_ROUTE_WORKER) {
        jobGate.arrive(data.id);
      } else if (!IS_ROUTE_WORKER) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      runtime.queue = after(runtime.queue, data);
    } else {
      throw new Error("unreachable: a message hands over the runtime, withdraws a job or is a request");
    }
  },
);
addEventListener("error", (event) => {
  fatal(event.message);
});
addEventListener("unhandledrejection", (event) => {
  fatal(String(event.reason));
});
