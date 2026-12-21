// The one client of the planner worker: request ids, replies, progress routing and the terrain-growth path.

/**
 * The terrain window description the planner receives with every terrain buffer.
 * @typedef {import("./eurodem.mjs").WindowMeta & {alpinfans_version: string}} DemMeta
 */
/**
 * A terrain window as the planner receives it.
 * @typedef {object} PlannerWindow
 * @property {DemMeta} meta - the window description
 * @property {Float32Array} values - the row-major elevations
 */
/**
 * How a request failed inside a worker.
 * @typedef {object} WorkerFailure
 * @property {string} type - contract, internal or terrain
 * @property {string} where - the method or operation
 * @property {string} message - the details
 */
/**
 * Any reply of the planner.
 * @typedef {import("./protocol.mjs").Replies[import("./protocol.mjs").Method] | import("./protocol.mjs").RefusedReply | import("./protocol.mjs").WindowReply} Reply
 */
/**
 * A message of the planner worker: progress, a watchdog notice, or the answer to one request.
 * @typedef {{progress: string, pct: number} | {slow: string} | {id: number, result: Reply} | {id: number, error: WorkerFailure}} PlannerMessage
 */
/**
 * The arguments of a request.
 * @typedef {Readonly<Record<string, unknown>>} Arguments
 */

/**
 * A request that failed inside a worker, with the worker's own description of the failure.
 */
export class WorkerError extends Error {
  /**
   * A request that failed inside a worker.
   * @param {WorkerFailure} error - how it failed
   * @param {ErrorOptions} [options] - the standard error options
   */
  constructor(error, options) {
    super(`${error.type} error in ${error.where}: ${error.message}`, options);
    this.name = "WorkerError";
    this.error = error;
  }
}

/**
 * The planner client.
 * @param {object} options - the worker and the main thread's handlers
 * @param {Worker} options.worker - the planner worker
 * @param {(stage: string, pct: number) => void} options.onProgress - progress of a stage
 * @param {(stage: string) => void} options.onSlow - a download stalled
 * @param {(message: string) => void} options.onFatal - the worker stopped
 * @param {(bbox: import("./protocol.mjs").Box) => Promise<PlannerWindow>} options.growTerrain - load a larger window
 * @returns {{call: <M extends import("./protocol.mjs").Method>(method: M, args: Arguments, buffer: Float32Array | null) => Promise<import("./protocol.mjs").Replies[M] | import("./protocol.mjs").RefusedReply>}} the client
 */
export const createRpc = ({ worker, onProgress, onSlow, onFatal, growTerrain }) => {
  /**
   * @type {Map<number, {resolve: (reply: Reply) => void, reject: (error: Error) => void}>}
   */
  const pending = new Map();
  const counter = { next: 1 };
  worker.addEventListener(
    "message",
    /**
     * One message of the worker.
     * @param {MessageEvent<PlannerMessage>} event - the message
     * @throws {Error} when the reply answers no pending request
     */
    ({ data }) => {
      if ("progress" in data) {
        if (data.pct === -1) {
          onFatal(data.progress);
        } else {
          onProgress(data.progress, data.pct);
        }
        return;
      }
      if ("slow" in data) {
        onSlow(data.slow);
        return;
      }
      const request = pending.get(data.id);
      if (request === undefined) {
        throw new Error(`the planner answered the unknown request ${String(data.id)}`);
      }
      pending.delete(data.id);
      if ("error" in data) {
        request.reject(new WorkerError(data.error));
      } else {
        request.resolve(data.result);
      }
    },
  );
  worker.addEventListener("error", (event) => {
    onFatal(event.message);
  });

  /**
   * Send one request and wait for its reply.
   * @param {string} method - the planner method
   * @param {Arguments} args - its arguments
   * @param {Float32Array | null} buffer - the terrain buffer, transferred
   * @returns {Promise<Reply>} the reply
   */
  const send = async (method, args, buffer) =>
    new Promise((resolve, reject) => {
      const id = counter.next;
      counter.next += 1;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, method, args, buf: buffer }, buffer === null ? [] : [buffer.buffer]);
    });

  /**
   * Repeat a request on a larger window: with set_dem first, or, for a request that carries its own window, with the larger window in its place.
   * @param {object} request - the request and the window
   * @param {string} request.method - the planner method
   * @param {Arguments} request.args - its arguments
   * @param {Float32Array | null} request.buffer - the request's own terrain buffer
   * @param {PlannerWindow} request.grown - the larger window
   * @returns {Promise<Reply>} the reply on the larger window
   */
  const repeat = async ({ method, args, buffer, grown }) => {
    if (buffer === null) {
      await send("set_dem", { dem_meta: grown.meta }, grown.values);
      return send(method, args, null);
    }
    return send(method, { ...args, dem_meta: grown.meta }, grown.values);
  };

  /**
   * A request that needs terrain beyond the loaded window loads a larger one and repeats once; a second needs_window for the same request is a broken contract.
   * @template {import("./protocol.mjs").Method} M
   * @param {M} method - the planner method
   * @param {Arguments} args - its arguments
   * @param {Float32Array | null} buffer - the terrain buffer, transferred
   * @returns {Promise<import("./protocol.mjs").Replies[M] | import("./protocol.mjs").RefusedReply>} the reply
   * @throws {Error} when the request needs terrain again after the window grew
   */
  const call = async (method, args, buffer) => {
    const first = await send(method, args, buffer);
    const reply =
      "needs_window" in first
        ? await repeat({ method, args, buffer, grown: await growTerrain(first.needs_window) })
        : first;
    if ("needs_window" in reply) {
      throw new Error(`${method} needs terrain again after the window grew`);
    }
    // The planner answers each method with the reply of that method or a refusal.
    return (
      /**
       * @type {import("./protocol.mjs").Replies[M] | import("./protocol.mjs").RefusedReply}
       */
      (reply)
    );
  };
  return { call };
};
