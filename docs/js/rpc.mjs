// The clients of the planner and the terrain worker: request ids, replies and progress routing. Every message must be progress, a watchdog notice or the one reply to an open request; anything else is a broken protocol.

/**
 * The terrain description the planner receives with every terrain buffer: the disjoint rectangles of the mosaic, in the order of their values in the buffer.
 * @typedef {{rects: import("./eurodem.mjs").WindowMeta[], alpinfans_version: string}} DemMeta
 */
/**
 * The terrain as the planner receives it.
 * @typedef {object} PlannerWindow
 * @property {DemMeta} meta - the terrain description
 * @property {Float32Array} values - each rectangle's row-major elevations, one after the other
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
 * @typedef {import("./protocol.mjs").Replies[import("./protocol.mjs").Method] | import("./protocol.mjs").RefusedReply | import("./protocol.mjs").ConfirmReply | import("./protocol.mjs").PartReply} Reply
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
 * The request client of a worker that answers `{id, ...message}` with `{id, result}` or `{id, error}` and sends progress and watchdog notices in between.
 * @param {object} options - the worker and the main thread's handlers
 * @param {Worker} options.worker - the worker
 * @param {string} options.name - the worker's name, for the error messages
 * @param {(stage: string, pct: number) => void} options.onProgress - progress of a stage
 * @param {(stage: string) => void} options.onSlow - a download stalled
 * @param {(message: string) => void} options.onFatal - the worker stopped
 * @returns {(message: Arguments, transfer: Transferable[]) => Promise<unknown>} one request and its answer
 */
export const createClient = ({ worker, name, onProgress, onSlow, onFatal }) => {
  /**
   * @type {Map<number, {resolve: (result: unknown) => void, reject: (error: Error) => void}>}
   */
  const pending = new Map();
  const counter = { next: 1 };

  /**
   * Settle the open request a reply answers.
   * @param {{id: number, result: unknown} | {id: number, error: WorkerFailure}} data - the reply
   */
  const settle = (data) => {
    const request = pending.get(data.id);
    if (request === undefined) {
      throw new Error(`the ${name} answered the unknown or already answered request ${String(data.id)}`);
    } else if ("error" in data) {
      pending.delete(data.id);
      request.reject(new WorkerError(data.error));
    } else if ("result" in data) {
      pending.delete(data.id);
      request.resolve(data.result);
    } else {
      throw new Error("unreachable: a reply carries a result or an error");
    }
  };

  worker.addEventListener(
    "message",
    /**
     * One message of the worker.
     * @param {MessageEvent<{progress: string, pct: number} | {slow: string} | {id: number, result: unknown} | {id: number, error: WorkerFailure}>} event - the message
     */
    ({ data }) => {
      if ("progress" in data) {
        const isFatal = data.pct === -1;
        const isProgress = !isFatal;
        if (isFatal) {
          onFatal(data.progress);
        } else if (isProgress) {
          onProgress(data.progress, data.pct);
        } else {
          throw new Error("unreachable: a progress message is fatal or not");
        }
      } else if ("slow" in data) {
        onSlow(data.slow);
      } else if (!("id" in data) || typeof data.id !== "number") {
        throw new Error(`the ${name} sent a message that is no progress and no reply: ${JSON.stringify(data)}`);
      } else if (typeof data.id === "number") {
        settle(data);
      } else {
        throw new Error("unreachable: a message is progress, a watchdog notice or a reply");
      }
    },
  );
  worker.addEventListener("error", (event) => {
    onFatal(event.message);
  });

  /**
   * One request and its answer.
   * @param {Arguments} message - the request without its id
   * @param {Transferable[]} transfer - what it transfers
   * @returns {Promise<unknown>} the answer
   */
  const request = async (message, transfer) =>
    new Promise((resolve, reject) => {
      const id = counter.next;
      counter.next += 1;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, ...message }, transfer);
    });
  return request;
};

/**
 * The planner client.
 * @param {object} options - the worker and the main thread's handlers
 * @param {Worker} options.worker - the planner worker
 * @param {(stage: string, pct: number) => void} options.onProgress - progress of a stage
 * @param {(stage: string) => void} options.onSlow - a download stalled
 * @param {(message: string) => void} options.onFatal - the worker stopped
 * @returns {{call: <M extends import("./protocol.mjs").Method>(method: M, args: Arguments, buffer: Float32Array | null) => Promise<import("./protocol.mjs").Replies[M] | import("./protocol.mjs").RefusedReply | import("./protocol.mjs").ConfirmReply | import("./protocol.mjs").PartReply>}} the client
 */
export const createRpc = ({ worker, onProgress, onSlow, onFatal }) => {
  const request = createClient({ worker, name: "planner", onProgress, onSlow, onFatal });

  /**
   * One request and its reply.
   * @template {import("./protocol.mjs").Method} M
   * @param {M} method - the planner method
   * @param {Arguments} args - its arguments
   * @param {Float32Array | null} buffer - the terrain buffer, transferred
   * @returns {Promise<import("./protocol.mjs").Replies[M] | import("./protocol.mjs").RefusedReply | import("./protocol.mjs").ConfirmReply | import("./protocol.mjs").PartReply>} the reply
   */
  const call = async (method, args, buffer) => {
    const transfer = [buffer].filter((item) => item !== null).map((item) => item.buffer);
    const reply = await request({ method, args, buf: buffer }, transfer);
    // The planner answers each method with the reply of that method, a refusal, or the question of an edit that discards proposals.
    return (
      /**
       * @type {import("./protocol.mjs").Replies[M] | import("./protocol.mjs").RefusedReply | import("./protocol.mjs").ConfirmReply | import("./protocol.mjs").PartReply}
       */
      (reply)
    );
  };
  return { call };
};
