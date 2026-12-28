/*
Hugging Face client: dataset files, DEM ranges and the bounded retry of transient failures; nothing is stored beyond the session.
No DOM access: the main thread, the terrain worker and the planner worker (runtime files) all import it.
*/
import { COVERAGE } from "./eurodem.mjs";
import { itemAt, unreachable } from "./strict.mjs";
import { MS_PER_S } from "./state.mjs";

// The only retry policy for external downloads (CHOICE architecture values, kept here and nowhere else in JS).
export const RETRIES = 3;
export const BACKOFF_S = 1.5;
export const WATCHDOG_S = 25;

// The two published Hugging Face datasets; a session reads each at the one commit its main branch named at boot, so a publication during the session never mixes revisions.
const HF = "https://huggingface.co/";
export const AREAS_REPO = "MichaelMedek/alpinfans_ski_areas";
export const DEM_REPO = "MichaelMedek/alps_eurodem";
const DEM_FILE = "alps_dem.tif";
// A commit sha (40 hex digits), the immutable name of one revision.
const COMMIT_SHA = /^[\da-f]{40}$/u;
const HTTP_OK = 200;
const HTTP_PARTIAL = 206;
const HTTP_TOO_MANY = 429;
const HTTP_SERVER_ERROR = 500;
// Area files are sharded by the first characters of their id.
const SHARD_CHARS = 2;
// A digest byte as two hex digits.
const HEX_BASE = 16;

// The platform fetch, captured at import: the planner worker routes Pyodide's own fetch calls through this module.
const platformFetch = fetch.bind(globalThis);
// The only origins a download may start at: Hugging Face, and the app's own folder (the vendored runtime and rules.json). Hugging Face redirects large files to its CDN hosts, which the browser follows itself.
const ALLOWED_ORIGINS = new Set([new URL(HF).origin, new URL(import.meta.url).origin]);

/**
 * A half-open byte range [start, end), or null for the whole file.
 * @typedef {[number, number] | null} ByteRange
 */
/**
 * A download request.
 * @typedef {object} Download
 * @property {string} url - the file
 * @property {ByteRange} range - the bytes to load
 * @property {(received: number, total: number) => void} onBytes - progress in bytes; total 0 when unknown
 * @property {() => void} onSlow - called when no byte arrived for WATCHDOG_S seconds
 */
/**
 * A completed download.
 * @typedef {object} Downloaded
 * @property {Uint8Array<ArrayBuffer>} bytes - the body
 * @property {string | null} contentType - its content type
 */
/**
 * The watchdog of one attempt: it aborts the download when no byte arrives for WATCHDOG_S seconds.
 * @typedef {object} Watchdog
 * @property {AbortController} controller - aborts the download
 * @property {ReturnType<typeof setTimeout> | undefined} timer - the pending timeout
 * @property {boolean} isStalled - whether it fired
 * @property {() => void} onSlow - called when it fires
 */
/**
 * The session's pinned revisions: the dataset folder and the DEM file, each at one immutable commit.
 * @typedef {object} Pinned
 * @property {string} areas - the URL of the dataset folder at its commit, ending in a slash
 * @property {string} dem - the URL of the DEM file at its commit
 */
/**
 * The data version of the HF dataset.
 * @typedef {object} DataVersion
 * @property {string} alpinfans_version - the alpinfans data version
 * @property {string} built_utc - build time
 * @property {number} n_areas - number of areas
 */

/**
 * Wait the given seconds.
 * @param {number} seconds - the delay
 * @returns {Promise<void>} resolves after the delay
 */
const sleep = async (seconds) =>
  new Promise((resolve) => {
    setTimeout(resolve, MS_PER_S * seconds);
  });

/**
 * A downloaded file that breaks the data contract: the crash screen names it as such.
 */
export class ContractError extends Error {
  /**
   * A broken data contract.
   * @param {string} message - what breaks it
   * @param {ErrorOptions} [options] - the standard error options
   */
  constructor(message, options) {
    super(message, options);
    this.name = "ContractError";
  }
}

// The only failures a retry can change, marked where they arise: the network itself failed (a rejected fetch or body read, a transient status, a body cut short, a stall). Every other failure, one a progress or slowness observer throws included, reaches the crash screen at once.
const TRANSIENT = new WeakSet();

/**
 * Mark a failure as transient where it arises.
 * @param {Error} error - the failure
 * @returns {Error} the same failure
 */
const transient = (error) => {
  TRANSIENT.add(error);
  return error;
};

/**
 * Whether a thrown value is a transient failure.
 * @param {unknown} thrown - the thrown value
 * @returns {boolean} true for a transient failure
 */
const isTransient = (thrown) => typeof thrown === "object" && thrown !== null && TRANSIENT.has(thrown);

/**
 * The message of a thrown value; fetch, the body reader and this module throw only errors.
 * @param {unknown} thrown - the thrown value
 */
const messageOf = (thrown) => {
  const hasMessage = typeof thrown === "object" && thrown !== null && "message" in thrown;
  if (hasMessage) {
    return String(thrown.message);
  } else if (!hasMessage) {
    throw new TypeError(`a download failed with ${String(thrown)}, which is no error`);
  } else {
    throw new Error("unreachable: a thrown value carries a message or not");
  }
};

/**
 * Await one network step, a fetch or a body read: its rejection is a transport failure, so it comes back marked transient.
 * @template T
 * @param {string} url - the file
 * @param {() => Promise<T>} step - the network step
 * @returns {Promise<T>} its result
 */
const overNetwork = async (url, step) => {
  try {
    return await step();
  } catch (error) {
    throw transient(new Error(`network failure for ${url}: ${messageOf(error)}`, { cause: error }));
  }
};

/**
 * Server errors and rate limiting are transient; every other unexpected status is permanent.
 * @param {number} status - the HTTP status
 * @returns {boolean} true for a transient status
 */
const isTransientStatus = (status) => status >= HTTP_SERVER_ERROR || status === HTTP_TOO_MANY;

/**
 * Restart the watchdog's timer.
 * @param {Watchdog} watchdog - the watchdog
 */
const arm = (watchdog) => {
  clearTimeout(watchdog.timer);
  watchdog.timer = setTimeout(() => {
    watchdog.isStalled = true;
    watchdog.onSlow();
    watchdog.controller.abort();
  }, MS_PER_S * WATCHDOG_S);
};

/**
 * The status a complete answer has: 200 for a whole file, 206 for a range.
 * @param {ByteRange} range - the requested range
 */
const expectedStatus = (range) => {
  const isWhole = range === null;
  const isPart = !isWhole;
  if (isWhole) {
    return HTTP_OK;
  } else if (isPart) {
    return HTTP_PARTIAL;
  } else {
    throw new Error("unreachable: a download is a whole file or a range");
  }
};

/**
 * Fail unless the response has the expected status.
 * @param {Response} response - the response
 * @param {ByteRange} range - the requested range
 * @param {string} url - the file
 */
const checkStatus = (response, range, url) => {
  if (response.status === expectedStatus(range)) {
    // The answer is complete.
  } else if (isTransientStatus(response.status)) {
    throw transient(new Error(`HTTP ${String(response.status)} for ${url}`));
  } else if (!isTransientStatus(response.status)) {
    throw new Error(`HTTP ${String(response.status)} for ${url}`);
  } else {
    throw new Error("unreachable: a status is the expected, a transient or a permanent one");
  }
};

// The Content-Range header of a partial response: bytes <first>-<last>/<size>, the size * when unknown.
const CONTENT_RANGE = /^bytes (?<first>\d+)-(?<last>\d+)\/(?<size>\d+|\*)$/u;

/**
 * Whether a Content-Range header and the Content-Length header name exactly the requested bytes, of a file that holds them all.
 * @param {Headers} headers - the response headers
 * @param {string} header - the Content-Range header
 * @param {[number, number]} range - the requested half-open range
 * @returns {boolean} true when they name exactly these bytes
 */
const headerNamesRange = (headers, header, [start, end]) => {
  const match = CONTENT_RANGE.exec(header);
  if (match === null || match.groups === undefined) {
    return false;
  } else if (match.groups !== undefined) {
    const { first, last, size } = match.groups;
    const length = headers.get("content-length");
    return (
      Number(first) === start &&
      Number(last) === end - 1 &&
      (size === "*" || Number(size) >= end) &&
      (length === null || Number(length) === end - start)
    );
  } else {
    throw new Error("unreachable: a Content-Range header matches its form or not");
  }
};

/**
 * Whether the Content-Range and Content-Length headers of a partial response name exactly the requested bytes, of a file that holds them all: every range the app requests lies inside the file.
 * @param {Headers} headers - the response headers
 * @param {[number, number]} range - the requested half-open range
 * @returns {boolean} true when they name exactly these bytes
 */
const namesRange = (headers, range) => {
  const header = headers.get("content-range");
  if (header === null) {
    return false;
  } else if (header !== null) {
    return headerNamesRange(headers, header, range);
  } else {
    throw unreachable(header);
  }
};

/**
 * Fail unless a partial response names exactly the requested bytes. A server that answers other bytes breaks the contract, which no retry changes, so nothing of it is decoded.
 * @param {Response} response - the partial response
 * @param {[number, number]} range - the requested half-open range
 * @param {string} url - the file
 */
const checkContentRange = (response, range, url) => {
  const isNamed = namesRange(response.headers, range);
  if (isNamed) {
    // The headers name exactly the requested bytes.
  } else if (!isNamed) {
    throw new ContractError(
      `${url} answered the range ${String(range[0])}-${String(range[1] - 1)} with Content-Range ${String(response.headers.get("content-range"))}`,
    );
  } else {
    throw new Error("unreachable: the headers name the requested bytes or not");
  }
};

/**
 * The expected body length in the units the body reader counts, the decoded bytes, and whether the received bytes can be checked against it.
 * The Content-Length of an encoded body counts its compressed bytes, which the reader never sees, so such a body's length is unknown.
 * @param {Response} response - the response
 * @param {ByteRange} range - the requested range
 * @returns {{total: number, isChecked: boolean}} the length, 0 when unknown (progress then fills the file's share once it is complete)
 */
const expectedLength = (response, range) => {
  if (range !== null) {
    return { total: range[1] - range[0], isChecked: true };
  } else if (range === null) {
    const length = response.headers.get("content-length");
    const isUnknown = length === null || response.headers.has("content-encoding");
    const isKnown = !isUnknown;
    if (isUnknown) {
      return { total: 0, isChecked: false };
    } else if (isKnown) {
      return { total: Number(length), isChecked: true };
    } else {
      throw new Error("unreachable: a body length is known or not");
    }
  } else {
    throw unreachable(range);
  }
};

/**
 * The received chunks of a body.
 * @typedef {object} Body
 * @property {Uint8Array[]} chunks - the chunks so far
 * @property {number} received - their bytes
 * @property {number} total - the expected bytes, 0 when unknown
 */

/**
 * Read the rest of a body, reporting bytes and re-arming the watchdog after every chunk; only a failed read is a transport failure.
 * @param {ReadableStreamDefaultReader<Uint8Array>} reader - the body reader
 * @param {Body} body - the chunks so far
 * @param {{url: string, onBytes: Download["onBytes"], watchdog: Watchdog}} observers - the file, progress and the watchdog
 * @returns {Promise<void>} resolves at the end of the body
 */
const readBody = async (reader, body, observers) => {
  for (;;) {
    const { done, value } = await overNetwork(observers.url, async () => reader.read());
    if (done) {
      return;
    } else if (!done) {
      body.chunks.push(value);
      body.received += value.length;
      observers.onBytes(body.received, body.total);
      arm(observers.watchdog);
    } else {
      throw new Error("unreachable: a body read ends the body or carries a chunk");
    }
  }
};

/**
 * Join chunks into one array.
 * @param {Body} body - the received chunks
 * @returns {Uint8Array<ArrayBuffer>} their bytes
 */
const joined = (body) => {
  const bytes = new Uint8Array(body.received);
  let at = 0;
  for (const chunk of body.chunks) {
    bytes.set(chunk, at);
    at += chunk.length;
  }
  return bytes;
};

/**
 * The request headers of a download: a Range header for a range, none for a whole file.
 * @param {ByteRange} range - the requested range
 * @returns {Record<string, string>} the headers
 */
const rangeHeaders = (range) => {
  const isWhole = range === null;
  const isPart = !isWhole;
  if (isWhole) {
    return {};
  } else if (isPart) {
    return { Range: `bytes=${String(range[0])}-${String(range[1] - 1)}` };
  } else {
    throw new Error("unreachable: a download is a whole file or a range");
  }
};

/**
 * Fetch and stream one body under a watchdog.
 * @param {Download} request - the download
 * @param {Watchdog} watchdog - the attempt's watchdog
 * @returns {Promise<Downloaded>} the body and its content type
 */
const download = async ({ url, range, onBytes }, watchdog) => {
  const headers = rangeHeaders(range);
  const response = await overNetwork(url, async () =>
    // The browser keeps only the current design persistently, so no controlled download is kept in its HTTP cache either.
    platformFetch(url, { headers, signal: watchdog.controller.signal, cache: "no-store" }),
  );
  checkStatus(response, range, url);
  if (range !== null) {
    checkContentRange(response, range, url);
  } else if (range === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  const { total, isChecked } = expectedLength(response, range);
  if (response.body === null) {
    throw new Error(`${url} returned no body`);
  } else if (response.body !== null) {
    /**
     * @type {Body}
     */
    const body = { chunks: [], received: 0, total };
    await readBody(response.body.getReader(), body, { url, onBytes, watchdog });
    // A body cut short is a dropped connection, a transient failure.
    if (isChecked && body.received !== total) {
      throw transient(new Error(`${url} returned ${String(body.received)} of ${String(total)} bytes`));
    } else if (!isChecked || body.received === total) {
      return { bytes: joined(body), contentType: response.headers.get("content-type") };
    } else {
      throw new Error("unreachable: a body is cut short or not");
    }
  } else {
    throw unreachable(response.body);
  }
};

/**
 * One attempt: stream the body, report bytes, abort when no byte arrives for WATCHDOG_S seconds.
 * @param {Download} request - the download
 * @returns {Promise<Downloaded>} the body and its content type
 */
const attempt = async (request) => {
  /**
   * @type {Watchdog}
   */
  const watchdog = { controller: new AbortController(), timer: undefined, isStalled: false, onSlow: request.onSlow };
  arm(watchdog);
  try {
    return await download(request, watchdog);
  } catch (error) {
    // The stall aborts the download, so the transport failure it causes is reported as the stall.
    const isStall = watchdog.isStalled && isTransient(error);
    if (isStall) {
      throw transient(new Error(`no progress for ${String(WATCHDOG_S)} s: ${request.url}`, { cause: error }));
    } else if (!isStall) {
      throw error;
    } else {
      throw new Error("unreachable: a failure is the stall or not", { cause: error });
    }
  } finally {
    clearTimeout(watchdog.timer);
  }
};

/**
 * The attempt after the given number of retries, and the following ones while failures stay transient.
 * @param {Download} request - the download
 * @param {number} retry - retries so far
 * @returns {Promise<Downloaded>} the body and its content type
 */
const attemptFrom = async (request, retry) => {
  if (retry > 0) {
    await sleep(BACKOFF_S * retry);
  } else if (retry <= 0) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  try {
    return await attempt(request);
  } catch (error) {
    if (!isTransient(error)) {
      throw error;
    } else if (retry === RETRIES) {
      throw new Error(`download failed after ${String(RETRIES)} retries: ${request.url}: ${messageOf(error)}`, {
        cause: error,
      });
    } else if (retry !== RETRIES) {
      return attemptFrom(request, retry + 1);
    } else {
      throw new Error("unreachable: a transient failure is the last retry or not", { cause: error });
    }
  }
};

/**
 * Download with RETRIES retries of transient failures and linear backoff; after the last failure, or at once for a
 * permanent one, the error reaches the crash screen.
 * @param {Download} request - the download; `range` is a half-open byte range [start, end) or null
 * @returns {Promise<Downloaded>} the body and its content type
 */
export const fetchWithRetry = async ({ url, range, onBytes, onSlow }) => {
  const isAllowed = ALLOWED_ORIGINS.has(new URL(url).origin);
  const isForeign = !isAllowed;
  // A retry reads the body again from its first byte; the bytes reported are the most any attempt received, so its progress never goes back.
  const most = { received: 0 };
  /**
   * Report the most bytes any attempt received so far.
   * @param {number} received - the bytes this attempt received
   * @param {number} total - the expected bytes, 0 when unknown
   */
  const onMost = (received, total) => {
    most.received = Math.max(most.received, received);
    onBytes(most.received, total);
  };
  if (isAllowed) {
    return attemptFrom({ url, range, onBytes: onMost, onSlow }, 0);
  } else if (isForeign) {
    throw new Error(`a download from ${url} starts outside Hugging Face and the app's own folder`);
  } else {
    throw new Error("unreachable: an origin is allowed or not");
  }
};

/**
 * The bytes of a vendored runtime file, checked against the SHA-256 its manifest pins, so a stale or altered file never runs next to the app it does not belong to.
 * @param {object} file - the file
 * @param {string} file.path - its path in the vendor folder
 * @param {Uint8Array<ArrayBuffer>} file.bytes - its bytes
 * @param {string} file.sha256 - the hex digest the manifest pins
 * @returns {Promise<Uint8Array<ArrayBuffer>>} the bytes
 */
export const checkedVendored = async ({ path, bytes, sha256 }) => {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  const hex = [...digest].map((byte) => byte.toString(HEX_BASE).padStart(2, "0")).join("");
  const isPinned = hex === sha256;
  const isAltered = !isPinned;
  if (isPinned) {
    return bytes;
  } else if (isAltered) {
    throw new ContractError(`the vendored runtime file ${path} does not match VERSIONS.json`);
  } else {
    throw new Error("unreachable: a digest matches or not");
  }
};

/**
 * The bytes of a download; nothing is kept beyond the session's memory, so every session downloads afresh.
 * @param {Download} request - the download
 * @returns {Promise<Uint8Array<ArrayBuffer>>} the bytes
 */
export const downloadBytes = async ({ url, range, onBytes, onSlow }) => {
  const { bytes } = await fetchWithRetry({ url, range, onBytes, onSlow });
  return bytes;
};

/**
 * A downloaded JSON file, parsed; its shape is checked where it is used.
 * @param {Omit<Download, "range">} request - the file
 * @returns {Promise<unknown>} the parsed JSON
 */
export const downloadJson = async ({ url, onBytes, onSlow }) => {
  const bytes = await downloadBytes({ url, range: null, onBytes, onSlow });
  /**
   * @type {unknown}
   */
  const parsed = JSON.parse(new TextDecoder().decode(bytes));
  return parsed;
};

/**
 * Whether a parsed value is a JSON object.
 * @param {unknown} value - the parsed value
 * @returns {value is Record<string, unknown>} true for an object
 */
const isRecord = (value) => typeof value === "object" && value !== null && !Array.isArray(value);

/**
 * Check the documented keys and types of version.json.
 * @param {unknown} version - the parsed file
 * @returns {DataVersion} the data version
 */
const parseVersion = (version) => {
  if (!isRecord(version)) {
    throw new Error("version.json is not an object");
  } else if (isRecord(version)) {
    const missing = ["alpinfans_version", "built_utc", "n_areas"].find((key) => !Object.hasOwn(version, key));
    const { alpinfans_version: alpinfansVersion, built_utc: builtUtc, n_areas: nAreas } = version;
    if (missing !== undefined) {
      throw new Error(`version.json lacks ${missing}`);
    } else if (typeof alpinfansVersion !== "string" || typeof builtUtc !== "string" || typeof nAreas !== "number") {
      throw new TypeError("version.json holds a key of the wrong type");
    } else if (typeof nAreas === "number") {
      return { alpinfans_version: alpinfansVersion, built_utc: builtUtc, n_areas: nAreas };
    } else {
      throw new Error("unreachable: version.json holds its documented types or not");
    }
  } else {
    throw new Error("unreachable: version.json is an object or not");
  }
};

/**
 * The API address of the current commit of a dataset's main branch; only the sha is expanded, so the answer stays tiny.
 * @param {string} repo - the dataset
 */
export const revisionUrl = (repo) => `${HF}api/datasets/${repo}/revision/main?expand%5B%5D=sha`;

/**
 * The folder of a dataset at one commit.
 * @param {string} repo - the dataset
 * @param {string} sha - the commit
 * @returns {string} the folder URL, ending in a slash
 */
const resolveUrl = (repo, sha) => `${HF}datasets/${repo}/resolve/${sha}/`;

/**
 * The current commit of a dataset's main branch.
 * @param {string} repo - the dataset
 * @param {Pick<Download, "onBytes" | "onSlow">} observers - progress and the watchdog message
 * @returns {Promise<string>} the commit sha
 */
const fetchSha = async (repo, { onBytes, onSlow }) => {
  const revision = await downloadJson({ url: revisionUrl(repo), onBytes, onSlow });
  if (!isRecord(revision) || typeof revision["sha"] !== "string" || !COMMIT_SHA.test(revision["sha"])) {
    throw new Error(`the revision of ${repo} names no commit sha`);
  } else if (typeof revision["sha"] === "string") {
    return revision["sha"];
  } else {
    throw new Error("unreachable: a revision names a commit sha or not");
  }
};

/**
 * Pin both datasets once per session: every later file of the session is read at these commits.
 * @param {Pick<Download, "onBytes" | "onSlow">} observers - progress and the watchdog message
 * @returns {Promise<Pinned>} the pinned dataset folder and DEM file
 */
export const pinRevisions = async (observers) => {
  const [areas, dem] = await Promise.all([fetchSha(AREAS_REPO, observers), fetchSha(DEM_REPO, observers)]);
  return { areas: resolveUrl(AREAS_REPO, areas), dem: `${resolveUrl(DEM_REPO, dem)}${DEM_FILE}` };
};

/**
 * The data version of the pinned dataset.
 * @param {Pick<Download, "onBytes" | "onSlow"> & {pinned: Pinned}} request - the pinned revisions, progress and the watchdog message
 * @returns {Promise<DataVersion>} the data version
 */
export const fetchVersion = async ({ pinned, onBytes, onSlow }) =>
  parseVersion(await downloadJson({ url: `${pinned.areas}version.json`, onBytes, onSlow }));

/**
 * The URL of an area file; only an id of the search index names one, so no id, such as one a design file lists, can reach another file or dataset.
 * @param {Pinned} pinned - the pinned revisions
 * @param {ReadonlySet<string>} indexIds - the ids of the search index
 * @param {string} id - the area id
 */
export const areaUrl = (pinned, indexIds, id) => {
  const isIndexed = indexIds.has(id);
  const isForeign = !isIndexed;
  if (isIndexed) {
    return `${pinned.areas}areas/${id.slice(0, SHARD_CHARS)}/${id}.geojson`;
  } else if (isForeign) {
    throw new ContractError(`the area id ${JSON.stringify(id)} is no id of the search index`);
  } else {
    throw new Error("unreachable: an id is in the search index or not");
  }
};

/**
 * The URL of the landscape index of the pinned dataset, which lists every landscape cell with its box.
 * @param {string} folder - the dataset folder at its pinned commit, ending in a slash
 */
export const landscapeIndexUrl = (folder) => `${folder}landscape.json`;

/**
 * The URL of a landscape cell; only a cell the landscape index lists names one, as only an indexed id names an area file.
 * @param {string} folder - the dataset folder at its pinned commit, ending in a slash
 * @param {ReadonlyMap<string, unknown>} listed - the cells of the landscape index by name
 * @param {string} key - the cell's name
 */
export const landscapeCellUrl = (folder, listed, key) => {
  const isListed = listed.has(key);
  const isForeign = !isListed;
  if (isListed) {
    return `${folder}landscape/${key}.json`;
  } else if (isForeign) {
    throw new ContractError(`the landscape cell ${JSON.stringify(key)} is no cell of landscape.json`);
  } else {
    throw new Error("unreachable: a cell is in the landscape index or not");
  }
};

// --- the dataset contract -------------------------------------------------------------------------------------------
// Every downloaded index and area file is checked whole, before any filter or clip can drop a part of it: a
// broken record must crash, never disappear. The planner checks every feature it receives again on import.

/**
 * @typedef {import("./state.mjs").IndexRow} IndexRow
 * @typedef {import("./state.mjs").Area} Area
 */

const AREA_KEYS = ["type", "id", "name", "bbox", "features", "places"];
// The kinds of named terrain point of an area's place layer, and the size of its rows [name, kind, lon, lat, ele].
const PLACE_KINDS = new Set(["peak", "saddle", "col", "ridge", "valley", "hut", "lake", "locality"]);
const PLACE_ROW_SIZE = 5;
const PLACE_NUMBERS = 3;
const FEATURE_KEYS = ["type", "geometry", "properties"];
const GEOMETRY_KEYS = ["type", "coordinates"];
// The text and number attributes of each feature kind besides its kind, as the planner defines them, the numbers the planner reads, which are never null, and whether a lift may be mapped as several parts. Every other number is null where the source omits it, and a feature carries every other attribute the source publishes.
export const FEATURE_SCHEMA = Object.freeze({
  lift: {
    texts: ["id", "name", "ref", "type", "status", "area"],
    required: ["id", "type"],
    numbers: ["capacity", "duration", "occupancy", "bubble", "heating", "sections", "length", "ele_min", "ele_max"],
    published: ["capacity", "duration", "occupancy", "length"],
    isMulti: true,
  },
  run: {
    texts: ["id", "name", "ref", "diff", "use", "groom", "status", "conv", "area"],
    required: ["id"],
    numbers: ["lit", "oneway"],
    published: [],
    isMulti: false,
  },
});
// [w, s, e, n], [lon, lat], the least parts of a line or a MultiLineString, and an index row.
const BBOX_SIZE = 4;
const POSITION_SIZE = 2;
const MIN_PARTS = 2;
const INDEX_ROW_SIZE = 8;

/**
 * Whether a parsed value is a finite number.
 * @param {unknown} value - the parsed value
 * @returns {value is number} true for a finite number
 */
const isNumber = (value) => typeof value === "number" && Number.isFinite(value);

/**
 * Order strings by their UTF-16 code units.
 * @param {string} left - one string
 * @param {string} right - the other
 * @returns {number} negative, zero or positive
 */
const byCodeUnits = (left, right) => {
  if (left < right) {
    return -1;
  } else if (left > right) {
    return 1;
  } else if (left === right) {
    return 0;
  } else {
    throw new Error("unreachable: two strings are ordered or equal");
  }
};

/**
 * An object holding exactly the given keys.
 * @param {unknown} value - the parsed value
 * @param {readonly string[]} keys - the keys it holds, no more and no fewer
 * @param {string} where - the location named in the error
 * @returns {Record<string, unknown>} the object
 */
export const exactKeys = (value, keys, where) => {
  if (!isRecord(value)) {
    throw new ContractError(`${where} is no object`);
  } else if (isRecord(value)) {
    const own = Object.keys(value).toSorted(byCodeUnits);
    const want = keys.toSorted(byCodeUnits);
    if (own.join(",") !== want.join(",")) {
      throw new ContractError(`${where} holds the keys [${own.join(", ")}] instead of [${want.join(", ")}]`);
    } else if (own.join(",") === want.join(",")) {
      return value;
    } else {
      throw new Error("unreachable: an object holds exactly the keys or not");
    }
  } else {
    throw new Error("unreachable: a value is an object or not");
  }
};

/**
 * An object holding at least the given keys; a source may publish more.
 * @param {Record<string, unknown>} value - the object
 * @param {readonly string[]} keys - the keys it must hold
 * @param {string} where - the location named in the error
 */
const requireKeys = (value, keys, where) => {
  const missing = keys.filter((key) => !Object.hasOwn(value, key));
  if (missing.length > 0) {
    throw new ContractError(`${where} lacks the keys [${missing.join(", ")}]`);
  } else if (missing.length === 0) {
    // Every required key is there.
  } else {
    throw new Error("unreachable: some key is missing or none is");
  }
};

/**
 * Whether a number attribute holds what its kind allows: a finite number, or null where the source omits one the planner never reads.
 * @param {unknown} value - the attribute
 * @param {boolean} isPublished - whether the planner reads it
 * @returns {boolean} true when it is allowed
 */
const isAllowedNumber = (value, isPublished) => isNumber(value) || (value === null && !isPublished);

/**
 * An array.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 * @returns {unknown[]} the array
 */
export const arrayOf = (value, where) => {
  if (!Array.isArray(value)) {
    throw new ContractError(`${where} is no array`);
  } else if (Array.isArray(value)) {
    return value;
  } else {
    throw new Error("unreachable: a value is an array or not");
  }
};

/**
 * Check a string.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 */
const checkString = (value, where) => {
  if (typeof value !== "string") {
    throw new ContractError(`${where} is no string`);
  } else if (typeof value === "string") {
    // The value is a string.
  } else {
    throw unreachable(value);
  }
};

/**
 * A text attribute a feature need not hold: a string, or null where the source omits it.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 */
const checkOptionalText = (value, where) => {
  if (value === null) {
    // The source omits it.
  } else if (value !== null) {
    checkString(value, where);
  } else {
    throw new Error("unreachable: a text is null or not");
  }
};

/**
 * An array of the given number of finite numbers.
 * @param {unknown} value - the parsed value
 * @param {number} size - its length
 * @param {string} where - the location named in the error
 * @returns {number[]} the numbers
 */
export const numbersOf = (value, size, where) => {
  const items = arrayOf(value, where);
  const numbers = items.filter((item) => isNumber(item));
  if (items.length !== size || numbers.length !== size) {
    throw new ContractError(`${where} is no array of ${String(size)} finite numbers`);
  } else if (items.length === size && numbers.length === size) {
    return numbers;
  } else {
    throw new Error("unreachable: a value is an array of finite numbers of the size or not");
  }
};

/**
 * Check a bounding box [w, s, e, n] with west <= east and south <= north.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 */
const checkBbox = (value, where) => {
  const [west, south, east, north] = numbersOf(value, BBOX_SIZE, where);
  if (west === undefined || south === undefined || east === undefined || north === undefined) {
    throw new ContractError(`${where} is no box`);
  } else if (west > east || south > north) {
    throw new ContractError(`${where} needs west <= east and south <= north`);
  } else if (west <= east && south <= north) {
    // The box is ordered.
  } else {
    throw new Error("unreachable: a box is ordered or not");
  }
};

/**
 * Check a line of at least two [lon, lat] positions.
 * @param {unknown} value - the parsed coordinates
 * @param {string} where - the location named in the error
 */
const checkLine = (value, where) => {
  const positions = arrayOf(value, where);
  if (positions.length < MIN_PARTS) {
    throw new ContractError(`${where} needs at least two positions`);
  } else if (positions.length >= MIN_PARTS) {
    for (const position of positions) {
      numbersOf(position, POSITION_SIZE, `${where} position`);
    }
  } else {
    throw new Error("unreachable: a line holds two positions or fewer");
  }
};

/**
 * Check a feature's geometry: a line, or, for a lift, a MultiLineString of at least two lines.
 * @param {unknown} value - the parsed geometry
 * @param {boolean} isMulti - whether several parts are allowed
 * @param {string} where - the location named in the error
 */
const checkGeometry = (value, isMulti, where) => {
  const geometry = exactKeys(value, GEOMETRY_KEYS, `${where}.geometry`);
  if (geometry["type"] === "LineString") {
    checkLine(geometry["coordinates"], where);
  } else if (isMulti && geometry["type"] === "MultiLineString") {
    const parts = arrayOf(geometry["coordinates"], where);
    if (parts.length < MIN_PARTS) {
      throw new ContractError(`${where}: a MultiLineString holds at least two parts`);
    } else if (parts.length >= MIN_PARTS) {
      for (const part of parts) {
        checkLine(part, where);
      }
    } else {
      throw new Error("unreachable: a MultiLineString holds two parts or fewer");
    }
  } else {
    throw new ContractError(`${where}: geometry ${String(geometry["type"])} is not allowed here`);
  }
};

/**
 * Check the properties of a feature of one kind: at least its schema's keys, its texts strings, the numbers the planner reads finite and every other number finite or null.
 * @param {Record<string, unknown>} properties - the feature's properties
 * @param {keyof typeof FEATURE_SCHEMA} kind - the feature's kind
 * @param {string} where - the location named in the error
 */
const checkProperties = (properties, kind, where) => {
  const schema = FEATURE_SCHEMA[kind];
  /** @type {readonly string[]} */
  const published = schema.published;
  requireKeys(properties, ["kind", ...schema.texts, ...schema.numbers], `${where}.properties`);
  /** @type {readonly string[]} */
  const required = schema.required;
  // The identity and a lift's type are always text; every other text is null where the source omits it.
  for (const key of required) {
    checkString(properties[key], `${where}.properties.${key}`);
  }
  const optional = schema.texts.filter((text) => !required.includes(text));
  for (const key of optional) {
    checkOptionalText(properties[key], `${where}.properties.${key}`);
  }
  const notNumber = schema.numbers.find((key) => !isAllowedNumber(properties[key], published.includes(key)));
  if (notNumber !== undefined) {
    throw new ContractError(`${where}.properties.${notNumber} is no finite number`);
  } else if (notNumber === undefined) {
    // Every number is finite.
  } else {
    throw unreachable(notNumber);
  }
};

/**
 * Check one feature, exactly as the data build writes it.
 * @param {unknown} value - the parsed feature
 * @param {string} where - the location named in the error
 * @returns {string} its identity: kind, id and geometry, since alpinfans ids are not unique
 */
const checkFeature = (value, where) => {
  const feature = exactKeys(value, FEATURE_KEYS, where);
  const properties = feature["properties"];
  if (feature["type"] !== "Feature") {
    throw new ContractError(`${where} is no Feature`);
  } else if (!isRecord(properties)) {
    throw new ContractError(`${where}.properties is no object`);
  } else if (properties["kind"] !== "lift" && properties["kind"] !== "run") {
    throw new ContractError(`${where} has the unknown kind ${String(properties["kind"])}`);
  } else if (properties["kind"] === "lift" || properties["kind"] === "run") {
    checkProperties(properties, properties["kind"], where);
    checkGeometry(feature["geometry"], FEATURE_SCHEMA[properties["kind"]].isMulti, where);
    return JSON.stringify([properties["kind"], properties["id"], feature["geometry"]]);
  } else {
    throw new Error("unreachable: a feature is a lift, a run or broken");
  }
};

/**
 * Check every feature of an area file, each one once.
 * @param {unknown} value - the parsed features
 * @param {string} where - the area named in the error
 */
const checkFeatures = (value, where) => {
  const seen = new Set();
  for (const [position, feature] of arrayOf(value, `${where}.features`).entries()) {
    const key = checkFeature(feature, `${where}.features[${String(position)}]`);
    if (seen.has(key)) {
      throw new ContractError(`${where}.features[${String(position)}] is a duplicate`);
    } else if (!seen.has(key)) {
      seen.add(key);
    } else {
      throw new Error("unreachable: a feature repeats one before it or not");
    }
  }
};

/**
 * Check every row of an area's place layer: a named point of a known kind with finite lon, lat and elevation.
 * @param {unknown} value - the parsed place layer
 * @param {string} where - the area named in the error
 */
const checkPlaces = (value, where) => {
  for (const [position, row] of arrayOf(value, `${where}.places`).entries()) {
    const at = `${where}.places[${String(position)}]`;
    const fields = arrayOf(row, at);
    const [name, kind, ...numbers] = fields;
    if (typeof name !== "string" || fields.length !== PLACE_ROW_SIZE || name.trim() === "") {
      throw new ContractError(`${at} is no row [name, kind, lon, lat, ele] with a name`);
    } else if (!PLACE_KINDS.has(String(kind))) {
      throw new ContractError(`${at} has the unknown place kind ${String(kind)}`);
    } else if (PLACE_KINDS.has(String(kind))) {
      numbersOf(numbers, PLACE_NUMBERS, `${at} lon, lat and ele`);
    } else {
      throw new Error("unreachable: a place row is broken, of an unknown kind or valid");
    }
  }
};

/**
 * An area file, checked whole.
 * @param {unknown} data - the parsed file
 * @returns {Area} the area
 */
export const parseArea = (data) => {
  const area = exactKeys(data, AREA_KEYS, "an area file");
  checkString(area["id"], "an area file's id");
  const where = `area ${String(area["id"])}`;
  if (area["type"] !== "FeatureCollection") {
    throw new ContractError(`${where} is no FeatureCollection`);
  } else if (area["type"] === "FeatureCollection") {
    checkString(area["name"], `${where}.name`);
    checkBbox(area["bbox"], `${where}.bbox`);
    checkFeatures(area["features"], where);
    checkPlaces(area["places"], where);
    // Every key and value is checked above.
    return (
      /**
       * @type {Area}
       */
      (data)
    );
  } else {
    throw new Error("unreachable: an area file is a FeatureCollection or not");
  }
};

/**
 * Check that an index row is an area to design in: the data build lists only areas with a lift or a downhill kilometre that lie inside the terrain coverage.
 * @param {number} lifts - its lift count
 * @param {number} km - its downhill kilometres
 * @param {[number, number, number, number]} bbox - its west, south, east and north
 * @param {string} where - the location named in the error
 */
const checkDesignable = (lifts, km, [west, south, east, north], where) => {
  const isInside = west >= COVERAGE.west && south >= COVERAGE.south && east <= COVERAGE.east && north <= COVERAGE.north;
  if (lifts <= 0 && km <= 0) {
    throw new ContractError(`${where} offers neither a lift nor a downhill kilometre`);
  } else if (!isInside) {
    throw new ContractError(`${where} lies outside the terrain coverage`);
  } else if (isInside) {
    // A designable area inside the terrain.
  } else {
    throw new Error("unreachable: an index row lies inside the coverage or not");
  }
};

/**
 * Check one row of the search index: [id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km].
 * @param {unknown} value - the parsed row
 * @param {string} where - the location named in the error
 */
const checkIndexRow = (value, where) => {
  const row = arrayOf(value, where);
  if (row.length !== INDEX_ROW_SIZE) {
    throw new ContractError(`${where} has ${String(row.length)} fields, not ${String(INDEX_ROW_SIZE)}`);
  } else if (row.length === INDEX_ROW_SIZE) {
    const [id, name, cc, lng, lat, bbox, lifts, km] = row;
    for (const text of [id, name, cc]) {
      checkString(text, where);
    }
    if (!isNumber(lng) || !isNumber(lat) || !isNumber(lifts) || !isNumber(km)) {
      throw new ContractError(`${where} holds a field that is no finite number`);
    } else if (isNumber(km)) {
      checkBbox(bbox, `${where} bbox`);
      checkDesignable(lifts, km, /** @type {[number, number, number, number]} */ (bbox), where);
      return km;
    } else {
      throw new Error("unreachable: an index row holds finite numbers or not");
    }
  } else {
    throw new Error("unreachable: an index row holds its fields or not");
  }
};

/**
 * The search index, checked whole: every row, and the order by downhill kilometres, largest first.
 * @param {unknown} data - the parsed index.json
 * @returns {IndexRow[]} the rows
 */
export const parseIndex = (data) => {
  const rows = arrayOf(data, "index.json");
  const km = rows.map((row, position) => checkIndexRow(row, `index.json row ${String(position)}`));
  const unsorted = km.slice(1).findIndex((value, position) => value > itemAt(km, position));
  if (unsorted !== -1) {
    throw new ContractError(`index.json row ${String(unsorted + 1)} breaks the order by downhill_km`);
  } else if (unsorted === -1) {
    // Every row is checked above.
    return (
      /**
       * @type {IndexRow[]}
       */
      (rows)
    );
  } else {
    throw new Error("unreachable: the index is ordered or not");
  }
};
