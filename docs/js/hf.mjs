/*
Hugging Face client: dataset files, DEM ranges, Cache Storage and the bounded retry of transient failures.
No DOM access: the main thread, the terrain worker and the planner worker (runtime files) all import it.
*/
import { itemAt } from "./strict.mjs";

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
const CACHE_PREFIX = "hf-";
const MS_PER_S = 1000;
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
 * @returns {string} its message
 * @throws {TypeError} when the value carries no message
 */
const messageOf = (thrown) => {
  if (typeof thrown === "object" && thrown !== null && "message" in thrown) {
    return String(thrown.message);
  }
  throw new TypeError(`a download failed with ${String(thrown)}, which is no error`);
};

/**
 * Await one network step, a fetch or a body read: its rejection is a transport failure, so it comes back marked transient.
 * @template T
 * @param {string} url - the file
 * @param {() => Promise<T>} step - the network step
 * @returns {Promise<T>} its result
 * @throws {Error} a transient failure when the step rejects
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
 * Restart the watchdog's countdown.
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
 * Fail unless the response has the expected status.
 * @param {Response} response - the response
 * @param {ByteRange} range - the requested range
 * @param {string} url - the file
 * @throws {Error} a transient or a permanent failure for an unexpected status
 */
const checkStatus = (response, range, url) => {
  const expected = range === null ? HTTP_OK : HTTP_PARTIAL;
  if (response.status === expected) {
    return;
  }
  const error = new Error(`HTTP ${String(response.status)} for ${url}`);
  if (isTransientStatus(response.status)) {
    throw transient(error);
  }
  throw error;
};

// The Content-Range header of a partial response: bytes <first>-<last>/<size>, the size * when unknown.
const CONTENT_RANGE = /^bytes (?<first>\d+)-(?<last>\d+)\/(?<size>\d+|\*)$/u;

/**
 * Whether the Content-Range and Content-Length headers of a partial response name exactly the requested bytes, of a file that holds them all: every range the app requests lies inside the file.
 * @param {Headers} headers - the response headers
 * @param {[number, number]} range - the requested half-open range
 * @returns {boolean} true when they name exactly these bytes
 */
const namesRange = (headers, [start, end]) => {
  const header = headers.get("content-range");
  const match = header === null ? null : CONTENT_RANGE.exec(header);
  if (match === null || match.groups === undefined) {
    return false;
  }
  const { groups } = match;
  const length = headers.get("content-length");
  return (
    Number(groups["first"]) === start &&
    Number(groups["last"]) === end - 1 &&
    (groups["size"] === "*" || Number(groups["size"]) >= end) &&
    (length === null || Number(length) === end - start)
  );
};

/**
 * Fail unless a partial response names exactly the requested bytes. A server that answers other bytes breaks the contract, which no retry changes, so nothing of it is cached or decoded.
 * @param {Response} response - the partial response
 * @param {[number, number]} range - the requested half-open range
 * @param {string} url - the file
 * @throws {ContractError} when the headers are missing or name other bytes
 */
const checkContentRange = (response, range, url) => {
  if (namesRange(response.headers, range)) {
    return;
  }
  throw new ContractError(
    `${url} answered the range ${String(range[0])}-${String(range[1] - 1)} with Content-Range ${String(response.headers.get("content-range"))}`,
  );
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
  }
  const length = response.headers.get("content-length");
  return length === null || response.headers.has("content-encoding")
    ? { total: 0, isChecked: false }
    : { total: Number(length), isChecked: true };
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
    }
    body.chunks.push(value);
    body.received += value.length;
    observers.onBytes(body.received, body.total);
    arm(observers.watchdog);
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
 * Fetch and stream one body under a watchdog.
 * @param {Download} request - the download
 * @param {Watchdog} watchdog - the attempt's watchdog
 * @returns {Promise<Downloaded>} the body and its content type
 * @throws {Error} on an unexpected status, a missing body or a body cut short
 */
const download = async ({ url, range, onBytes }, watchdog) => {
  const headers = range === null ? {} : { Range: `bytes=${String(range[0])}-${String(range[1] - 1)}` };
  const response = await overNetwork(url, async () =>
    platformFetch(url, { headers, signal: watchdog.controller.signal }),
  );
  checkStatus(response, range, url);
  if (range !== null) {
    checkContentRange(response, range, url);
  }
  const { total, isChecked } = expectedLength(response, range);
  if (response.body === null) {
    throw new Error(`${url} returned no body`);
  }
  /**
   * @type {Body}
   */
  const body = { chunks: [], received: 0, total };
  await readBody(response.body.getReader(), body, { url, onBytes, watchdog });
  // A body cut short is a dropped connection, a transient failure.
  if (isChecked && body.received !== total) {
    throw transient(new Error(`${url} returned ${String(body.received)} of ${String(total)} bytes`));
  }
  return { bytes: joined(body), contentType: response.headers.get("content-type") };
};

/**
 * One attempt: stream the body, report bytes, abort when no byte arrives for WATCHDOG_S seconds.
 * @param {Download} request - the download
 * @returns {Promise<Downloaded>} the body and its content type
 * @throws {Error} when the attempt fails or stalls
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
    if (watchdog.isStalled && isTransient(error)) {
      throw transient(new Error(`no progress for ${String(WATCHDOG_S)} s: ${request.url}`, { cause: error }));
    }
    throw error;
  } finally {
    clearTimeout(watchdog.timer);
  }
};

/**
 * The attempt after the given number of retries, and the following ones while failures stay transient.
 * @param {Download} request - the download
 * @param {number} retry - retries so far
 * @returns {Promise<Downloaded>} the body and its content type
 * @throws {Error} after the last retry, or at once for any failure that is not transient
 */
const attemptFrom = async (request, retry) => {
  if (retry > 0) {
    await sleep(BACKOFF_S * retry);
  }
  try {
    return await attempt(request);
  } catch (error) {
    if (!isTransient(error)) {
      throw error;
    }
    if (retry === RETRIES) {
      throw new Error(`download failed after ${String(RETRIES)} retries: ${request.url}: ${messageOf(error)}`, {
        cause: error,
      });
    }
  }
  return attemptFrom(request, retry + 1);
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
  if (isAllowed) {
    return attemptFrom({ url, range, onBytes, onSlow }, 0);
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
 * @throws {ContractError} when the digest differs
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
 * The session's Cache Storage bucket, versioned by the alpinfans data version; every other bucket is deleted.
 * @param {string} version - the alpinfans data version
 * @returns {Promise<Cache>} the bucket
 */
export const openCache = async (version) => {
  const name = CACHE_PREFIX + version;
  const stale = (await caches.keys()).filter((key) => key.startsWith(CACHE_PREFIX) && key !== name);
  await Promise.all(stale.map(async (key) => caches.delete(key)));
  return caches.open(name);
};

/**
 * Delete every cached file the session's pinned commits do not name: a dataset published again under the same
 * alpinfans version reuses the bucket, so its earlier commits' files would otherwise stay in it for good.
 * @param {Cache} cache - the session's bucket
 * @param {Pinned} pinned - the session's pinned revisions
 * @returns {Promise<void>} resolves once the stale entries are gone
 */
export const evictStale = async (cache, pinned) => {
  const stale = (await cache.keys()).filter(
    (request) => !request.url.startsWith(pinned.areas) && !request.url.startsWith(pinned.dem),
  );
  await Promise.all(stale.map(async (request) => cache.delete(request)));
};

/**
 * Cache Storage rejects partial responses, so a range is stored as a synthetic 200 response under a key URL.
 * @param {string} url - the file
 * @param {ByteRange} range - the bytes
 * @returns {string} the cache key
 */
const cacheKey = (url, range) => (range === null ? url : `${url}?range=${String(range[0])}-${String(range[1])}`);

/**
 * A cached range holds exactly its bytes; any other length is a broken contract, never refetched. A whole file has no length to check against.
 * @param {Uint8Array} bytes - the cached bytes
 * @param {ByteRange} range - the bytes the entry holds
 * @param {string} key - the cache key
 * @throws {ContractError} when a range entry holds another number of bytes
 */
const checkCachedLength = (bytes, range, key) => {
  if (range === null) {
    return;
  } else if (bytes.length === range[1] - range[0]) {
    return;
  } else if (bytes.length !== range[1] - range[0]) {
    throw new ContractError(
      `the cached ${key} holds ${String(bytes.length)} bytes, not ${String(range[1] - range[0])}`,
    );
  } else {
    throw new Error("unreachable: a length equals the range or not");
  }
};

/**
 * A cached download: the cache answers when it holds the file, otherwise the network fills it.
 * @param {Download & {cache: Cache}} request - the download and the cache bucket
 * @returns {Promise<Uint8Array<ArrayBuffer>>} the bytes
 */
export const cachedBytes = async ({ cache, url, range, onBytes, onSlow }) => {
  const key = cacheKey(url, range);
  const hit = await cache.match(key);
  if (hit === undefined) {
    const { bytes } = await fetchWithRetry({ url, range, onBytes, onSlow });
    await cache.put(key, new Response(bytes, { status: HTTP_OK }));
    return bytes;
  } else if (hit instanceof Response) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    checkCachedLength(bytes, range, key);
    onBytes(bytes.length, bytes.length);
    return bytes;
  } else {
    throw new Error("unreachable: a cache lookup answers a response or nothing");
  }
};

/**
 * A cached JSON file, parsed; its shape is checked where it is used.
 * @param {Omit<Download, "range"> & {cache: Cache}} request - the file and the cache bucket
 * @returns {Promise<unknown>} the parsed JSON
 */
export const cachedJson = async ({ cache, url, onBytes, onSlow }) => {
  const bytes = await cachedBytes({ cache, url, range: null, onBytes, onSlow });
  /**
   * @type {unknown}
   */
  const parsed = JSON.parse(new TextDecoder().decode(bytes));
  return parsed;
};

/**
 * The data version with its documented types.
 * @param {object} version - the parsed version.json, holding every key
 * @returns {DataVersion} the data version
 * @throws {Error} when a key has the wrong type
 */
const typedVersion = (version) => {
  if (
    "alpinfans_version" in version &&
    typeof version.alpinfans_version === "string" &&
    "built_utc" in version &&
    typeof version.built_utc === "string" &&
    "n_areas" in version &&
    typeof version.n_areas === "number"
  ) {
    return { alpinfans_version: version.alpinfans_version, built_utc: version.built_utc, n_areas: version.n_areas };
  }
  throw new Error("version.json holds a key of the wrong type");
};

/**
 * Check the documented keys of version.json.
 * @param {string} text - the file's text
 * @returns {DataVersion} the data version
 * @throws {Error} when a key is missing or has the wrong type
 */
const parseVersion = (text) => {
  /**
   * @type {unknown}
   */
  const version = JSON.parse(text);
  if (typeof version !== "object" || version === null) {
    throw new Error("version.json is not an object");
  }
  for (const key of ["alpinfans_version", "built_utc", "n_areas"]) {
    if (!Object.hasOwn(version, key)) {
      throw new Error(`version.json lacks ${key}`);
    }
  }
  return typedVersion(version);
};

/**
 * The API address of the current commit of a dataset's main branch; only the sha is expanded, so the answer stays tiny.
 * @param {string} repo - the dataset
 * @returns {string} its revision URL
 */
export const revisionUrl = (repo) => `${HF}api/datasets/${repo}/revision/main?expand%5B%5D=sha`;

/**
 * The folder of a dataset at one commit.
 * @param {string} repo - the dataset
 * @param {string} sha - the commit
 * @returns {string} the folder URL, ending in a slash
 */
export const resolveUrl = (repo, sha) => `${HF}datasets/${repo}/resolve/${sha}/`;

/**
 * The current commit of a dataset's main branch.
 * @param {string} repo - the dataset
 * @param {Pick<Download, "onBytes" | "onSlow">} observers - progress and the watchdog message
 * @returns {Promise<string>} the commit sha
 * @throws {Error} when the answer names no commit sha
 */
const fetchSha = async (repo, { onBytes, onSlow }) => {
  const { bytes } = await fetchWithRetry({ url: revisionUrl(repo), range: null, onBytes, onSlow });
  /**
   * @type {unknown}
   */
  const revision = JSON.parse(new TextDecoder().decode(bytes));
  if (
    typeof revision === "object" &&
    revision !== null &&
    "sha" in revision &&
    typeof revision.sha === "string" &&
    COMMIT_SHA.test(revision.sha)
  ) {
    return revision.sha;
  }
  throw new Error(`the revision of ${repo} names no commit sha`);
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
 * The data version of the pinned dataset; version.json is never cached: it decides which cache bucket is valid.
 * @param {Pick<Download, "onBytes" | "onSlow"> & {pinned: Pinned}} request - the pinned revisions, progress and the watchdog message
 * @returns {Promise<DataVersion>} the data version
 */
export const fetchVersion = async ({ pinned, onBytes, onSlow }) => {
  const { bytes } = await fetchWithRetry({ url: `${pinned.areas}version.json`, range: null, onBytes, onSlow });
  return parseVersion(new TextDecoder().decode(bytes));
};

/**
 * The URL of an area file; only an id of the search index names one, so no id, such as one a design file lists, can reach another file or dataset.
 * @param {Pinned} pinned - the pinned revisions
 * @param {ReadonlySet<string>} indexIds - the ids of the search index
 * @param {string} id - the area id
 * @returns {string} its URL
 * @throws {ContractError} when the id is no id of the search index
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
 * The URL of an unassigned-cell file.
 * @param {Pinned} pinned - the pinned revisions
 * @param {string} key - the cell key
 * @returns {string} its URL
 */
export const cellUrl = (pinned, key) => `${pinned.areas}unassigned/${key}.geojson`;

// --- the dataset contract -------------------------------------------------------------------------------------------
// Every downloaded index, cell list and area file is checked whole, before any filter or clip can drop a part of it: a
// broken record must crash, never disappear. The planner checks every feature it receives again on import.

/**
 * @typedef {import("./state.mjs").IndexRow} IndexRow
 * @typedef {import("./state.mjs").CellRow} CellRow
 * @typedef {import("./state.mjs").Area} Area
 */

const AREA_KEYS = ["type", "id", "name", "bbox", "features"];
const FEATURE_KEYS = ["type", "geometry", "properties"];
const GEOMETRY_KEYS = ["type", "coordinates"];
// The text and number attributes of each feature kind besides its kind, as the planner defines them, and whether a lift may be mapped as several parts.
export const FEATURE_SCHEMA = Object.freeze({
  lift: {
    texts: ["id", "name", "ref", "type", "status", "area"],
    numbers: ["capacity", "duration", "occupancy", "bubble", "heating", "sections", "length", "ele_min", "ele_max"],
    isMulti: true,
  },
  run: {
    texts: ["id", "name", "ref", "diff", "use", "groom", "status", "conv", "area"],
    numbers: ["lit", "oneway"],
    isMulti: false,
  },
});
// [w, s, e, n], [lon, lat] and the least parts of a line or a MultiLineString, an index row and a cell-list row.
const BBOX_SIZE = 4;
const POSITION_SIZE = 2;
const MIN_PARTS = 2;
const INDEX_ROW_SIZE = 8;
const CELL_ROW_SIZE = 2;

/**
 * Whether a parsed value is a JSON object.
 * @param {unknown} value - the parsed value
 * @returns {value is Record<string, unknown>} true for an object
 */
const isRecord = (value) => typeof value === "object" && value !== null && !Array.isArray(value);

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
const byCodeUnits = (left, right) => (left < right ? -1 : Number(left > right));

/**
 * An object holding exactly the given keys.
 * @param {unknown} value - the parsed value
 * @param {readonly string[]} keys - the keys it holds, no more and no fewer
 * @param {string} where - the location named in the error
 * @returns {Record<string, unknown>} the object
 * @throws {ContractError} when the value is no object or holds other keys
 */
const exactKeys = (value, keys, where) => {
  if (!isRecord(value)) {
    throw new ContractError(`${where} is no object`);
  }
  const own = Object.keys(value).toSorted(byCodeUnits);
  const want = keys.toSorted(byCodeUnits);
  if (own.join(",") !== want.join(",")) {
    throw new ContractError(`${where} holds the keys [${own.join(", ")}] instead of [${want.join(", ")}]`);
  }
  return value;
};

/**
 * An array.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 * @returns {unknown[]} the array
 * @throws {ContractError} when the value is no array
 */
const arrayOf = (value, where) => {
  if (!Array.isArray(value)) {
    throw new ContractError(`${where} is no array`);
  }
  return value;
};

/**
 * Check a string.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 * @throws {ContractError} when the value is no string
 */
const checkString = (value, where) => {
  if (typeof value !== "string") {
    throw new ContractError(`${where} is no string`);
  }
};

/**
 * An array of the given number of finite numbers.
 * @param {unknown} value - the parsed value
 * @param {number} size - its length
 * @param {string} where - the location named in the error
 * @returns {number[]} the numbers
 * @throws {ContractError} when the value is no such array
 */
const numbersOf = (value, size, where) => {
  const items = arrayOf(value, where);
  const numbers = items.filter((item) => isNumber(item));
  if (items.length !== size || numbers.length !== size) {
    throw new ContractError(`${where} is no array of ${String(size)} finite numbers`);
  }
  return numbers;
};

/**
 * Check a bounding box [w, s, e, n] with west <= east and south <= north.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 * @throws {ContractError} when it is no such box
 */
const checkBbox = (value, where) => {
  const [west, south, east, north] = numbersOf(value, BBOX_SIZE, where);
  if (west === undefined || south === undefined || east === undefined || north === undefined) {
    throw new ContractError(`${where} is no box`);
  }
  if (west > east || south > north) {
    throw new ContractError(`${where} needs west <= east and south <= north`);
  }
};

/**
 * Check a line of at least two [lon, lat] positions.
 * @param {unknown} value - the parsed coordinates
 * @param {string} where - the location named in the error
 * @throws {ContractError} when it is no such line
 */
const checkLine = (value, where) => {
  const positions = arrayOf(value, where);
  if (positions.length < MIN_PARTS) {
    throw new ContractError(`${where} needs at least two positions`);
  }
  for (const position of positions) {
    numbersOf(position, POSITION_SIZE, `${where} position`);
  }
};

/**
 * Check a feature's geometry: a line, or, for a lift, a MultiLineString of at least two lines.
 * @param {unknown} value - the parsed geometry
 * @param {boolean} isMulti - whether several parts are allowed
 * @param {string} where - the location named in the error
 * @throws {ContractError} when the geometry breaks the contract
 */
const checkGeometry = (value, isMulti, where) => {
  const geometry = exactKeys(value, GEOMETRY_KEYS, `${where}.geometry`);
  if (geometry["type"] === "LineString") {
    checkLine(geometry["coordinates"], where);
  } else if (isMulti && geometry["type"] === "MultiLineString") {
    const parts = arrayOf(geometry["coordinates"], where);
    if (parts.length < MIN_PARTS) {
      throw new ContractError(`${where}: a MultiLineString holds at least two parts`);
    }
    for (const part of parts) {
      checkLine(part, where);
    }
  } else {
    throw new ContractError(`${where}: geometry ${String(geometry["type"])} is not allowed here`);
  }
};

/**
 * Check one feature, exactly as the data build writes it.
 * @param {unknown} value - the parsed feature
 * @param {string} where - the location named in the error
 * @returns {string} its identity: kind, id and geometry, since alpinfans ids are not unique
 * @throws {ContractError} when the feature breaks the contract
 */
const checkFeature = (value, where) => {
  const feature = exactKeys(value, FEATURE_KEYS, where);
  if (feature["type"] !== "Feature") {
    throw new ContractError(`${where} is no Feature`);
  }
  const properties = feature["properties"];
  if (!isRecord(properties)) {
    throw new ContractError(`${where}.properties is no object`);
  }
  const { kind } = properties;
  if (kind !== "lift" && kind !== "run") {
    throw new ContractError(`${where} has the unknown kind ${String(kind)}`);
  }
  const schema = FEATURE_SCHEMA[kind];
  exactKeys(properties, ["kind", ...schema.texts, ...schema.numbers], `${where}.properties`);
  for (const key of schema.texts) {
    checkString(properties[key], `${where}.properties.${key}`);
  }
  for (const key of schema.numbers) {
    if (!isNumber(properties[key])) {
      throw new ContractError(`${where}.properties.${key} is no finite number`);
    }
  }
  checkGeometry(feature["geometry"], schema.isMulti, where);
  return JSON.stringify([kind, properties["id"], feature["geometry"]]);
};

/**
 * An area or unassigned-cell file, checked whole.
 * @param {unknown} data - the parsed file
 * @returns {Area} the area
 * @throws {ContractError} when the file breaks the contract
 */
export const parseArea = (data) => {
  const area = exactKeys(data, AREA_KEYS, "an area file");
  checkString(area["id"], "an area file's id");
  const where = `area ${String(area["id"])}`;
  if (area["type"] !== "FeatureCollection") {
    throw new ContractError(`${where} is no FeatureCollection`);
  }
  checkString(area["name"], `${where}.name`);
  checkBbox(area["bbox"], `${where}.bbox`);
  const seen = new Set();
  for (const [position, feature] of arrayOf(area["features"], `${where}.features`).entries()) {
    const key = checkFeature(feature, `${where}.features[${String(position)}]`);
    if (seen.has(key)) {
      throw new ContractError(`${where}.features[${String(position)}] is a duplicate`);
    }
    seen.add(key);
  }
  // Every key and value is checked above.
  return (
    /**
     * @type {Area}
     */
    (data)
  );
};

/**
 * Check one row of the search index: [id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km].
 * @param {unknown} value - the parsed row
 * @param {string} where - the location named in the error
 * @returns {number} its downhill kilometres
 * @throws {ContractError} when the row breaks the contract
 */
const checkIndexRow = (value, where) => {
  const row = arrayOf(value, where);
  if (row.length !== INDEX_ROW_SIZE) {
    throw new ContractError(`${where} has ${String(row.length)} fields, not ${String(INDEX_ROW_SIZE)}`);
  }
  const [id, name, cc, lng, lat, bbox, lifts, km] = row;
  for (const text of [id, name, cc]) {
    checkString(text, where);
  }
  if (!isNumber(lng) || !isNumber(lat) || !isNumber(lifts) || !isNumber(km)) {
    throw new ContractError(`${where} holds a field that is no finite number`);
  }
  checkBbox(bbox, `${where} bbox`);
  return km;
};

/**
 * The search index, checked whole: every row, and the order by downhill kilometres, largest first.
 * @param {unknown} data - the parsed index.json
 * @returns {IndexRow[]} the rows
 * @throws {ContractError} when the index breaks the contract
 */
export const parseIndex = (data) => {
  const rows = arrayOf(data, "index.json");
  const km = rows.map((row, position) => checkIndexRow(row, `index.json row ${String(position)}`));
  const unsorted = km.slice(1).findIndex((value, position) => value > itemAt(km, position));
  if (unsorted !== -1) {
    throw new ContractError(`index.json row ${String(unsorted + 1)} breaks the order by downhill_km`);
  }
  // Every row is checked above.
  return (
    /**
     * @type {IndexRow[]}
     */
    (rows)
  );
};

/**
 * The unassigned-cell list, checked whole: rows [cell, [w, s, e, n]].
 * @param {unknown} data - the parsed unassigned.json
 * @returns {CellRow[]} the rows
 * @throws {ContractError} when the list breaks the contract
 */
export const parseCells = (data) => {
  const rows = arrayOf(data, "unassigned.json");
  for (const [position, value] of rows.entries()) {
    const where = `unassigned.json row ${String(position)}`;
    const row = arrayOf(value, where);
    if (row.length !== CELL_ROW_SIZE) {
      throw new ContractError(`${where} has ${String(row.length)} fields, not ${String(CELL_ROW_SIZE)}`);
    }
    checkString(row[0], where);
    checkBbox(row[1], `${where} bbox`);
  }
  // Every row is checked above.
  return (
    /**
     * @type {CellRow[]}
     */
    (rows)
  );
};
