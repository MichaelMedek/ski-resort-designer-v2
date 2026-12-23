/*
Trusted Types: the page's Content-Security-Policy accepts a script URL only through the default policy defined here, which admits exactly the page's worker modules (the planner and terrain workers and MapLibre's worker) and no HTML at all.
It is imported first, so the policy exists before any worker starts.
*/

/**
 * The part of the browser's Trusted Types factory the app uses.
 * @typedef {object} TrustedTypeFactory
 * @property {(name: string, rules: {createScriptURL: (url: string) => string}) => unknown} createPolicy - define a policy
 */

// The page's own worker modules, exactly, with no query or fragment: the planner and terrain workers. Route workers are started by the planner worker, outside the page.
const WORKER_MODULES = new Set(
  [new URL("worker.mjs", import.meta.url), new URL("terrain_worker.mjs", import.meta.url)].map((url) => url.href),
);

// MapLibre starts its worker at its exact vendored path with its own version as the only query (?v=<major.minor.patch>).
const MAPLIBRE_WORKER = new URL("../vendor/maplibre-gl/maplibre-gl-worker.mjs", import.meta.url).href;
const MAPLIBRE_QUERY = /^\?v=\d+\.\d+\.\d+$/u;

/**
 * Whether a parsed URL is MapLibre's vendored worker with exactly its version query and no fragment.
 * @param {URL} parsed - the requested script URL
 * @returns {boolean} whether it is MapLibre's worker
 */
const isMapLibreWorker = (parsed) =>
  parsed.href === `${MAPLIBRE_WORKER}${parsed.search}` && MAPLIBRE_QUERY.test(parsed.search) && parsed.hash === "";

/**
 * A script URL the default policy admits: exactly one of the page's worker modules, or MapLibre's vendored worker with its version query; another path, a sibling project's module of the same name, another query or a fragment is refused.
 * @param {string} url - the requested script URL
 */
const workerModule = (url) => {
  const parsed = new URL(url, document.baseURI);
  const isWorker = WORKER_MODULES.has(parsed.href) || isMapLibreWorker(parsed);
  const isForeign = !isWorker;
  if (isWorker) {
    return parsed.href;
  } else if (isForeign) {
    throw new Error(`the script URL ${url} is no worker module of the app`);
  } else {
    throw new Error("unreachable: a script URL is a worker module of the app or not");
  }
};

// A browser without Trusted Types ignores the page's require-trusted-types-for directive, so it needs no policy.
const { trustedTypes } = /** @type {{trustedTypes: TrustedTypeFactory | undefined}} */ (
  /** @type {unknown} */ (globalThis)
);
if (trustedTypes !== undefined) {
  trustedTypes.createPolicy("default", { createScriptURL: workerModule });
} else if (trustedTypes === undefined) {
  // Nothing to define: such a browser enforces no Trusted Types.
} else {
  throw new Error("unreachable: a browser has Trusted Types or not");
}
