// The Trusted Types default policy: it admits exactly the page's worker modules and refuses every other script URL.
import assert from "node:assert/strict";
import { test } from "node:test";

const PAGE = new URL("../../../docs/index.html", import.meta.url).href;
const PLANNER = new URL("../../../docs/js/worker.mjs", import.meta.url).href;
const MAPLIBRE = new URL("../../../docs/vendor/maplibre-gl/maplibre-gl-worker.mjs", import.meta.url).href;
// MapLibre starts its worker with its own version as the query.
const WORKERS = [PLANNER, new URL("../../../docs/js/terrain_worker.mjs", import.meta.url).href, `${MAPLIBRE}?v=6.22.0`];

/** @type {{createScriptURL: (url: string) => string} | null} */
let policy = null;
Object.defineProperties(globalThis, {
  document: { value: { baseURI: PAGE }, configurable: true },
  trustedTypes: {
    value: {
      /**
       * Record the default policy the module defines.
       * @param {string} name - the policy name
       * @param {{createScriptURL: (url: string) => string}} rules - its rules
       */
      createPolicy: (name, rules) => {
        assert.equal(name, "default");
        policy = rules;
      },
    },
    configurable: true,
  },
});
await import("../../../docs/js/trusted.mjs");

/**
 * The defined policy.
 * @returns {{createScriptURL: (url: string) => string}} the policy
 */
const defined = () => {
  if (policy === null) {
    throw new Error("the module defined no default policy");
  } else if (policy !== null) {
    return policy;
  } else {
    throw new Error("unreachable: the module defined a policy or not");
  }
};

await test("the default policy admits each worker module of the page, also written relative to the page", () => {
  for (const url of WORKERS) {
    assert.equal(defined().createScriptURL(url), url);
  }
  assert.equal(defined().createScriptURL("js/worker.mjs"), new URL("js/worker.mjs", PAGE).href);
});

await test("a query, a fragment, another module or a sibling project's module of the same name is refused", () => {
  // Regression: the policy compared origin and path only, so a worker URL with any query or fragment passed.
  for (const url of [
    `${PLANNER}?route`,
    `${PLANNER}#x`,
    MAPLIBRE,
    `${MAPLIBRE}?v=6.22.0&x=1`,
    `${MAPLIBRE}?v=6.22.0#x`,
    new URL("js/state.mjs", PAGE).href,
    new URL("../other-project/docs/js/worker.mjs", PAGE).href,
  ]) {
    assert.throws(() => defined().createScriptURL(url), /is no worker module of the app/u);
  }
});
