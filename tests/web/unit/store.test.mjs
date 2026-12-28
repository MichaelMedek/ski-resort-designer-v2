// The design the browser keeps: exactly the Save file under one key, a write the storage has no room for leaves the last design that fitted, and a cleared app keeps nothing.
import { DESIGN_KEY, createStore } from "../../../docs/js/store.mjs";
import assert from "node:assert/strict";
import { test } from "node:test";

/**
 * A local storage of the browser that holds at most `quota` characters of keys and values, as browsers count them, and throws as they do once a write would pass that.
 * @param {number} quota - the characters it holds
 * @returns {{storage: import("../../../docs/js/store.mjs").DesignStorage, items: Map<string, string>}} the storage and what it holds
 */
const browserStorage = (quota) => {
  /** @type {Map<string, string>} */
  const items = new Map();
  /**
   * The characters the storage would hold with one key set to a value.
   * @param {string} key - the key
   * @param {string} value - its value
   * @returns {number} the characters
   */
  const sizeWith = (key, value) =>
    [...items]
      .filter(([held]) => held !== key)
      .reduce((sum, [held, text]) => sum + held.length + text.length, key.length + value.length);
  return {
    items,
    storage: {
      getItem: (key) => {
        const value = items.get(key);
        if (value === undefined) {
          return null;
        } else if (typeof value === "string") {
          return value;
        } else {
          throw new Error("unreachable: a key holds a value or none");
        }
      },
      setItem: (key, value) => {
        if (sizeWith(key, value) > quota) {
          throw new DOMException("the quota has been exceeded", "QuotaExceededError");
        } else if (sizeWith(key, value) <= quota) {
          items.set(key, value);
        } else {
          throw new Error("unreachable: a write fits the quota or not");
        }
      },
      removeItem: (key) => {
        items.delete(key);
      },
    },
  };
};

await test("an empty storage keeps no design, so the app starts empty", () => {
  const { storage } = browserStorage(1000);
  assert.equal(createStore(storage).stored(), null);
});

await test("the kept design is exactly the last design file handed over, under the one key and nothing else", () => {
  const { storage, items } = browserStorage(1000);
  const store = createStore(storage);
  assert.equal(store.keep('{"format":"first"}'), "kept");
  assert.equal(store.keep('{"format":"second"}'), "kept");
  assert.equal(store.stored(), '{"format":"second"}');
  assert.deepEqual(Object.fromEntries(items), { [DESIGN_KEY]: store.stored() });
  // A new start reads the same design from the same storage.
  assert.equal(createStore(storage).stored(), '{"format":"second"}');
});

await test("a design the storage has no room for is not kept and leaves the last design that fitted", () => {
  // The quota of the browser's storage is a limit outside the app, so it is a typed outcome and never stops the app.
  const fits = "x".repeat(100);
  const { storage } = browserStorage(DESIGN_KEY.length + fits.length);
  const store = createStore(storage);
  assert.equal(store.keep(fits), "kept");
  assert.equal(store.keep(`${fits}y`), "full");
  assert.equal(store.stored(), fits);
});

await test("every other failure of the storage is thrown, never taken for a full storage", () => {
  const store = createStore({
    getItem: () => null,
    setItem: () => {
      throw new DOMException("the storage is denied", "SecurityError");
    },
    removeItem: () => {
      // Nothing is held.
    },
  });
  assert.throws(() => store.keep("{}"), { name: "SecurityError" });
});

await test("a cleared app forgets its design, and a save still in flight keeps nothing", () => {
  // A save the planner answers while the cleared page starts anew would otherwise write the design back, which would return after the reload.
  const { storage, items } = browserStorage(1000);
  const store = createStore(storage);
  store.keep('{"format":"design"}');
  store.forget();
  assert.equal(store.stored(), null);
  assert.equal(store.keep('{"format":"design"}'), "cleared");
  assert.equal(items.size, 0);
  // The app that starts anew keeps its designs again.
  const fresh = createStore(storage);
  assert.equal(fresh.keep('{"format":"next"}'), "kept");
  assert.equal(fresh.stored(), '{"format":"next"}');
});
