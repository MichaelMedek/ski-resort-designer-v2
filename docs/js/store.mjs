// The one thing the browser keeps: the current design, exactly the content of its Save file, in local storage under one key, written after every change and restored at every start by the one path a design file loads by. It never holds terrain, dataset files or code.

// GitHub Pages serves every project of an account from one origin, so the key names the designer as well as what it holds.
export const DESIGN_KEY = "ski-resort-designer/design";

/**
 * The storage the design lives in: the browser's local storage, or a stand-in with the same three methods.
 * @typedef {Pick<Storage, "getItem" | "setItem" | "removeItem">} DesignStorage
 */
/**
 * What became of a design handed to the store: kept; not kept, as the browser's storage has no room left for it, which leaves the last design that fitted; or not kept, as the app is clearing itself.
 * @typedef {"kept" | "full" | "cleared"} KeepOutcome
 */
/**
 * The store of the current design.
 * @typedef {object} DesignStore
 * @property {() => string | null} stored - the kept design file, null while none is kept
 * @property {(text: string) => KeepOutcome} keep - keep a design file in place of the one kept before
 * @property {() => void} forget - forget the kept design for good: the app is clearing itself, so nothing is kept from here on
 */

/**
 * Whether a failed write is the browser's storage running out of room, a limit outside the app rather than a fault of its own.
 * @param {unknown} error - what the write threw
 * @returns {boolean} true for an exceeded quota
 */
const isQuotaExceeded = (error) => error instanceof DOMException && error.name === "QuotaExceededError";

/**
 * Write a design file over the kept one; a write the storage has no room for leaves the kept one as it was, and every other failure is thrown.
 * @param {DesignStorage} storage - the storage
 * @param {string} text - the design file
 * @returns {KeepOutcome} kept, or full
 */
const written = (storage, text) => {
  try {
    storage.setItem(DESIGN_KEY, text);
    return "kept";
  } catch (error) {
    if (isQuotaExceeded(error)) {
      return "full";
    } else if (!isQuotaExceeded(error)) {
      throw error;
    } else {
      throw new Error("unreachable: a failed write exceeds the quota or not", { cause: error });
    }
  }
};

/**
 * The store of the current design over one storage.
 * @param {DesignStorage} storage - the browser's local storage
 * @returns {DesignStore} the store
 */
export const createStore = (storage) => {
  // Once the app clears itself, a save still in flight while the page starts anew must not bring the design back.
  const status = { isCleared: false };
  return {
    stored: () => storage.getItem(DESIGN_KEY),
    keep: (text) => {
      if (status.isCleared) {
        return "cleared";
      } else if (!status.isCleared) {
        return written(storage, text);
      } else {
        throw new Error("unreachable: the app clears itself or not");
      }
    },
    forget: () => {
      status.isCleared = true;
      storage.removeItem(DESIGN_KEY);
    },
  };
};
