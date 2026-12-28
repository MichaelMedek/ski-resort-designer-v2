// Strict access: an array index the code itself derived that holds no element is a broken invariant, never a default.

/**
 * The element at an index the code derived from the array itself.
 * @template T
 * @param {readonly T[]} items - the array
 * @param {number} index - the index, negative from the end as in Array.prototype.at
 * @returns {T} the element
 */
export const itemAt = (items, index) => {
  const item = items.at(index);
  if (item === undefined) {
    throw new Error(`index ${String(index)} lies outside an array of ${String(items.length)}`);
  } else if (item !== undefined) {
    return item;
  } else {
    throw new Error("unreachable: an array holds an element at the index or not");
  }
};

/**
 * A value the code itself sets before anything reads it, such as what the boot loads; null there is a broken invariant.
 * @template T
 * @param {T | null} value - the value
 * @param {string} what - what it holds, for the error message
 * @returns {T} the value
 */
export const present = (value, what) => {
  if (value === null) {
    throw new Error(`${what} is read before it is set`);
  } else if (value !== null) {
    return value;
  } else {
    throw new Error("unreachable: a value is set or not");
  }
};

/**
 * The number at an index the code derived from a typed or plain array of numbers itself.
 * @param {ArrayLike<number>} array - the array to read
 * @param {number} index - the index
 */
export const numberAt = (array, index) => {
  const value = array[index];
  if (value === undefined) {
    throw new RangeError(`index ${String(index)} lies outside ${String(array.length)} elements`);
  } else if (value !== undefined) {
    return value;
  } else {
    throw new Error("unreachable: an index lies inside the array or not");
  }
};

/**
 * The error of a branch the types prove unreachable: every case of a closed set has its own branch, so the final else receives a value of no type and throws this error.
 * @param {never} value - the exhausted subject
 * @returns {Error} the error to throw
 */
export const unreachable = (value) => new Error(`unreachable: ${JSON.stringify(value)}`);

/**
 * A value a lookup of the code's own data must find, such as a node a lift names; undefined there is a broken invariant.
 * @template T
 * @param {T | undefined} value - the looked-up value
 * @param {string} message - the error when it is missing
 * @returns {T} the value
 */
export const defined = (value, message) => {
  if (value === undefined) {
    throw new Error(message);
  } else if (value !== undefined) {
    return value;
  } else {
    throw unreachable(value);
  }
};

/**
 * The value a cache holds for a key, made and kept on the first ask.
 * @template K, V
 * @param {{get: (key: K) => V | undefined, set: (key: K, value: V) => unknown}} cache - the cache, a Map or a WeakMap
 * @param {K} key - the key
 * @param {() => V} make - makes the value
 * @returns {V} the value
 */
export const memo = (cache, key, make) => {
  const kept = cache.get(key);
  if (kept === undefined) {
    const made = make();
    cache.set(key, made);
    return made;
  } else if (kept !== undefined) {
    return kept;
  } else {
    throw unreachable(kept);
  }
};

/**
 * The message of a thrown value, as a worker's error reply carries it.
 * @param {unknown} thrown - the thrown value
 */
export const messageOf = (thrown) => {
  const hasMessage = typeof thrown === "object" && thrown !== null && "message" in thrown;
  if (hasMessage) {
    return String(thrown.message);
  } else if (!hasMessage) {
    return String(thrown);
  } else {
    throw new Error("unreachable: a thrown value carries a message or not");
  }
};
