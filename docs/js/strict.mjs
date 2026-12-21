// Strict access: an array index the code itself derived that holds no element is a broken invariant, never a default.

/**
 * The element at an index the code derived from the array itself.
 * @template T
 * @param {readonly T[]} items - the array
 * @param {number} index - the index, negative from the end as in Array.prototype.at
 * @returns {T} the element
 * @throws {Error} when the array holds no element at the index
 */
export const itemAt = (items, index) => {
  const item = items.at(index);
  if (item === undefined) {
    throw new Error(`index ${String(index)} lies outside an array of ${String(items.length)}`);
  }
  return item;
};

/**
 * A value the code itself sets before anything reads it, such as what the boot loads; null there is a broken invariant.
 * @template T
 * @param {T | null} value - the value
 * @param {string} what - what it holds, for the error message
 * @returns {T} the value
 * @throws {Error} when the value is not set yet
 */
export const present = (value, what) => {
  if (value === null) {
    throw new Error(`${what} is read before it is set`);
  }
  return value;
};

/**
 * The number at an index the code derived from a typed or plain array of numbers itself.
 * @param {ArrayLike<number>} array - the array to read
 * @param {number} index - the index
 * @returns {number} the number
 * @throws {RangeError} when the index lies outside the array
 */
export const numberAt = (array, index) => {
  const value = array[index];
  if (value === undefined) {
    throw new RangeError(`index ${String(index)} lies outside ${String(array.length)} elements`);
  }
  return value;
};
