/**
 * Throw for a case the type checker proves impossible, the counterpart of Python's assert_never.
 * @param {never} value - the exhausted subject
 * @returns {never} never returns
 */
export function unreachable(value) {
  throw new Error(`unreachable: ${JSON.stringify(value)}`);
}

/**
 * Boolean.
 * @param {number} count - a count
 * @returns {number} a number
 */
export const boolCase = (count) => {
  const flag = count > 2;
  if (flag) {
    return 1;
  } else if (!flag) {
    return 2;
  } else {
    unreachable(flag);
  }
};

/**
 * Nullable.
 * @param {string | null} text - a text
 * @returns {number} a number
 */
export const nullCase = (text) => {
  if (text === null) {
    return 1;
  } else if (text !== null) {
    return text.length;
  } else {
    unreachable(text);
  }
};

/**
 * Nullable typeof.
 * @param {string | null} text - a text
 * @returns {number} a number
 */
export const typeofCase = (text) => {
  if (typeof text === "string") {
    return text.length;
  } else if (text === null) {
    return 0;
  } else {
    unreachable(text);
  }
};

/**
 * Union.
 * @param {"a" | "b"} kind - a kind
 * @returns {number} a number
 */
export const unionCase = (kind) => {
  if (kind === "a") {
    return 1;
  } else if (kind === "b") {
    return 2;
  } else {
    unreachable(kind);
  }
};

/**
 * Number.
 * @param {number} count - a count
 * @returns {number} a number
 */
export const numberCase = (count) => {
  if (count > 0) {
    return 1;
  } else if (count <= 0) {
    return 2;
  } else {
    throw new Error("unreachable: a count is positive or not");
  }
};

/**
 * Statement form with a no-op case.
 * @param {number} count - a count
 */
export const statementCase = (count) => {
  if (count > 0) {
    return;
  } else if (count <= 0) {
    console.log(2);
  } else {
    throw new Error("unreachable: a count is positive or not");
  }
};

/**
 * Bare else and else with work, both must be reported.
 * @param {number} count - a count
 * @returns {number} a number
 */
export const badCase = (count) => {
  if (count > 0) {
    return 1;
  } else if (count < 0) {
    return 2;
  } else return 3;
};
