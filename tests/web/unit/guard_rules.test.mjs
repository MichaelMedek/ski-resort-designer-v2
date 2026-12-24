// The guard rule of the lint gate: a guard is followed only by further guards and then the unreachable error.
import assert from "node:assert/strict";
import { FETCH_RULE, GUARD_RULES } from "../guard_rules.mjs";
import { Linter } from "eslint";
import { test } from "node:test";

const linter = new Linter();
const RULES = {
  rules: { "no-restricted-syntax": /** @type {["error", ...typeof GUARD_RULES]} */ (["error", ...GUARD_RULES]) },
};

/**
 * Each case: a module, then the lines of its findings.
 * @type {[string, number[]][]}
 */
const CASES = [
  ["function f(a) {\nif (a) { return 1; }\nreturn 2;\n}", [3]],
  ["function f(a) {\nif (a) return 1;\nreturn 2;\n}", [3]],
  ["function f(a) {\ng();\nif (a) { return 1; }\n}", [3]],
  ["for (const x of xs) {\nif (x) { continue; }\ng(x);\n}", [3]],
  ["while (a) {\ng();\nif (a) { break; }\n}", [3]],
  ["function f(a) {\nif (a) { return 1; }\ng();\nthrow new Error('unreachable: a');\n}", [3]],
  ["function f(a) {\nif (a) { return 1; }\nthrow new Error('a is false');\n}", [3]],
  [
    "function f(a) {\nif (a) { if (b) { return 1; } g(); } else if (!a) { return 2; } else { throw unreachable(a); }\n}",
    [2],
  ],
  ["function f(a) {\nif (a) { return 1; }\nif (!a) { return 2; }\nthrow new Error('unreachable: a');\n}", []],
  ["function f(a) {\nconst x = g();\nif (a) { return x; }\nif (!a) { return 2; }\nthrow unreachable(a);\n}", []],
  ["function f(a) {\nif (a) { return 1; }\nthrow new Error(`unreachable: a`);\n}", []],
  ["function f(a) {\nif (a) { return 1; } else if (!a) { return 2; } else { throw new Error('unreachable'); }\n}", []],
  // Regression: a lone if that does work passed as if it were a guard, a one-sided branch outside the closed-sets rule.
  ["function f(a) {\nlet x = 0;\nif (a) { x = 1; }\nreturn x;\n}", [3]],
  ["function f(a) {\nif (a) { g(); } else if (b) { h(); }\n}", [2]],
  [
    "function f(a) {\nlet x = 0;\nif (a) { x = 1; } else if (!a) { x = 2; } else { throw unreachable(a); }\nreturn x;\n}",
    [],
  ],
  ["for (const x of xs) {\nif (x) { continue; } else if (!x) { g(x); } else { throw unreachable(x); }\n}", []],
];

for (const [code, lines] of CASES) {
  await test(`the guard rule flags lines [${lines.join(", ")}] of ${JSON.stringify(code)}`, () => {
    assert.deepEqual(
      linter.verify(code, RULES).map((finding) => finding.line),
      lines,
    );
  });
}

const FETCH_RULES = {
  rules: { "no-restricted-syntax": /** @type {["error", typeof FETCH_RULE]} */ (["error", FETCH_RULE]) },
};

/**
 * Each case: a module, then the lines of its findings; regression: OpenTopoMap tiles were fetched HTTP-cacheable.
 * @type {[string, number[]][]}
 */
const FETCH_CASES = [
  ["fetch(url, { signal });", [1]],
  ["fetch(url);", [1]],
  ["platformFetch(url, { cache: 'default' });", [1]],
  ["fetch(url, { signal, cache: 'no-store' });", []],
  ["platformFetch(url, { headers, cache: 'no-store' });", []],
];

for (const [code, lines] of FETCH_CASES) {
  await test(`the fetch rule flags lines [${lines.join(", ")}] of ${JSON.stringify(code)}`, () => {
    assert.deepEqual(
      linter.verify(code, FETCH_RULES).map((finding) => finding.line),
      lines,
    );
  });
}
