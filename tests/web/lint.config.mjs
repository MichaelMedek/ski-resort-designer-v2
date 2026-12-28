/*
The one lint gate for every JavaScript module: all core rules plus the strictest type-aware, sonarjs, unicorn, jsdoc and Playwright presets, with inline disable comments rejected.
A rule is off only where it contradicts another enabled rule or a binding rule of CLAUDE.md, or where it enforces pure taste that prevents no defect; each has its reason.
*/
import { buildPrograms } from "./tsprograms.mjs";
import { FETCH_RULE, GUARD_RULES } from "./guard_rules.mjs";
import globals from "globals";
import js from "@eslint/js";
import jsdoc from "eslint-plugin-jsdoc";
import playwright from "eslint-plugin-playwright";
import prettier from "eslint-config-prettier";
import sonarjs from "eslint-plugin-sonarjs";
import tseslint from "typescript-eslint";
import unicorn from "eslint-plugin-unicorn";

const TS_PREFIX = "@typescript-eslint/";
// The Python gate's size limits in pyproject.toml (McCabe and pylint), so both languages meet one bar; a test asserts they agree.
const MAX_COMPLEXITY = 10;
const MAX_STATEMENTS = 50;
const MAX_PARAMS = 5;
const MAX_DEPTH = 5;
const typed = [...tseslint.configs.strictTypeChecked, ...tseslint.configs.stylisticTypeChecked];

/**
 * The names of the rules a typed config sets.
 * @param {(typeof typed)[number]} config - one typescript-eslint config
 * @returns {string[]} its rule names
 */
const ruleNames = (config) => {
  if (config.rules === undefined) {
    return [];
  } else if (config.rules !== undefined) {
    return Object.keys(config.rules);
  } else {
    throw new Error("unreachable: a config sets rules or not");
  }
};

// A typescript-eslint extension rule replaces the core rule of the same name; running both reports every finding twice.
const replacedCore = Object.fromEntries(
  typed
    .flatMap((config) => ruleNames(config))
    .filter((name) => name.startsWith(TS_PREFIX) && Object.hasOwn(js.configs.all.rules, name.slice(TS_PREFIX.length)))
    .map((name) => [name.slice(TS_PREFIX.length), "off"]),
);

/** Rules that enforce taste only: they catch no defect, and their rewrites read no better. */
const TASTE_ONLY = [
  "capitalized-comments",
  "func-style",
  "id-length",
  "init-declarations",
  "line-comment-position",
  "max-classes-per-file",
  "max-lines",
  "max-lines-per-function",
  "no-continue",
  "no-inline-comments",
  "no-plusplus",
  "no-underscore-dangle",
  "prefer-destructuring",
  "sort-imports",
  "unicorn/consistent-arrow-return-style",
  "unicorn/consistent-boolean-name",
  "unicorn/max-nested-calls",
  "unicorn/name-replacements",
  "unicorn/no-array-reduce",
  "unicorn/no-await-expression-member",
  "unicorn/no-keyword-prefix",
  "unicorn/no-manually-wrapped-comments",
  "unicorn/no-return-array-push",
  "unicorn/no-unreadable-for-of-expression",
  "unicorn/no-unreadable-new-expression",
  "unicorn/prefer-global-this",
  "unicorn/prefer-query-selector",
];

// The restricted syntax of every module; the app modules add the fetch rule, which a list of its own would replace.
const RESTRICTED = [
  {
    selector: "ChainExpression",
    message: "No optional chaining: access strictly and let a broken invariant throw.",
  },
  {
    selector: "LogicalExpression[operator='??']",
    message: "No `??` default: access strictly and let a broken invariant throw.",
  },
  {
    selector: "AssignmentExpression[operator='??=']",
    message: "No `??=` default: access strictly and let a broken invariant throw.",
  },
  // CLAUDE.md's closed-sets principle: every case is an explicit if or else-if, and the final else only throws the unreachable error: `throw unreachable(subject);` where the type checker narrows the subject to never, else `throw new Error("unreachable: ...");`.
  {
    selector: "IfStatement > BlockStatement.alternate:not([body.length=1]:has(> ThrowStatement))",
    message: "An else that does work: name the case with else-if; the final else only throws the unreachable error.",
  },
  {
    selector: "IfStatement > :not(BlockStatement, IfStatement).alternate",
    message: "A bare else: the final else is a block that only throws the unreachable error.",
  },
  {
    selector: "IfStatement > IfStatement.alternate:not([alternate])",
    message:
      "An else-if chain without a final else: the chain names every case, and its final else throws the unreachable error.",
  },
  ...GUARD_RULES,
];

export default [
  {
    ignores: [
      "docs/vendor/**",
      "tests/web/node_modules/**",
      "tests/web/test-results/**",
      "tests/web/playwright-report/**",
    ],
  },
  {
    linterOptions: { noInlineConfig: true, reportUnusedDisableDirectives: "error", reportUnusedInlineConfigs: "error" },
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      parserOptions: { programs: buildPrograms().map(({ program }) => program) },
    },
  },
  js.configs.all,
  ...typed,
  sonarjs.configs.recommended,
  unicorn.configs.all,
  jsdoc.configs["flat/recommended-typescript-flavor-error"],
  {
    rules: {
      ...replacedCore,
      ...Object.fromEntries(TASTE_ONLY.map((name) => [name, "off"])),
      // CLAUDE.md: no `?.` or `??` around the code's own data; invariants use strict access and fail loudly.
      "no-restricted-syntax": ["error", ...RESTRICTED],
      // Both push towards `?.` and `??`, which the rule above forbids.
      "@typescript-eslint/prefer-nullish-coalescing": "off",
      "@typescript-eslint/prefer-optional-chain": "off",
      // CLAUDE.md: a closed set is handled with if/else-if and throws in its final else; these rules would delete that else.
      "no-else-return": "off",
      "unicorn/no-useless-else": "off",
      // Contradicts CLAUDE.md's closed-sets principle: every case is an explicit branch, and no-ternary forbids the conditional expression.
      "unicorn/prefer-ternary": "off",
      // Contradicts CLAUDE.md's closed-sets principle: the explicit last case (`else if (!x)` after `if (x)`) is one the type checker already knows holds.
      "@typescript-eslint/no-unnecessary-condition": "off",
      // Contradicts CLAUDE.md's closed-sets principle: the explicit complementary case of a boolean is a negated condition followed by the unreachable else.
      "unicorn/no-negated-condition": "off",
      // Contradicts CLAUDE.md's closed-sets principle: the explicit last case (`else if (x !== null)` after `if (x === null)`) compares a subject already narrowed to another type.
      "sonarjs/different-types-comparison": "off",
      // The insertion order of an object literal is the key order of the JSON it serialises to (project file, worker protocol), which the data contracts fix.
      "sort-keys": "off",
      // The data contracts (HF files, the worker protocol, the project file) fix snake_case keys; identifiers stay camelCase.
      camelcase: ["error", { properties: "never" }],
      // A fire-and-forget promise satisfies no-floating-promises and unicorn/prefer-await only as the statement `void p;`; its rejection still reaches the crash screen through the unhandledrejection handler.
      "no-void": ["error", { allowAsStatement: true }],
      // Contradicts unicorn/no-useless-undefined and the strict `=== undefined` narrowing the type checker needs.
      "no-undefined": "off",
      // JSON, the worker protocol and the project file carry `null`; JSON has no `undefined`.
      "unicorn/no-null": "off",
      // Contradicts jsdoc/require-asterisk-prefix; JSDoc blocks carry their asterisks.
      "unicorn/no-asterisk-prefix-in-documentation-comments": "off",
      // Contradicts the JSDoc type cast, which is a single-line block by definition.
      "unicorn/single-line-block-comment-style": "off",
      // Contradicts CLAUDE.md's closed-sets principle, as unicorn/no-negated-condition does.
      "no-negated-condition": "off",
      // The type checker resolves every identifier against the exact environment of its program and reports unknown ones itself.
      "no-undef": "off",
      // Known false positives on every module-level assignment after an await; there is no shared-state race in one event loop.
      "require-atomic-updates": "off",
      // Product rule: every destructive action asks for confirmation first, which the native confirm dialog does.
      "no-alert": "off",
      // A worker's `self.onmessage` and the runtime's patched `self.fetch` are the worker API itself.
      "unicorn/no-global-object-property-assignment": "off",
      // A module owns its state (the worker's session, the app's busy flag); wrapping it in an object adds nothing.
      "unicorn/no-top-level-assignment-in-function": "off",
      // Progress callbacks and unused mode hooks are deliberately no-ops.
      "@typescript-eslint/no-empty-function": "off",
      // Ordered awaits (retries, real mouse input, staged downloads) are sequential on purpose.
      "no-await-in-loop": "off",
      // Rewriting `then(ok, failed)` as `then(ok).catch(failed)` changes which errors are caught.
      "unicorn/prefer-then-catch": "off",
      // Pushes towards capturing outer variables instead of passing explicit arguments, the opposite of CLAUDE.md.
      "unicorn/no-unnecessary-parameters": "off",
      // The repository names every file in snake_case, Python and JavaScript alike.
      "unicorn/filename-case": ["error", { case: "snakeCase" }],
      // One declaration per statement; "always" (the default) would merge unrelated declarations.
      "one-var": ["error", "never"],
      // Functions are hoisted; a variable or class read before its declaration stays an error.
      "no-use-before-define": ["error", { functions: false, classes: true, variables: true }],
      complexity: ["error", { max: MAX_COMPLEXITY }],
      "max-statements": ["error", { max: MAX_STATEMENTS }],
      "max-params": ["error", { max: MAX_PARAMS }],
      "max-depth": ["error", { max: MAX_DEPTH }],
      // A number with a meaning gets a named constant; a value inside a named constant object already has its name, and 2 halves and pairs.
      "no-magic-numbers": [
        "error",
        {
          ignore: [-1, 0, 1, 2],
          ignoreArrayIndexes: true,
          ignoreDefaultValues: true,
          enforceConst: true,
          detectObjects: false,
        },
      ],
      // A number reads correctly in a template; objects, nullish values and arrays (which print as "[object Object]" or "undefined") stay errors.
      "@typescript-eslint/restrict-template-expressions": ["error", { allowNumber: true }],
      // An arrow shorthand that calls a void function (`() => location.reload()`) is not a confusing use of its value.
      "@typescript-eslint/no-confusing-void-expression": ["error", { ignoreArrowShorthand: true }],
      "@typescript-eslint/ban-ts-comment": [
        "error",
        { "ts-check": true, "ts-expect-error": true, "ts-ignore": true, "ts-nocheck": true },
      ],
      "@typescript-eslint/strict-boolean-expressions": [
        "error",
        { allowString: false, allowNumber: false, allowNullableObject: false },
      ],
      "@typescript-eslint/switch-exhaustiveness-check": [
        "error",
        { requireDefaultForNonUnion: true, considerDefaultExhaustiveForUnions: false },
      ],
      "@typescript-eslint/prefer-readonly": "error",
      "@typescript-eslint/promise-function-async": "error",
      "@typescript-eslint/require-array-sort-compare": ["error", { ignoreStringArrays: false }],
      "@typescript-eslint/no-unnecessary-qualifier": "error",
      "@typescript-eslint/no-useless-empty-export": "error",
      // Like the Python gate (pydocstyle public functions, Google Args): every exported function has a description and documents each parameter; the type checker infers return types, so no boilerplate Returns, Throws or Yields tag is required.
      "jsdoc/require-jsdoc": [
        "error",
        {
          publicOnly: true,
          require: {
            FunctionDeclaration: true,
            MethodDefinition: true,
            ClassDeclaration: true,
            ArrowFunctionExpression: true,
            FunctionExpression: true,
          },
        },
      ],
      "jsdoc/require-description": "error",
      "jsdoc/require-returns": "off",
      "jsdoc/require-yields": "off",
      "jsdoc/require-throws": "off",
      "jsdoc/check-indentation": "error",
      "jsdoc/no-bad-blocks": "error",
      "jsdoc/no-blank-block-descriptions": "error",
      "jsdoc/no-defaults": "error",
      "jsdoc/require-asterisk-prefix": "error",
      "jsdoc/require-hyphen-before-param-description": "error",
      "jsdoc/sort-tags": "error",
    },
  },
  {
    files: ["docs/js/**/*.mjs"],
    languageOptions: { globals: { ...globals.browser } },
    // CLAUDE.md: the browser stores persistently only the current design, so every download of the app bypasses the HTTP cache.
    rules: { "no-restricted-syntax": ["error", ...RESTRICTED, FETCH_RULE] },
  },
  {
    files: ["docs/js/worker.mjs", "docs/js/terrain_worker.mjs"],
    languageOptions: { globals: { ...globals.worker } },
  },
  {
    // Node tooling; the browser globals are those of the page that Playwright's evaluate callbacks run in, which unicorn/isolated-functions checks against.
    files: ["tests/web/**/*.mjs", "eslint.config.mjs"],
    languageOptions: { globals: { ...globals.node, ...globals.browser } },
    rules: {
      // The command-line tools report on the console; that is their output.
      "no-console": "off",
      // A test compares against the literal value it expects; naming it would hide what the test checks.
      "no-magic-numbers": "off",
    },
  },
  {
    // The dependency-free TIFF-LZW decoder is bit-level by nature.
    files: ["docs/js/eurodem.mjs"],
    rules: { "no-bitwise": "off" },
  },
  {
    // ESLint finds its config only upwards from each linted file and its plugins resolve only from the Node toolchain, so the root config can only re-export this one.
    files: ["eslint.config.mjs"],
    rules: { "unicorn/no-barrel-files": "off" },
  },
  { ...playwright.configs["flat/recommended"], files: ["tests/web/e2e/**/*.mjs"] },
  {
    // Only the live-network smoke test skips itself, when LIVE is not set; a spec that needs the cached DEM fails without it, and an unconditional skip stays forbidden.
    files: ["tests/web/e2e/**/*.mjs"],
    rules: {
      "playwright/no-skipped-test": ["error", { allowConditional: true }],
      // expectHealthy is the harness's shared assertion (no crash, no console error, no long task, monotonic progress).
      "playwright/expect-expect": ["error", { assertFunctionNames: ["expect", "expectHealthy"] }],
    },
  },
  // Prettier owns the layout; this switches off the few rules that would fight it.
  prettier,
  // The formatter keeps braces as written, so requiring them on every block is compatible with it.
  { rules: { curly: ["error", "all"] } },
];
