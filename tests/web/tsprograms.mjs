/*
The three type-check programs (main thread, module workers, Node tooling), shared by the type check and the linter.
Beside each vendored runtime bundle the compiler host serves a declaration that re-exports the official types of the same npm version, so the minified bundles themselves are never type-checked.
*/
import { fileURLToPath } from "node:url";
import { readFileSync } from "node:fs";
import ts from "typescript";

const HERE = new URL(".", import.meta.url);
const ROOT = new URL("../../", HERE);

/**
 * Absolute path of a repository file.
 * @param {string} relative - path from the repository root
 * @returns {string} the absolute file-system path
 */
const repositoryPath = (relative) => fileURLToPath(new URL(relative, ROOT));

/**
 * Read a JSON file of the repository.
 * @param {string} relative - path from the repository root
 * @returns {unknown} the parsed document
 */
const readJson = (relative) => JSON.parse(readFileSync(repositoryPath(relative), "utf8"));

/**
 * The vendored libraries the type check types by their npm package; `bundle` is the module the app imports, absent for deck.gl, which is a classic script typed as a global.
 * @type {{ name: string, bundle: string | undefined }[]}
 */
const VENDORED = [
  { name: "maplibre-gl", bundle: "docs/vendor/maplibre-gl/maplibre-gl.mjs" },
  { name: "pyodide", bundle: "docs/vendor/pyodide/pyodide.mjs" },
  { name: "deck.gl", bundle: undefined },
];

/**
 * Check that the runtime's manifest and the npm type packages name the same release of each vendored library.
 * @throws {Error} when an npm type package differs from the vendored version
 */
const checkVendoredVersions = () => {
  const manifest = /** @type {{ versions: Record<string, string> }} */ (readJson("docs/vendor/VERSIONS.json"));
  const pins = /** @type {{ devDependencies: Record<string, string> }} */ (readJson("tests/web/package.json"));
  for (const { name } of VENDORED) {
    if (pins.devDependencies[name] !== manifest.versions[name]) {
      throw new Error(
        `tests/web/package.json pins ${name} ${String(pins.devDependencies[name])}, the vendored runtime is ${String(manifest.versions[name])}`,
      );
    } else if (pins.devDependencies[name] === manifest.versions[name]) {
      // The pin and the vendored runtime agree: the next library is checked.
    } else {
      throw new Error("unreachable: a pin equals the vendored version or not");
    }
  }
};

/** Each vendored bundle's sibling declaration path, mapped to its re-export of the npm package that `paths` points at. */
const DECLARATIONS = new Map(
  VENDORED.filter(({ bundle }) => bundle !== undefined).map(({ name, bundle }) => [
    repositoryPath(String(bundle).replace(/\.mjs$/v, ".d.mts")),
    name,
  ]),
);

export const CONFIGS = ["tsconfig.app.json", "tsconfig.worker.json", "tsconfig.node.json"];

/**
 * Read one tsconfig next to this module.
 * @param {string} name - file name of the tsconfig
 * @returns {ts.ParsedCommandLine} the parsed configuration
 * @throws {Error} when the tsconfig cannot be read or holds an error
 */
const parseConfig = (name) => {
  const parsed = ts.getParsedCommandLineOfConfigFile(fileURLToPath(new URL(name, HERE)), undefined, {
    ...ts.sys,
    onUnRecoverableConfigFileDiagnostic: (diagnostic) => {
      throw new Error(ts.flattenDiagnosticMessageText(diagnostic.messageText, "\n"));
    },
  });
  if (parsed === undefined) {
    throw new Error(`${name} could not be read`);
  } else if (parsed.errors.length > 0) {
    throw new Error(ts.formatDiagnostics(parsed.errors, ts.createCompilerHost({})));
  } else if (parsed.errors.length === 0) {
    return parsed;
  } else {
    throw new Error("unreachable: a parsed tsconfig holds errors or none");
  }
};

/**
 * Build the program of one tsconfig.
 * @param {string} name - file name of the tsconfig
 * @returns {ts.Program} the program, with the vendored bundles typed by their declarations
 * @throws {Error} when a declaration's package does not resolve; a declaration would otherwise export nothing, silently, since library files are not checked
 */
const buildProgram = (name) => {
  const { options, fileNames } = parseConfig(name);
  const host = ts.createCompilerHost(options, true);
  host.fileExists = (path) => DECLARATIONS.has(path) || ts.sys.fileExists(path);
  host.readFile = (path) => {
    const pkg = DECLARATIONS.get(path);
    if (pkg === undefined) {
      return ts.sys.readFile(path);
    } else if (pkg !== undefined) {
      return `export * from "${pkg}";\n`;
    } else {
      throw new Error("unreachable: a declaration path maps to a package or not");
    }
  };
  for (const [path, pkg] of DECLARATIONS) {
    const { resolvedModule } = ts.resolveModuleName(
      pkg,
      path,
      options,
      host,
      undefined,
      undefined,
      ts.ModuleKind.ESNext,
    );
    if (resolvedModule === undefined) {
      throw new Error(`${name}: "paths" maps no type declaration for the vendored ${pkg}`);
    } else if (resolvedModule !== undefined) {
      // The vendored bundle's package resolves: its declaration exports the package's types.
    } else {
      throw new Error("unreachable: a vendored package resolves or not");
    }
  }
  return ts.createProgram({ rootNames: fileNames, options, host });
};

/**
 * Build every program after checking the vendored versions.
 * @returns {{ name: string, program: ts.Program }[]} one program per tsconfig, named by it
 */
export const buildPrograms = () => {
  checkVendoredVersions();
  return CONFIGS.map((name) => ({ name, program: buildProgram(name) }));
};
