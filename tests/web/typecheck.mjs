// Strict type check of every JavaScript module in the repository; any diagnostic fails the check.
import { buildPrograms } from "./tsprograms.mjs";
import process from "node:process";
import ts from "typescript";

/**
 * How diagnostics name files and lines.
 * @type {ts.FormatDiagnosticsHost}
 */
const FORMAT_HOST = {
  getCanonicalFileName: (fileName) => fileName,
  getCurrentDirectory: () => process.cwd(),
  getNewLine: () => "\n",
};

const counts = buildPrograms().map(({ name, program }) => {
  const diagnostics = ts.getPreEmitDiagnostics(program);
  if (diagnostics.length > 0) {
    process.stderr.write(`${name}: ${diagnostics.length} errors\n`);
    process.stderr.write(ts.formatDiagnosticsWithColorAndContext(diagnostics, FORMAT_HOST));
  }
  return diagnostics.length;
});
process.exitCode = counts.every((count) => count === 0) ? 0 : 1;
