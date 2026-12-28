/*
The guard and fetch selectors of the lint gate, apart so the unit test judges them on small examples without building the type-check programs.
*/
// CLAUDE.md's closed-sets principle for guards: an if without else that leaves its block early by return, throw, continue or break.
const EXIT = ":matches(ReturnStatement, ThrowStatement, ContinueStatement, BreakStatement)";
const GUARD = `IfStatement:not([alternate]):matches(:has(> ${EXIT}.consequent), :has(> BlockStatement.consequent:has(> ${EXIT}:last-child)))`;
// The unreachable error a block of guards ends in: `throw unreachable(subject);` or `throw new Error("unreachable: ...");`.
const UNREACHABLE_THROW =
  "ThrowStatement:matches([argument.callee.name='unreachable'], [argument.callee.name='Error'][argument.arguments.0.value=/^unreachable/], [argument.callee.name='Error'][argument.arguments.0.quasis.0.value.raw=/^unreachable/])";
// A guard is followed only by further guards and then the unreachable error; the first other statement after one, or a guard that ends its block, is the finding.
export const GUARD_RULES = [
  {
    selector: `${GUARD} + :not(${GUARD}, ${UNREACHABLE_THROW}:last-child)`,
    message:
      "A guard followed by work: after a guard only further guards follow, then the unreachable error; otherwise name both cases with if and else-if.",
  },
  {
    selector: `IfStatement:not([alternate]):not(${GUARD})`,
    message:
      "An if that does work without its complementary case: name both cases with if and else-if, then the unreachable error.",
  },
  {
    selector: `${GUARD}:last-child`,
    message:
      "A guard that ends its block: the guards are followed by the unreachable error, or both cases are named with if and else-if.",
  },
];
// CLAUDE.md: the browser stores persistently only the current design, so an app module fetches only with cache "no-store", which keeps every response out of the HTTP cache.
export const FETCH_RULE = {
  selector:
    "CallExpression:matches([callee.name='fetch'], [callee.name='platformFetch']):not(:has(ObjectExpression > Property[key.name='cache'][value.value='no-store']))",
  message:
    'A fetch the HTTP cache may keep: pass cache "no-store", as the browser stores persistently only the current design.',
};
