// The right panel: the selected object's statistics, profile, warnings, notes and actions; the refusal sentence of the last action; and the per-mode content (node editor, route planner, extension proposals).
import { CLASS_CHOICES, COLOUR_EMOJI, COLOUR_NAME, LIFT_EMOJI, lookup } from "../planner.mjs";
import {
  capacityBasis,
  canAccept,
  colourOf,
  findObject,
  fmtDuration,
  fmtKm,
  fmtM,
  fmtPct,
  liftTypeName,
  liftWarningSentence,
  nodeById,
  noteSentence,
  objectWarnings,
} from "../state.mjs";
import { itemAt, present } from "../strict.mjs";
import { liftProfile, slopeProfile } from "./profile.mjs";

/**
 * @typedef {import("../main.mjs").App} App
 * @typedef {import("../main.mjs").EditDraft} EditDraft
 * @typedef {import("../protocol.mjs").Slope} Slope
 * @typedef {import("../protocol.mjs").Lift} Lift
 * @typedef {import("../protocol.mjs").Route} Route
 * @typedef {import("../planner.mjs").RunClass} RunClass
 */
/**
 * The attributes of a panel element: event handlers under on…, the disabled flag, and plain attributes.
 * @typedef {Readonly<Record<string, string | boolean | ((event: Event) => void)>>} Attributes
 */

// Route-planner caps in display order: the maximum class of each difficulty colour.
/**
 * @type {readonly RunClass[]}
 */
export const ROUTE_CAPS = ["novice", "easy", "intermediate", "advanced"];
/**
 * The route criteria in browsing order, with their label.
 * @type {readonly (readonly [string, string])[]}
 */
export const ROUTE_CRITERIA = [
  ["fewest_lifts", "Fewest lifts"],
  ["shortest_slope", "Shortest slope"],
];

/**
 * One element with its attributes and children.
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag - the tag
 * @param {Attributes} attrs - event handlers under on…, the disabled flag and plain attributes
 * @param {...(Node | string)} children - the children
 * @returns {HTMLElementTagNameMap[K]} the element
 * @throws {TypeError} when an attribute's value does not fit its kind
 */
const h = (tag, attrs, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key.startsWith("on")) {
      if (typeof value !== "function") {
        throw new TypeError(`the handler ${key} is no function`);
      }
      node.addEventListener(key.slice(2), value);
    } else if (key === "disabled") {
      if (typeof value !== "boolean") {
        throw new TypeError("disabled is no boolean");
      }
      node.toggleAttribute("disabled", value);
    } else {
      if (typeof value !== "string") {
        throw new TypeError(`the attribute ${key} is no string`);
      }
      node.setAttribute(key, value);
    }
  }
  node.append(...children);
  return node;
};

/**
 * A pill button.
 * @param {string} label - its label
 * @param {() => void} onclick - its action
 * @param {boolean} disabled - whether it is disabled
 * @returns {HTMLButtonElement} the button
 */
const button = (label, onclick, disabled) => h("button", { class: "pill", onclick, disabled }, label);

/**
 * A statistics table.
 * @param {readonly (readonly [string, string])[]} rows - label and value of each row
 * @returns {HTMLTableElement} the table
 */
const table = (rows) =>
  h("table", { class: "stats" }, ...rows.map(([key, value]) => h("tr", {}, h("th", {}, key), h("td", {}, value))));

/**
 * A list of warnings or notes.
 * @param {readonly string[]} sentences - the sentences
 * @param {string} cls - the list's class
 * @param {string} icon - the icon before each sentence
 * @returns {HTMLUListElement} the list
 */
const warningsBlock = (sentences, cls, icon) =>
  h("ul", { class: cls }, ...sentences.map((sentence) => h("li", {}, `${icon} ${sentence}`)));

/**
 * The head of the object panel.
 * @param {string} title - the title
 * @param {HTMLElement} badge - the kind badge
 * @param {App} app - the app
 * @returns {HTMLDivElement} the head
 */
const header = (title, badge, app) =>
  h(
    "div",
    { class: "panel-head" },
    h("h2", {}, title),
    badge,
    button(
      "✖️ Close",
      () => {
        app.actions.close();
      },
      false,
    ),
  );

/**
 * The object's name.
 * @param {Slope | Lift} obj - the object
 * @returns {HTMLParagraphElement} the name line
 */
const nameBlock = (obj) => h("p", { class: "object-name" }, obj.name);

/**
 * The difficulty choice of a slope's edit.
 * @param {EditDraft} draft - the open edit
 * @returns {HTMLSelectElement} the choice
 */
const difficultyChoice = (draft) => {
  const select = h("select", { class: "edit-difficulty", "aria-label": "Difficulty" });
  for (const [value, label] of CLASS_CHOICES) {
    const option = h("option", { value }, label);
    if (value === draft.value) {
      option.selected = true;
    }
    select.append(option);
  }
  select.addEventListener("change", () => {
    draft.value = select.value;
    draft.isValueEdited = true;
  });
  return select;
};

/**
 * The capacity field of a lift's edit.
 * @param {EditDraft} draft - the open edit
 * @returns {HTMLInputElement} the field
 */
const capacityField = (draft) => {
  const field = h("input", {
    type: "number",
    class: "edit-capacity",
    min: "1",
    step: "1",
    value: draft.value,
    "aria-label": "Capacity, persons per hour",
  });
  field.addEventListener("input", () => {
    draft.value = field.value;
    draft.isValueEdited = true;
  });
  return field;
};

/**
 * Press a button when Enter is pressed in a field; a disabled button ignores it, exactly as it ignores a click.
 * @param {HTMLElement} field - the field
 * @param {HTMLButtonElement} target - the button
 */
const onEnter = (field, target) => {
  field.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      target.click();
    }
  });
};

/**
 * A new edit of an object, holding its shown name and difficulty or capacity.
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @returns {EditDraft} the draft
 */
export const newDraft = (found) => ({
  id: found.obj.id,
  name: found.obj.name,
  value: found.kind === "slope" ? found.obj.class : String(Math.round(found.obj.stats.capacity)),
  isValueEdited: false,
});

/**
 * Whether a draft can be applied: an object needs a name.
 * @param {EditDraft} draft - the open edit
 * @returns {boolean} true when Apply is offered
 */
const isApplicable = (draft) => draft.name.trim() !== "";

/**
 * The one edit of an object's properties: its name, and a slope's difficulty or a lift's capacity. A difficulty or capacity is sent only once the user changed its field, so saving a new name never freezes the terrain's difficulty or the sized capacity, and re-entering the derived value shown sets it.
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {EditDraft} draft - the open edit, which every field writes to, so a render keeps what was typed
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the edit
 */
const editBlock = (app, found, draft, busy) => {
  const name = h("input", { type: "text", class: "edit-name", value: draft.name, "aria-label": "Name" });
  const extra = found.kind === "slope" ? difficultyChoice(draft) : capacityField(draft);
  const save = () => {
    app.actions.edit({
      object_id: draft.id,
      name: draft.name.trim(),
      difficulty: found.kind === "slope" && draft.isValueEdited ? draft.value : null,
      capacity: found.kind === "lift" && draft.isValueEdited ? Number(draft.value) : null,
    });
  };
  const apply = button("✔️ Apply", save, busy || !isApplicable(draft));
  name.addEventListener("input", () => {
    draft.name = name.value;
    apply.disabled = busy || !isApplicable(draft);
  });
  onEnter(name, apply);
  onEnter(extra, apply);
  // A fresh edit takes the keyboard; a render of a draft already typed in leaves the focus where the user put it.
  if (draft.name === found.obj.name && !draft.isValueEdited) {
    queueMicrotask(() => {
      name.focus();
    });
  }
  return h(
    "div",
    { class: "edit" },
    h("label", {}, "Name", name),
    h("label", {}, found.kind === "slope" ? "Difficulty" : "Capacity (p/h)", extra),
    apply,
  );
};

/**
 * The edit of an object while one is open, otherwise its name.
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLElement} the edit or the name line
 * @throws {Error} when the open edit belongs to another object
 */
const nameOrEdit = (app, found, busy) => {
  const { draft } = app;
  if (draft === null) {
    return nameBlock(found.obj);
  }
  if (draft.id !== found.obj.id) {
    throw new Error(`the open edit of ${draft.id} shows on ${found.obj.id}`);
  }
  return editBlock(app, found, draft, busy);
};

/**
 * The Edit and Delete buttons of an object.
 * @param {App} app - the app
 * @param {Slope | Lift} obj - the object
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the buttons
 */
const actions = (app, obj, busy) =>
  h(
    "div",
    { class: "row" },
    button(
      "✏️ Edit",
      () => {
        app.actions.startEdit();
      },
      busy,
    ),
    button(
      "🗑️ Delete",
      () => {
        app.actions.deleteObject(obj.id);
      },
      busy,
    ),
  );

/**
 * The panel of a slope.
 * @param {App} app - the app
 * @param {Slope} slope - the slope
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const slopeView = (app, slope, busy) => {
  const colour = colourOf(slope.class);
  const { stats } = slope;
  const widths = `${Math.round(Math.min(...slope.width))}–${Math.round(Math.max(...slope.width))} m`;
  const badge = h("span", { class: `badge ${colour}` }, `${COLOUR_EMOJI[colour]} ${COLOUR_NAME[colour]}`);
  return [
    header("⛷️ Slope", badge, app),
    nameOrEdit(app, { kind: "slope", obj: slope }, busy),
    table([
      ["Top / bottom elevation", `${fmtM(stats.top_z)} / ${fmtM(stats.bottom_z)}`],
      ["Length", fmtM(stats.length)],
      ["Drop", fmtM(stats.drop)],
      ["Average gradient", fmtPct(stats.mean_grade)],
      ["Steepest section", `${fmtPct(stats.steep300)} over 300 m`],
      ["Difficulty", slope.class_set ? "as mapped or edited" : "from the terrain"],
      ["Cross-slope", fmtPct(stats.cross_slope)],
      ["Width", widths],
    ]),
    slopeProfile(slope),
    warningsBlock(objectWarnings(slope), "warnings", "⚠️"),
    actions(app, slope, busy),
  ];
};

/**
 * The elevation of a station node.
 * @param {Map<string, import("../protocol.mjs").PlanNode>} nodes - the nodes by id
 * @param {string} id - the station node
 * @returns {number} its elevation
 * @throws {Error} when the state holds no such node
 */
const stationZ = (nodes, id) => {
  const node = nodes.get(id);
  if (node === undefined) {
    throw new Error(`the state holds no station node ${id}`);
  }
  return node.z;
};

/**
 * The panel of a lift.
 * @param {App} app - the app
 * @param {Lift} lift - the lift
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const liftView = (app, lift, busy) => {
  const nodes = nodeById(present(app.state, "the state"));
  const { stats } = lift;
  const capacity =
    stats.cabin === null
      ? `${Math.round(stats.capacity)} p/h`
      : `${Math.round(stats.capacity)} p/h, cabin ${stats.cabin} persons`;
  const badge = h("span", { class: "badge lift" }, `${LIFT_EMOJI[lift.type]} ${liftTypeName(lift.type)}`);
  const warnings = [
    ...lift.warnings.map((warning) => liftWarningSentence(warning, lift.type)),
    ...objectWarnings(lift),
  ];
  return [
    header("🚡 Lift", badge, app),
    nameOrEdit(app, { kind: "lift", obj: lift }, busy),
    table([
      ["Bottom / top elevation", `${fmtM(stationZ(nodes, lift.bottom))} / ${fmtM(stationZ(nodes, lift.top))}`],
      ["Horizontal / inclined length", `${fmtM(stats.length)} / ${fmtM(stats.inclined_length)}`],
      ["Vertical rise", fmtM(stats.rise)],
      ["Inclination", fmtPct(stats.inclination)],
      ["Pylons", String(stats.n_pylons)],
      ["Ride time", fmtDuration(stats.ride_time)],
      ["Capacity", `${capacity}, ${capacityBasis(lift)}`],
    ]),
    liftProfile(lift),
    warningsBlock(
      lift.notes.map((note) => noteSentence(note, lift.type)),
      "notes",
      "ℹ️",
    ),
    warningsBlock(warnings, "warnings", "⚠️"),
    actions(app, lift, busy),
  ];
};

/**
 * A hint line.
 * @param {string} text - the hint
 * @returns {HTMLParagraphElement} the line
 */
const hint = (text) => h("p", { class: "hint" }, text);

/**
 * The node editor.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const nodesView = (app, busy) => {
  const count = app.selectedNodes.size;
  /**
   * @type {Element[]}
   */
  const out = [
    h("div", { class: "panel-head" }, h("h2", {}, "🔗 Node editor")),
    hint("Drag a node to move it. Click nodes to select them. Click a slope to add a node on it."),
    h("p", {}, `${count} node${count === 1 ? "" : "s"} selected`),
    h(
      "div",
      { class: "row" },
      button(
        "🔗 Merge",
        () => {
          app.actions.mergeNodes();
        },
        busy || count < 2,
      ),
      button(
        "🗑️ Delete node(s)",
        () => {
          app.actions.deleteNodes();
        },
        busy || count < 1,
      ),
      button(
        "✂️ Cut",
        () => {
          app.actions.cut();
        },
        busy || count !== 2,
      ),
    ),
  ];
  if (app.detached.length > 0) {
    out.push(
      h(
        "p",
        { class: "info" },
        `Detached, since they can no longer run downhill to the new position: ${app.detached.join(", ")}.`,
      ),
    );
  }
  return out;
};

/**
 * The difficulty-cap buttons of the route planner.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the buttons
 */
const capButtons = (app, busy) =>
  h(
    "div",
    { class: "row caps" },
    ...ROUTE_CAPS.map((cap) => {
      const colour = colourOf(cap);
      const capButton = button(
        `max ${COLOUR_EMOJI[colour]}`,
        () => {
          app.actions.routeCap(cap);
        },
        busy,
      );
      if (cap === app.routeCap) {
        capButton.classList.add("active");
      }
      return capButton;
    }),
  );

/**
 * The name of a route step of each kind the protocol defines; an unknown kind is a broken contract.
 * @type {Readonly<Record<import("../protocol.mjs").RouteStep["kind"], (app: App, step: import("../protocol.mjs").RouteStep) => string>>}
 */
const STEP_NAME = Object.freeze({
  slope: (app, step) => app.nameOf(step.id),
  lift: (app, step) => app.nameOf(step.id),
  lift_down: (app, step) => `${app.nameOf(step.id)} (down)`,
  walk: () => "🚶 Walk",
});

/**
 * The steps of a route by name; a slope ridden across several of its sections is one step for the skier, a lift ridden downhill is marked, so an up and a down ride never merge, and a walk connection is a step of its own.
 * @param {App} app - the app
 * @param {Route} route - the route
 * @returns {string[]} the names of its slopes, lifts and walks
 */
const stepNames = (app, route) => {
  /**
   * @type {string[]}
   */
  const names = [];
  for (const step of route.steps) {
    const name = lookup(STEP_NAME, step.kind, "route step kind")(app, step);
    if (names.at(-1) !== name) {
      names.push(name);
    }
  }
  return names;
};

/**
 * The route planner.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const routeView = (app, busy) => {
  /**
   * @type {Element[]}
   */
  const out = [h("div", { class: "panel-head" }, h("h2", {}, "🧭 Route planner"))];
  if (app.routes === null) {
    out.push(hint(app.routeEnds.length === 0 ? "Click a start node." : "Click an end node."));
    return out;
  }
  const [key, label] = itemAt(ROUTE_CRITERIA, app.routeCriterion);
  const route = lookup(lookup(app.routes, app.routeCap, "route cap"), key, "route criterion");
  const browse = h(
    "div",
    { class: "row browse" },
    button(
      "◀",
      () => {
        app.actions.routeBrowse(-1);
      },
      busy,
    ),
    h("span", {}, label),
    button(
      "▶",
      () => {
        app.actions.routeBrowse(1);
      },
      busy,
    ),
  );
  out.push(capButtons(app, busy), browse);
  if (route === null) {
    out.push(h("p", { class: "info" }, "No route up to this difficulty."));
    return out;
  }
  out.push(
    table([
      ["Lift rides", String(route.n_lifts)],
      ["Distance skied", fmtKm(route.slope_length)],
    ]),
    h("ol", { class: "steps" }, ...stepNames(app, route).map((name) => h("li", {}, name))),
    hint("Click a new start node to plan another route."),
  );
  return out;
};

/**
 * The title and prompt of each lasso tool.
 * @type {Readonly<Record<import("../main.mjs").LassoTool, readonly [string, string]>>}
 */
const LASSO_VIEW = Object.freeze({
  connect: [
    "🤝 Connect",
    "Click around the resorts to connect and the terrain between them; double-click closes the lasso.",
  ],
  extend: ["🪄 Extend", "Click around the terrain you want to open up; double-click closes the lasso."],
});

/**
 * The lines describing a proposal; proposed objects get their names when accepted, until then they are described by kind and size, and each lift carries its warnings and notes as the lift panel lists them.
 * @param {import("../protocol.mjs").Proposal} proposal - the proposal
 * @returns {HTMLLIElement[]} one line per slope and lift
 */
const proposalItems = (proposal) => [
  ...proposal.slopes.map((slope) => {
    const colour = colourOf(slope.class);
    return h(
      "li",
      {},
      `${COLOUR_EMOJI[colour]} ${COLOUR_NAME[colour]} slope, ${fmtM(slope.stats.length)}, ${fmtM(slope.stats.drop)} drop`,
    );
  }),
  ...proposal.lifts.map((lift) =>
    h(
      "li",
      {},
      `${LIFT_EMOJI[lift.type]} ${liftTypeName(lift.type)}, ${fmtM(lift.stats.length)}, ${fmtM(lift.stats.rise)} rise`,
      warningsBlock(
        lift.warnings.map((warning) => liftWarningSentence(warning, lift.type)),
        "warnings",
        "⚠️",
      ),
      warningsBlock(
        lift.notes.map((note) => noteSentence(note, lift.type)),
        "notes",
        "ℹ️",
      ),
    ),
  ),
];

/**
 * The Accept and Discard buttons of the proposals.
 * @param {App} app - the app
 * @param {import("../protocol.mjs").Proposal} proposal - the shown proposal
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the buttons
 */
const proposalButtons = (app, proposal, busy) => {
  const { proposals } = present(app.state, "the state");
  const allIds = proposals.map((other) => other.id);
  return h(
    "div",
    { class: "row" },
    button(
      "✅ Accept",
      () => {
        app.actions.accept([proposal.id]);
      },
      busy || !canAccept(proposal, proposals),
    ),
    button(
      "✅ Accept all",
      () => {
        app.actions.accept(allIds);
      },
      busy,
    ),
    button(
      "✖️ Discard",
      () => {
        app.actions.discard([proposal.id]);
      },
      busy,
    ),
    button(
      "🗑️ Discard all",
      () => {
        app.actions.discardAll(allIds);
      },
      busy,
    ),
  );
};

/**
 * The lasso tools and their proposals.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const extendView = (app, busy) => {
  const { proposals } = present(app.state, "the state");
  const tool = proposals.length > 0 ? app.proposalTool : app.mode;
  if (tool !== "connect" && tool !== "extend") {
    throw new Error(`the lasso panel shows for the mode ${String(tool)}`);
  }
  const [title, prompt] = LASSO_VIEW[tool];
  /**
   * @type {Element[]}
   */
  const out = [h("div", { class: "panel-head" }, h("h2", {}, title))];
  if (proposals.length === 0) {
    if (!busy) {
      out.push(hint(prompt));
    }
    return out;
  }
  const proposal = itemAt(proposals, app.proposal);
  out.push(
    h(
      "div",
      { class: "row browse" },
      button(
        "◀",
        () => {
          app.actions.proposalBrowse(-1);
        },
        busy,
      ),
      h("span", {}, `Proposal ${app.proposal + 1} of ${proposals.length}`),
      button(
        "▶",
        () => {
          app.actions.proposalBrowse(1);
        },
        busy,
      ),
    ),
    h("ul", { class: "steps" }, ...proposalItems(proposal)),
    proposalButtons(app, proposal, busy),
  );
  return out;
};

const MODE_HINTS = Object.freeze({
  slope: "Click two or more points along the line you want to ski; double-click the last one.",
  lift: "Click one station, then the other; the lower one becomes the bottom station.",
});

/**
 * The content of the active mode.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const modeContent = (app, busy) => {
  if (app.mode === "nodes") {
    return nodesView(app, busy);
  }
  if (app.mode === "route") {
    return routeView(app, busy);
  }
  if (app.mode === "extend" || app.mode === "connect" || present(app.state, "the state").proposals.length > 0) {
    return extendView(app, busy);
  }
  if (app.mode === "slope" || app.mode === "lift") {
    return [hint(MODE_HINTS[app.mode])];
  }
  return [];
};

/**
 * Everything the panel shows for the current app state; an empty list hides the panel.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} the content
 */
export const panelContent = (app, busy) => {
  /**
   * @type {Element[]}
   */
  const out = [];
  if (app.message !== null) {
    out.push(h("p", { class: "refusal", role: "status" }, app.message));
  }
  out.push(...modeContent(app, busy));
  if (app.selectedId !== null) {
    const found = present(findObject(present(app.state, "the state"), app.selectedId), "the selected object");
    if (found.kind === "slope") {
      out.push(...slopeView(app, found.obj, busy));
    } else {
      out.push(...liftView(app, found.obj, busy));
    }
  }
  return out;
};
