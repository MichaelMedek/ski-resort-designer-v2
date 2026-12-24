// The right panel: the selected object's statistics, profile, warnings, notes and actions; the refusal sentence of the last action; and the per-mode content (node editor, route planner, extension proposals).
import {
  CLASS_CHOICES,
  CLASS_COLOUR,
  COLOUR_EMOJI,
  LIFT_EMOJI,
  ROUTE_CRITERIA,
  colourLabel,
  lookup,
} from "../planner.mjs";
import {
  capacityBasis,
  canAccept,
  colourOf,
  extremaOf,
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
  segmentRows,
  slopeWarnings,
  routeBestFor,
  routeLegText,
  routeRgba,
} from "../state.mjs";
import { itemAt, present, unreachable } from "../strict.mjs";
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

/**
 * Route-planner caps in display order: the maximum class of each difficulty colour.
 * @type {readonly RunClass[]}
 */
export const ROUTE_CAPS = Object.freeze(/** @type {RunClass[]} */ (Object.keys(CLASS_COLOUR)));

/**
 * The shown one of the planned routes: the route of the chosen difficulty cap and criterion, null where none reaches the end.
 * @param {Pick<App, "routeCap" | "routeCriterion">} app - the app
 * @param {NonNullable<App["routes"]>} routes - the planned routes
 * @returns {Route | null} the route
 */
export const shownRoute = (app, routes) => {
  const [criterion] = itemAt(ROUTE_CRITERIA, app.routeCriterion);
  return lookup(lookup(routes, app.routeCap, "route cap"), criterion, "route criterion");
};

/**
 * Add the event handler an attribute under on… names.
 * @param {HTMLElement} node - the element
 * @param {string} key - the attribute
 * @param {Attributes[string]} value - its value
 */
const setHandler = (node, key, value) => {
  if (typeof value !== "function") {
    throw new TypeError(`the handler ${key} is no function`);
  } else if (typeof value === "function") {
    node.addEventListener(key.slice(2), value);
  } else {
    throw unreachable(value);
  }
};

/**
 * Set the disabled flag of an element.
 * @param {HTMLElement} node - the element
 * @param {Attributes[string]} value - its value
 */
const setFlag = (node, value) => {
  if (typeof value !== "boolean") {
    throw new TypeError("disabled is no boolean");
  } else if (typeof value === "boolean") {
    node.toggleAttribute("disabled", value);
  } else {
    throw unreachable(value);
  }
};

/**
 * Set a plain attribute of an element.
 * @param {HTMLElement} node - the element
 * @param {string} key - the attribute
 * @param {Attributes[string]} value - its value
 */
const setPlain = (node, key, value) => {
  if (typeof value !== "string") {
    throw new TypeError(`the attribute ${key} is no string`);
  } else if (typeof value === "string") {
    node.setAttribute(key, value);
  } else {
    throw unreachable(value);
  }
};

/**
 * Set one attribute of an element: an event handler under on…, the disabled flag, or a plain attribute.
 * @param {HTMLElement} node - the element
 * @param {string} key - the attribute
 * @param {Attributes[string]} value - its value
 */
const setAttribute = (node, key, value) => {
  const isHandler = key.startsWith("on");
  const isFlag = key === "disabled";
  const isPlain = !isHandler && !isFlag;
  if (isHandler) {
    setHandler(node, key, value);
  } else if (isFlag) {
    setFlag(node, value);
  } else if (isPlain) {
    setPlain(node, key, value);
  } else {
    throw new Error("unreachable: an attribute is a handler, the disabled flag or plain");
  }
};

/**
 * One element with its attributes and children.
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag - the tag
 * @param {Attributes} attrs - event handlers under on…, the disabled flag and plain attributes
 * @param {...(Node | string)} children - the children
 * @returns {HTMLElementTagNameMap[K]} the element
 */
const h = (tag, attrs, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    setAttribute(node, key, value);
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
 * The label of a lift type.
 * @param {Lift["type"]} type - the type
 * @returns {string} its emoji and name
 */
const liftLabel = (type) => `${LIFT_EMOJI[type]} ${liftTypeName(type)}`;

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
 * The warning sentences of a lift's own warnings.
 * @param {Pick<Lift, "warnings" | "type">} lift - the lift or proposed lift
 * @returns {string[]} the sentences
 */
const liftWarnings = (lift) => lift.warnings.map((warning) => liftWarningSentence(warning, lift.type));

/**
 * The notes of a lift.
 * @param {Pick<Lift, "notes" | "type">} lift - the lift or proposed lift
 * @returns {HTMLUListElement} the list
 */
const liftNotes = (lift) =>
  warningsBlock(
    lift.notes.map((note) => noteSentence(note, lift.type)),
    "notes",
    "ℹ️",
  );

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
 * The head of a tool's card: its title and the Close that leaves the tool.
 * @param {string} title - the title
 * @param {App} app - the app
 * @returns {HTMLDivElement} the head
 */
const modeHeader = (title, app) =>
  h(
    "div",
    { class: "panel-head" },
    h("h2", {}, title),
    button(
      "✖️ Close",
      () => {
        app.actions.leaveMode();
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
    } else if (value !== draft.value) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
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
    } else if (event.key !== "Enter") {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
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
  value: draftValue(found),
  isValueEdited: false,
  isNameEdited: false,
});

/**
 * The value an edit starts with: a slope's difficulty or a lift's capacity.
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 */
function draftValue(found) {
  if (found.kind === "slope") {
    return found.obj.class;
  } else if (found.kind === "lift") {
    return String(found.obj.stats.capacity);
  } else {
    throw new Error("unreachable: an object is a slope or a lift");
  }
}

/**
 * Whether a draft can be applied: an object needs a name.
 * @param {EditDraft} draft - the open edit
 * @returns {boolean} true when Apply is offered
 */
const isApplicable = (draft) => draft.name.trim() !== "";

/**
 * The value field of an edit and its label: a slope's difficulty choice or a lift's capacity field.
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {EditDraft} draft - the open edit
 * @returns {{extra: HTMLElement, label: string}} the field and its label
 */
const editField = (found, draft) => {
  if (found.kind === "slope") {
    return { extra: difficultyChoice(draft), label: "Difficulty" };
  } else if (found.kind === "lift") {
    return { extra: capacityField(draft), label: "Capacity (p/h)" };
  } else {
    throw new Error("unreachable: an object is a slope or a lift");
  }
};

/**
 * The difficulty and capacity an edit sets: the edited value of the object's kind, null for the other and for an untouched value.
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {EditDraft} draft - the open edit
 * @returns {{difficulty: string | null, capacity: number | null}} the values
 */
const editedValue = (found, draft) => {
  const isUntouched = !draft.isValueEdited;
  if (isUntouched) {
    return { difficulty: null, capacity: null };
  } else if (found.kind === "slope") {
    return { difficulty: draft.value, capacity: null };
  } else if (found.kind === "lift") {
    return { difficulty: null, capacity: Number(draft.value) };
  } else {
    throw new Error("unreachable: an object is a slope or a lift");
  }
};

/**
 * The name an edit sets: the typed one once the user typed in the field, null for an untouched field, so a placeholder shown when the edit opened never replaces the place name the background naming gave meanwhile.
 * @param {EditDraft} draft - the open edit
 * @returns {string | null} the name
 */
const editedName = (draft) => {
  if (draft.isNameEdited) {
    return draft.name.trim();
  } else if (!draft.isNameEdited) {
    return null;
  } else {
    throw new Error("unreachable: the name was typed in or not");
  }
};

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
  const { extra, label } = editField(found, draft);
  const save = () => {
    app.actions.edit({ object_id: draft.id, name: editedName(draft), ...editedValue(found, draft) });
  };
  const apply = button("✔️ Apply", save, busy || !isApplicable(draft));
  name.addEventListener("input", () => {
    draft.name = name.value;
    draft.isNameEdited = true;
    apply.disabled = busy || !isApplicable(draft);
  });
  onEnter(name, apply);
  onEnter(extra, apply);
  // A fresh edit takes the keyboard; a render of a draft already typed in leaves the focus where the user put it.
  if (!draft.isNameEdited && !draft.isValueEdited) {
    queueMicrotask(() => {
      name.focus();
    });
  } else if (draft.isNameEdited || draft.isValueEdited) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return h("div", { class: "edit" }, h("label", {}, "Name", name), h("label", {}, label, extra), apply);
};

/**
 * The edit of an object while one is open, otherwise its name.
 * @param {App} app - the app
 * @param {{kind: "slope", obj: Slope} | {kind: "lift", obj: Lift}} found - the object and its kind
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLElement} the edit or the name line
 */
const nameOrEdit = (app, found, busy) => {
  const { draft } = app;
  if (draft === null) {
    return nameBlock(found.obj);
  } else if (draft.id !== found.obj.id) {
    throw new Error(`the open edit of ${draft.id} shows on ${found.obj.id}`);
  } else if (draft.id === found.obj.id) {
    return editBlock(app, found, draft, busy);
  } else {
    throw new Error("unreachable: the open edit belongs to the object or another");
  }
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
 * Where a slope's difficulty comes from.
 * @param {Slope} slope - the slope
 */
const difficultyBasis = (slope) => {
  const isOther = !slope.class_set;
  if (slope.class_set) {
    return "as mapped or edited";
  } else if (isOther) {
    return "from the terrain";
  } else {
    throw new Error("unreachable: a difficulty is set or not");
  }
};

/**
 * A lift's capacity, with its cabin size for a type with cabins.
 * @param {Lift["stats"]} stats - the lift's statistics
 */
const capacityText = (stats) => {
  if (stats.cabin === null) {
    return `${stats.capacity} p/h`;
  } else if (typeof stats.cabin === "number") {
    return `${stats.capacity} p/h, cabin ${stats.cabin} persons`;
  } else {
    throw new Error("unreachable: a cabin size is a number or none");
  }
};

/**
 * A slope's segment details, collapsed until its title is clicked: one row per segment between consecutive chain nodes, top first, with its figures and its own warnings.
 * @param {Slope} slope - the slope
 * @returns {HTMLDetailsElement} the expander
 */
export const segmentDetails = (slope) =>
  h(
    "details",
    { class: "segments" },
    h("summary", {}, `📋 Segment details (${String(slope.segments.length)})`),
    h(
      "ol",
      {},
      ...segmentRows(slope).map((row) =>
        h("li", {}, row.text, ...row.warnings.map((warning) => h("div", {}, `⚠️ ${warning}`))),
      ),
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
  const width = extremaOf(slope.width);
  const widths = `${Math.round(width.min)}–${Math.round(width.max)} m`;
  const badge = h("span", { class: `badge ${colour}` }, colourLabel(colour));
  return [
    header("⛷️ Slope", badge, app),
    nameOrEdit(app, { kind: "slope", obj: slope }, busy),
    table([
      ["Top / bottom elevation", `${fmtM(stats.top_z)} / ${fmtM(stats.bottom_z)}`],
      ["Length", fmtM(stats.length)],
      ["Drop", fmtM(stats.drop)],
      ["Average gradient", fmtPct(stats.mean_grade)],
      ["Steepest section", `${fmtPct(stats.steep300)} over 300 m`],
      ["Difficulty", difficultyBasis(slope)],
      ["Cross-slope", fmtPct(stats.cross_slope)],
      ["Width", widths],
    ]),
    slopeProfile(slope),
    warningsBlock(slopeWarnings(slope), "warnings", "⚠️"),
    segmentDetails(slope),
    actions(app, slope, busy),
  ];
};

/**
 * The elevation of a station node.
 * @param {Map<string, import("../protocol.mjs").PlanNode>} nodes - the nodes by id
 * @param {string} id - the station node
 */
const stationZ = (nodes, id) => {
  const node = nodes.get(id);
  if (node === undefined) {
    throw new Error(`the state holds no station node ${id}`);
  } else if (typeof node === "object") {
    return node.z;
  } else {
    throw unreachable(node);
  }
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
  const capacity = capacityText(stats);
  const badge = h("span", { class: "badge lift" }, liftLabel(lift.type));
  const warnings = [...liftWarnings(lift), ...objectWarnings(lift)];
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
    liftNotes(lift),
    warningsBlock(warnings, "warnings", "⚠️"),
    actions(app, lift, busy),
  ];
};

/**
 * The number of selected nodes as a line.
 * @param {number} count - the number
 */
const nodeCount = (count) => {
  const isOne = count === 1;
  const isMany = !isOne;
  if (isOne) {
    return "1 node selected";
  } else if (isMany) {
    return `${count} nodes selected`;
  } else {
    throw new Error("unreachable: a count is one or not");
  }
};

/**
 * The prompt of the route planner before its routes: the start first, then the end.
 * @param {App} app - the app
 */
const routePrompt = (app) => {
  const hasStart = app.routeEnds.length > 0;
  const lacksStart = !hasStart;
  if (lacksStart) {
    return "Click a start node.";
  } else if (hasStart) {
    return "Click an end node.";
  } else {
    throw new Error("unreachable: a route has its start or not");
  }
};

/**
 * The lasso tool the panel shows: the tool of the open proposals, otherwise the active mode.
 * @param {App} app - the app
 * @param {number} proposals - the number of open proposals
 * @returns {App["mode"] | App["proposalTool"]} the tool
 */
const lassoTool = (app, proposals) => {
  const isOpen = proposals > 0;
  const isNone = !isOpen;
  if (isOpen) {
    return app.proposalTool;
  } else if (isNone) {
    return app.mode;
  } else {
    throw new Error("unreachable: proposals are open or not");
  }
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
    modeHeader("🔗 Node editor", app),
    hint(
      "Click or tap nodes to select them. Drag a node, or with one node selected click or tap where it should go, to move it. With no node selected, click a slope to add a node on it.",
    ),
    h("p", {}, nodeCount(count)),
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
  } else if (app.detached.length === 0) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return out;
};

/**
 * A ◀ label ▶ row that browses the route criteria or the proposals.
 * @param {string} label - what is shown
 * @param {(step: number) => void} browse - shows the previous (-1) or next (1)
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the row
 */
const browseRow = (label, browse, busy) =>
  h(
    "div",
    { class: "row browse" },
    button(
      "◀",
      () => {
        browse(-1);
      },
      busy,
    ),
    h("span", {}, label),
    button(
      "▶",
      () => {
        browse(1);
      },
      busy,
    ),
  );

/**
 * The difficulty-cap buttons of the route planner.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {HTMLDivElement} the buttons
 */
const capButtons = (app, busy) =>
  h(
    "div",
    { class: "row" },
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
      } else if (cap !== app.routeCap) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      return capButton;
    }),
  );

// The largest value of a colour channel, the alpha of an opaque colour.
const OPAQUE = 255;

/**
 * The colour swatch of a route, matching its line on the map.
 * @param {Route} route - the route
 * @returns {HTMLSpanElement} the swatch
 */
const routeSwatch = (route) => {
  const swatch = h("span", {}, "⬤");
  const [red, green, blue, alpha] = routeRgba(route);
  swatch.style.color = `rgb(${String(red)} ${String(green)} ${String(blue)} / ${String(alpha / OPAQUE)})`;
  return swatch;
};

/**
 * The route planner's content once routes are planned: the cap and criterion buttons and the shown route.
 * @param {App} app - the app
 * @param {NonNullable<App["routes"]>} routes - the planned routes
 * @param {boolean} busy - whether an action is in flight
 * @param {Element[]} out - the content so far, which this extends
 * @returns {Element[]} its content
 */
const plannedRoute = (app, routes, busy, out) => {
  const [, label] = itemAt(ROUTE_CRITERIA, app.routeCriterion);
  const route = shownRoute(app, routes);
  out.push(capButtons(app, busy), browseRow(label, app.actions.routeBrowse, busy));
  if (route === null) {
    out.push(h("p", { class: "info" }, "No route up to this difficulty."));
    return out;
  } else if (typeof route === "object") {
    out.push(
      h("p", { class: "best-for" }, routeSwatch(route), ` ${routeBestFor(route, app.routeCap)}`),
      table([
        ["Lift rides", String(route.n_lifts)],
        ["Distance skied", fmtKm(route.slope_length)],
      ]),
      h(
        "ol",
        { class: "steps" },
        ...route.legs.map((leg) => h("li", {}, routeLegText(leg, present(app.state, "the state")))),
      ),
      hint("Click a new start node to plan another route."),
    );
    return out;
  } else {
    throw unreachable(route);
  }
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
  const out = [modeHeader("🧭 Route planner", app)];
  if (app.routes === null) {
    out.push(hint(routePrompt(app)));
    return out;
  } else if (typeof app.routes === "object") {
    return plannedRoute(app, app.routes, busy, out);
  } else {
    throw unreachable(app.routes);
  }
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
    return h("li", {}, `${colourLabel(colour)} slope, ${fmtM(slope.stats.length)}, ${fmtM(slope.stats.drop)} drop`);
  }),
  ...proposal.lifts.map((lift) =>
    h(
      "li",
      {},
      `${liftLabel(lift.type)}, ${fmtM(lift.stats.length)}, ${fmtM(lift.stats.rise)} rise`,
      warningsBlock(liftWarnings(lift), "warnings", "⚠️"),
      liftNotes(lift),
    ),
  ),
];

/**
 * The warning of a proposal whose lifts skiers also ride down, which Connect builds only where no lift with its own slope fits; none for any other proposal.
 * @param {import("../protocol.mjs").Proposal} proposal - the proposal
 * @returns {string[]} its warning sentences
 */
const ridingDown = (proposal) => {
  const ridden = proposal.ridden_down;
  if (ridden) {
    return [
      "No lift with its own slope fits between these resorts inside the lasso, so skiers ride this one down as well.",
    ];
  } else if (!ridden) {
    return [];
  } else {
    throw new Error("unreachable: a proposal is ridden down or not");
  }
};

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
 * The shown proposal with its browse buttons, lines, warnings and accept and discard buttons.
 * @param {App} app - the app
 * @param {readonly import("../protocol.mjs").Proposal[]} proposals - the open proposals, at least one
 * @param {boolean} busy - whether an action is in flight
 * @param {Element[]} out - the content so far, which this extends
 * @returns {Element[]} its content
 */
const proposalContent = (app, proposals, busy, out) => {
  const proposal = itemAt(proposals, app.proposal);
  out.push(
    browseRow(`Proposal ${app.proposal + 1} of ${proposals.length}`, app.actions.proposalBrowse, busy),
    h("ul", { class: "steps" }, ...proposalItems(proposal)),
    warningsBlock(ridingDown(proposal), "warnings", "⚠️"),
    proposalButtons(app, proposal, busy),
  );
  return out;
};

/**
 * The content of a lasso tool: its prompt while no proposal is open, else the shown proposal.
 * @param {App} app - the app
 * @param {readonly [string, string]} view - the tool's title and prompt
 * @param {readonly import("../protocol.mjs").Proposal[]} proposals - the open proposals
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const lassoContent = (app, [title, prompt], proposals, busy) => {
  /**
   * @type {Element[]}
   */
  const out = [modeHeader(title, app)];
  if (proposals.length === 0) {
    if (!busy) {
      out.push(hint(prompt));
    } else if (busy) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    return out;
  } else if (proposals.length > 0) {
    return proposalContent(app, proposals, busy, out);
  } else {
    throw new Error("unreachable: a lasso tool has open proposals or none");
  }
};

/**
 * The lasso tools and their proposals.
 * @param {App} app - the app
 * @param {boolean} busy - whether an action is in flight
 * @returns {Element[]} its content
 */
const extendView = (app, busy) => {
  const { proposals } = present(app.state, "the state");
  const tool = lassoTool(app, proposals.length);
  if (tool !== "connect" && tool !== "extend") {
    throw new Error(`the lasso panel shows for the mode ${String(tool)}`);
  } else if (tool === "connect" || tool === "extend") {
    return lassoContent(app, LASSO_VIEW[tool], proposals, busy);
  } else {
    throw unreachable(tool);
  }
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
  } else if (app.mode === "route") {
    return routeView(app, busy);
  } else if (app.mode === "extend" || app.mode === "connect" || present(app.state, "the state").proposals.length > 0) {
    return extendView(app, busy);
  } else if (app.mode === "slope" || app.mode === "lift") {
    return [hint(MODE_HINTS[app.mode])];
  } else if (app.mode !== "slope" && app.mode !== "lift") {
    return [];
  } else {
    throw new Error("unreachable: a mode has its content or none");
  }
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
  } else if (app.message === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  out.push(...modeContent(app, busy));
  if (app.selectedId !== null) {
    const found = present(findObject(present(app.state, "the state"), app.selectedId), "the selected object");
    if (found.kind === "slope") {
      out.push(...slopeView(app, found.obj, busy));
    } else if (found.kind === "lift") {
      out.push(...liftView(app, found.obj, busy));
    } else {
      throw new Error("unreachable: an object is a slope or a lift");
    }
  } else if (app.selectedId === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return out;
};
