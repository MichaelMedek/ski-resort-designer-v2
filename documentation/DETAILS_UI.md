# 🎮 User Guide: Ski Resort Designer v2

Design ski resorts on real Alpine terrain with an interactive 3D map.

![Full resort overview](images/00-hero.png)

> **How it works under the hood:** the mathematics behind routing, difficulty, pylons, connectivity, capacity and auto-extension is in [ALGORITHM.md](ALGORITHM.md).

---

## Quick start

1. **Search** a resort in 🔍 and click it, or press **Enter**. Its lifts and slopes load onto the 3D terrain.
2. Click **⛷️ Slope**, then **click two or more points** along your preferred line. **Double-click** the last one. The slope appears with its difficulty colour.
3. Click a **lift button** (🎿 💺 🚡 🚠 🚞), then click its two stations in either order. The lift appears with pylons and cable, or as a straight track for a funicular.
4. **Click** any slope or lift to see its statistics in the right panel.

---

## Loading screen

![Loading screen](images/01-loading.png)

The first visit downloads the planner (Python with numpy and scipy, about 30 MB, cached afterwards); each resort you choose then loads its data and its terrain window.
The loading card shows each step with a progress bar driven by real progress: runtime → numpy/scipy → planner ready while the app starts, and resort data → nearby lifts and runs → terrain by the bytes actually downloaded (each file holds an equal share of its step, and a file the server sends compressed fills its share once it is complete), then the planner's own steps, while a resort or a design loads; the bar only ever moves forward.

- A cold start takes about 10 seconds; a cached start takes a few seconds.
- A failed download is retried automatically; if a download makes no progress for 25 seconds, the card says so.
- A session reads the published resort data and terrain at the revision that was current when it started, so a data release during your session reaches you with the next reload.
- If a download still fails after its retries, the app shows the [crash screen](#when-something-goes-wrong).

---

## Interface overview

![Interface overview](images/02-interface.png)

| Area | Purpose |
|---|---|
| **Sidebar (left)** | Search, build-mode buttons, Undo, Reset view, resort data, resort summary |
| **Map (centre)** | 3D terrain with slopes, lifts, nodes and proposals |
| **Panel (right)** | The selected object's statistics, profile, warnings and actions |

The look is light floating panels over a full-screen map, pill-shaped buttons and a calm green accent.

### Map elements

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Coloured ribbons: 🟢 green, 🔵 blue, 🔴 red, ⚫ black | Ribbon width is the slope's real computed width |
| **Lifts** | Purple 3D cable with pylons and station markers | The cable hangs in a true catenary between pylons |
| **Nodes** | White circles; purple for lift stations | Junctions where slopes and lifts meet |
| **Walk connections** | Thin lines: green where walkable both ways, blue where downhill only | Walking or skating links between stations and slopes: short ones over level ground, longer ones only where the ground is as gentle as the easiest slopes, like a village street, and between two stations of one station complex like its stairs; never across a ridge or a hollow, however narrow, never steeply uphill, and walking on from one link to the next never climbs a slope either |
| **Proposals** | Dashed lines | Auto-extension suggestions you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

---

## Choosing a resort

![Searching a resort](images/03-search.png)

Type a resort name into 🔍 at the top of the sidebar and choose a match: **click** it, or press **Enter** for the highlighted one.

- The map flies to the resort and loads exactly that resort from alpinfans: every operating lift except children's lifts (rope tows and moving carpets) and railways, and every operating, confirmed downhill piste graded novice, easy, intermediate, advanced or expert that alpinfans lists for it, plus the nearby lifts and slopes that alpinfans assigns to no ski area. Another resort, even a bordering or overlapping one, loads only when you search and choose it too. A lift or slope that two chosen resorts share is loaded once.
- Search again to add more resorts; you can load as many as you like and connect them yourself with slopes and lifts, or let 🤝 Connect join them.
- The terrain window is loaded around them. When you work beyond its edge, a larger window is fetched automatically. Beyond the terrain window, and wherever the terrain data has a gap inside it, the base map lies flat as a plain map, so you can still pan and draw a lasso there; terrain is drawn only where the data holds heights, and the narrow strip where the terrain would drop to the flat map shows nothing, so no invented wall appears.
- Everything loaded is fully editable: real objects behave exactly like the ones you draw.
- Real slopes keep their mapped difficulty and real lifts their published capacity. A real lift without a published capacity has its capacity estimated from its carriers, with the persons per chair or cabin it is mapped with where the map gives them, and otherwise exactly like the ones you draw. Once you move a node of a slope or lift, or change a lift's type, its difficulty or capacity is worked out again from its new geometry and type, as for a lift you draw.

The search knows every ski area in the Alps covered by the terrain (4.5–17° E, 42.75–48.5° N) that has a lift or a downhill slope; entries with neither, such as nordic-only areas, are not listed.

---

## Resort summary

The sidebar's **📊 Resort summary** gives a whole-resort overview:

- **Counts:** slopes and lifts, plus two connectivity badges (disconnected, one-way).
- **Elevation range** across all nodes.
- **Slopes:** total length and drop, km per difficulty, greatest descent.
- **Lifts:** total length and rise, count per lift type.

---

## Building slopes

### Step 1: Sketch the line

![Sketching a slope](images/04-slope-sketch.png)

1. Click **⛷️ Slope** in the sidebar.
2. Click two or more points **along the line you want to ski**. The number of points never changes how the slope is built, and a sketch drawn bottom-up is turned around automatically.
3. **Double-click** the last point to finish the sketch.

The sketch is a **guide, not a rail**. The planner routes a realistic descending run that stays near your points, holds a skiable grade, avoids heavy cross-slope and never climbs.

### Step 2: The difficulty is discovered, not chosen

![Finished slope](images/05-slope-finished.png)

You do not pick a colour while drawing. The planner tries every difficulty and keeps the **one whose run follows your sketch most closely**; on a tie, the easier one wins. The colour you see is then measured from the terrain the run actually crosses. You can set a different difficulty afterwards with ✏️ Edit.

If no difficulty can produce a slope near your sketch, no slope is created and the right panel names the least steep 300 m section the planner found, for example "the least steep 300 m section found is 30.4 %, cap 20.0 %".
A sketch too long to route in the browser is refused, and the panel asks for a shorter one.
No slope is ever built steeper over 300 m than the expert limit, because such a slope is no safe piste: an edit that would leave one (for example a drag of a steep mapped run) is refused, and the right panel names its steepness and the limit.
A mapped run keeps its mapped line and difficulty however steep it is, until an edit changes its line.

| Colour | Meaning |
|---|---|
| 🟢 Green | Beginner |
| 🔵 Blue | Easy |
| 🔴 Red | Intermediate |
| ⚫ Black | Advanced and expert |

The class boundaries are learned from the runs of the real Alpine learning resorts and are consistent with the Austrian, German and Swiss piste norms (see [ALGORITHM.md](ALGORITHM.md)).
To get a harder slope, sketch it down steeper ground; to get an easier one, sketch a traverse across the slope.

### Step 3: Width follows the terrain

Each slope's width is computed, not drawn: it is as wide as the terrain allows with small earthworks, up to the widest its difficulty allows, and narrower where the cross-slope is steep.
Traffic never makes a slope wider than its terrain allows.

### Connecting to the network

Start or end your sketch on (or near) a **node** and the slope joins it; endpoints within 30 m snap to existing nodes.
A sketch whose two ends snap to the same node would be a loop, so the panel refuses it; a slope always ends somewhere other than where it starts.
Wherever an end snaps, the slope on its final ends is checked again exactly like the routed one: it still runs downhill and keeps its steepest section within its difficulty, or the panel refuses the sketch.

---

## Viewing slope details

![Slope details panel](images/06-slope-details.png)

Click any slope to open the right panel:

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** | Horizontal distance |
| **Drop** | Vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest 300 m window, which sets the difficulty |
| **Difficulty** | As mapped or edited, or from the terrain |
| **Cross-slope** | Typical sideways tilt the piste must be graded against |
| **Width** | Computed width, as wide as the terrain allows up to the widest its difficulty allows |

Below the metrics, a **profile** shows elevation along the slope, coloured by local steepness.

**⚠️ Warnings** appear on the object itself, never as pop-ups:

- Where two slopes cross, skiers can switch from one to the other there, both ways; slopes lie on the ground. A slope that ends or starts beside another slope joins it there. Lifts cross above slopes and other lifts without a connection.
- **Disconnected from the core area:** you cannot reach this slope from a resort network (any connected network with at least 5 lifts, so every loaded resort has its own), or cannot get back from it.
- **One-way trip:** after skiing it, no combination of slopes and lifts brings you back to ski it again.

The connectivity warnings stay silent until the resort has a core network of at least 5 connected lifts.

### Actions

- **✏️ Edit:** set its name, and its difficulty (a slope) or its capacity in persons per hour (a lift); **✔️ Apply** or Enter keeps the changes, and Apply is offered while the name is not empty. What you type stays in the fields until you apply it or close the panel. A difficulty or capacity you choose is set even when it equals the value the planner worked out, and one you leave untouched stays worked out by the planner. A set difficulty or capacity holds until you move one of its nodes, and a set capacity also until you change the lift's type; the panel shows whether a value is mapped or edited, or worked out by the planner. A capacity is a positive number of persons per hour.
- **🗑️ Delete:** remove it after you confirm (undoable).
- **✖️ Close:** back to the map.

### Names

Real slopes and lifts keep their alpinfans names.
Every slope and lift you draw or accept, and every real one the map leaves unnamed, is named after the real place nearest to it, the way real resorts write most names: a lift after the place nearest its top station, a slope after the place nearest its start, for example **Col de Valvacin** or **Nockalm**.
The places come from the names of the loaded slopes and lifts (a lift named "Nockalmbahn" puts the place Nockalm at its top station) and from the resort names of the search, so even on a blank map the nearest resort names what you build.
When the design already has a slope (or a lift) of that name, the new one is numbered, for example **Nockalm 1**.
An object keeps the name it got when it was created, through drags, type changes, saving and loading, and you can change it with ✏️ Edit at any time.

---

## Building lifts

### Step 1: Pick the lift type

![Lift type buttons](images/07-lift-types.png)

The lift type is the choice you make when you place a lift:

| Button | Type | Typical use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas; pylons every 30–100 m |
| 💺 | **Chairlift** | The standard mountain lift; pylons every 50–200 m |
| 🚡 | **Gondola** | Long or exposed lines; pylons every 75–300 m; runs both ways |
| 🚠 | **Aerial tram** | Very long spans over rough terrain; few, tall pylons; runs both ways |
| 🚞 | **Funicular** | A straight track between its stations, on or through the terrain (often in a tunnel); no pylons, no cable; runs both ways |

### Step 2: Click both stations

![Placing a lift](images/08-lift-place.png)

Click one station, then the other. **The order does not matter**: the lower one becomes the bottom station automatically.
Clicking on or near an existing node reuses it.
A lift must be at least three times its type's minimum pylon spacing long (90 m surface lift, 150 m chairlift, 225 m gondola, 300 m aerial tram and funicular); a shorter lift, or one for which no pylon layout exists at all, is not built, and the right panel says why.

The lift is built immediately:

- **Pylons** are placed where the terrain needs them, respecting clearance and spacing for the type.
- The **cable** hangs as a real catenary between pylons.
- **Capacity** is estimated from the lift's carriers, never from the slopes it serves: a chairlift or gondola carries the persons per chair or cabin typical of its type at the interval between carriers real lifts of the type keep, an aerial tram one typical cabin per ride and stop, and a surface lift or funicular the typical capacity of its type; you can set your own with ✏️ Edit.

### Changing the lift type

While a lift is selected, click another type button. Pylons, cable and capacity are rebuilt; the name is kept.

---

## Viewing lift details

![Lift details panel](images/09-lift-details.png)

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal length / inclined length** | Ground distance and cable distance |
| **Vertical rise** | Elevation gain |
| **Inclination** | Average steepness of the line |
| **Pylons** | Number of towers |
| **Ride time** | At the type's typical speed |
| **Capacity** | Persons per hour uphill (and cabin size for aerial trams), and what it rests on: as published or edited, estimated from its carriers, or the typical capacity of its type |

A **profile** shows terrain, cable and pylons side by side.

**ℹ️ Notes** compare the lift with real lifts of its type, for example "longer than 90 % of real chairlifts: fine, just large". They are information, not problems.
**⚠️ Warnings** appear only for values outside 98 % of real lifts of the type, when no pylon layout meets the type's full clearance and spacing (a real lift for which no layout exists at all is drawn between its stations without pylons), and for the two connectivity warnings described for slopes.

Actions are the same as for slopes: ✏️ Edit, 🗑️ Delete, ✖️ Close.

---

## 🤝 Connecting resorts

1. Click **🤝 Connect**.
2. **Click around the resorts to connect and the terrain between them**; **double-click** closes the lasso.
3. The planner searches the lasso for the shortest chain of lifts that joins every resort the lasso holds at least one station or slope end of. A progress bar shows how far it has got.

Each pair of resorts joined is one proposal, so a lasso over three resorts gives two; they are browsed, accepted and discarded exactly like extensions below, each on its own. The connection is guaranteed to:

- **join the resorts by slopes:** every new lift comes with its own slope from its top straight back down to its bottom, so you ski down and ride lifts up between the resorts both ways without ever riding a lift down, across as many valleys and ridges as lie between them;
- use **few lifts:** of the chains the planner finds inside the lasso it builds the one with the fewest lifts, and of those the one with the most vertical;
- use **real ropeway types only**: chairlifts and gondolas wherever one of them can serve the line within the range of real lifts of its type, an aerial tram only where neither can, each with the capacity of a typical lift of its type; funiculars, carpets and surface lifts come only from the map data or your own drawing;
- **stay strictly inside your lasso:** every station, slope and lift line.

Only the resorts with a station or slope end inside the lasso are joined; a part of a resort beyond the lasso is left as it is. If the lasso holds stations or slope ends of fewer than two resorts, the panel says so; if no such chain fits inside it, the panel asks you to draw it wider; a lasso too large to plan in the browser is refused, and the panel asks for a smaller one.
A lasso with a point where the terrain data holds no height is refused, and the panel says so.

---

## 🪄 Extending the resort automatically

![Drawing the extension lasso](images/10-extend-lasso.png)

1. Click **🪄 Extend**.
2. **Click around the terrain** you want to open up; **double-click** closes the lasso.
3. The planner searches the area for good slopes and the lifts that serve them. A progress bar shows how far it has got, stage by stage; meanwhile you can pan, zoom and rotate the map, and every other action waits until the proposals are there.

![Extension proposals](images/11-extend-proposals.png)

Proposals appear as **dashed** slopes and lifts, best first, and the planner proposes every valid system it finds in the area. Browse them with **◀ ▶** in the right panel.
If nothing in the area passes the checks below, or the lasso touches no resort, the panel says **No valid extension in this area**; the terrain may already be served, or be too flat or too steep.
A lasso too large to plan in the browser is refused at once, and the panel asks for a smaller one; a lasso with a point where the terrain data holds no height is refused too, and the panel says so.

- **✅ Accept** turns the current proposal into normal, editable slopes and lifts.
- **✅ Accept all** takes every proposal.
- **✖️ Discard** drops the current proposal, and any proposal built on it.
- **🗑️ Discard all** drops every proposal after you confirm.

Every proposal is guaranteed to:

- **give every lift its own slope** from its top straight back down to its bottom, and lift lines that climb like real lifts: no top behind a summit, no line dipping into a valley on the way up, and no lift running close beside another, in either direction, closer than real lifts ever do;
- **stay strictly inside your lasso:** every station, slope and lift line, never on or touching the lasso line itself;
- **keep the resort connected:** you can reach everything by lift up and ski down, and come back; the extension grows every resort the lasso touches, not only the biggest, never cuts a connection inside a resort, and never joins two resorts, neither by a shared station, nor by crossing slopes, nor by a walk between them, which is left to 🤝 Connect;
- use **real lift types only**: chairlifts and gondolas wherever one of them can serve the line within the range of real lifts of its type, an aerial tram only where neither can, each with the capacity of a typical lift of its type, never carpets or surface lifts;
- use **blue, red and black** slopes whose difficulty comes from the terrain.

Capacity never decides which proposals appear: every proposed lift carries the capacity of a typical lift of its type.

Proposals can build on each other. A proposal depends on an earlier one when it uses one of that proposal's stations, or when it can only reach the resort through that proposal's slopes and lifts; how close another proposal's slope runs never makes it depend on that proposal. A proposal that depends on an earlier one can only be accepted after it, so its **Accept** button stays disabled until then.
Proposals stay until you accept or discard them, draw a new lasso that yields proposals, or change the design in any other way; a lasso the panel refuses keeps the open proposals as they are, and a whole accepted extension is one ↩️ Undo step.

---

## 🔗 Editing nodes

![Node editor](images/12-node-editor.png)

Click **🔗 Node editor** to show every node.

### Drag a node

Drag any station or junction with the left mouse button (the right button still rotates the map); a drag released outside the map, or interrupted when the window loses focus, ends without moving anything. **Every lift ending there is rebuilt, and every slope ending there or linked to it by a short walk connection is re-routed** using its previous line as the sketch, so a moved slope is as realistic as a freshly drawn one.
A lift whose station is merely linked by a walk connection stays where it is, and so does a slope linked only by a longer walk.
A slope that can no longer run downhill to the new position stays exactly as it was and detaches from the node, so you can reconnect it, for example with a lift. Dragging never crashes the app.
Drop a node within 30 m of another node, such as a slope end or a lift station, and it snaps onto it: the two become one node, so what you dragged connects there.

### Merge nodes into one

Click several nodes to select them, then **🔗 Merge**. They collapse to their median position and everything attached is reconnected: every lift there is rebuilt, and every slope there is re-routed to the new position exactly like a dragged one. If a slope cannot run downhill to the new position, the panel refuses the merge and nothing changes. Nodes more than 500 m apart cannot be merged. Two nodes of the same path with other nodes between them cannot be merged, since that would turn the path into a loop. A lift's two stations cannot be merged into one node.

### Delete a node

Deleting asks you to confirm first, and so does cutting a connection.

Select nodes and click **🗑️ Delete node(s)**.

- An **interior node** of a slope disappears and its two parts fuse.
- An **end node** of a multi-part slope trims that end.
- Lift stations, junctions shared with another path, and the only segment of a path cannot be deleted this way: delete the lift or path itself.

### Cut a connection

Select **two neighbouring nodes** and click **✂️ Cut**. The segment between them is removed: inside a slope it splits the slope into two, at an end it trims that end, and a slope of that one segment is deleted.

### Add a node on a slope

Click anywhere on a slope to drop a new node there, for example to branch a new slope or a lift off it later. A new node needs more than 30 m along the slope to every existing node on it; closer, the panel says so.

---

## 🧭 Route planner

![Route planner](images/13-route-planner.png)

1. Click **🧭 Route planner**.
2. Click a **start node**, then an **end node**; the end must be another node than the start, or the panel says so.
3. The best routes appear for each **maximum difficulty** (🟢 🔵 🔴 ⚫), under two criteria:

| Criterion | Picks the route with |
|---|---|
| **Fewest lifts** | the fewest lift rides, and among those the least distance skied and walked |
| **Shortest slope** | the least distance skied and walked, never by riding a lift down where it could ski instead, and among equally short routes the gentlest descent |

The difficulty selector means "use only slopes up to this colour". So "shortest, max red" really is the shortest route over green, blue and red slopes.
Browse routes with **◀ ▶**; the map shows the selected route in 3D. The steps list every slope, lift and walk connection in order; a gondola, aerial tram or funicular ridden downhill shows as **(down)** and counts as a lift ride, separately from a ride up the same lift, and a walk between stations and slopes shows as **🚶 Walk** and is drawn on the route as a straight leg from where you set off to where you arrive, so a route that is only a walk still shows its whole way.
When no difficulty has a route, the panel says why: the two nodes lie in networks that nothing joins, or the end can only be reached the other way, for example uphill where no lift goes.

---

## Sidebar controls

### Build modes

| Button | Mode |
|---|---|
| ⛷️ **Slope** | Sketch a new slope |
| 🎿 💺 🚡 🚠 🚞 | Place a lift of that type, or change the selected lift's type |
| 🔗 **Node editor** | Drag, merge, delete, cut and insert nodes |
| 🧭 **Route planner** | Find routes between two nodes |
| 🤝 **Connect** | Draw a lasso over resorts and get the lifts and slopes that join them |
| 🪄 **Extend** | Draw a lasso and get proposals |

The active mode is highlighted; clicking it again leaves the mode. The build modes also work on a map with no resort loaded: the terrain under the clicked points loads when it is first needed.

### Always available

| Control | Action |
|---|---|
| 🔍 **Search** | Type a resort name and press Enter |
| ↩️ **Undo** | Reverse the last change, including a whole accepted extension |
| 📷 **Reset view** | Return the camera to the resort overview |

### 💾 Resort data

| Control | Action |
|---|---|
| 💾 **Save** | Download your design as a JSON file (the resorts it builds on, full 3D geometry, slope sketches, lift types, every name and set difficulty or capacity, a real lift's published persons per carrier, and for every real slope and lift, kept or deleted, the line it was loaded with) |
| 📂 **Load** | Open a saved design; the resorts it was built on are reloaded and real objects, kept and deleted, are matched one to one by the whole line they were loaded with, so a close parallel slope or lift never takes another one's place and an edited slope or lift keeps its own identity even after the data was rebuilt |

There is no autosave and no shareable link: save your design before you close the page.

---

## When something goes wrong

![Crash screen](images/14-crash.png)

The app never silently repairs or guesses.
When the planner cannot do what you asked, for example no realistic slope can follow your sketch, nothing changes and the right panel says why.
Only if the data is inconsistent, a download fails for good, a loaded design file does not match the format, or the app itself has an internal error does it stop with a **full-screen message** that says what failed, and a **Reload** button.
Gaps in the real map data, such as a mapped slope that no lift serves, are not errors: they show as the object warnings.
Your last saved file is untouched. Because the planner runs in the background, the map never freezes while it works.

---

## Mouse and keyboard reference

| Action | Input |
|---|---|
| Pan | Drag |
| Rotate / tilt | Right-drag |
| Zoom | Mouse wheel |
| Sketch a slope | Clicks in ⛷️ mode, double-click finishes |
| Place a lift | Two clicks in a lift mode |
| Draw a lasso | Clicks in 🤝 or 🪄 mode, double-click closes |
| Select an object | Click it |
| Move a node | Drag it in 🔗 mode |
| Undo | ↩️ button |

---

## Tips for good designs

- **Slopes:** sketch along the terrain you would ski; a slope sketched straight down a steep face comes out black, a traverse comes out blue.
- **Lifts:** put the top station where a few slopes can start; a lift whose top serves no slope is a one-way trip.
- **Network:** give every area a way back to the core, and let 🪄 Extend find the hard combinations for you.
