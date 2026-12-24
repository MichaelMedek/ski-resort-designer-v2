# 🎮 User Guide: Ski Resort Designer v2

Design ski resorts on real Alpine terrain with an interactive 3D map.
The mathematics behind every tool is in [ALGORITHM.md](ALGORITHM.md), and the quick start in the [README](../README.md).

![Ischgl extended into the Fimbatal by 🪄 Extend](images/extend-fimbatal.jpg)

*Ischgl extended over the Fimbatal by 🪄 Extend.*

## Loading

![Loading screen](images/loading.png)

*The loading card with its steps under one progress bar.*

Each visit downloads the planner once, and each resort you choose then loads its data and its terrain; the app stores nothing on your device, and the Save file holds only your design.
The progress bar follows real progress (downloaded bytes, then the planner's steps) and only ever moves forward.
A failed download is retried automatically, the card says so when a download stops making progress, and a download that still fails shows the [crash screen](#when-something-goes-wrong).
A session reads the data published when it started, so a release reaches you with the next reload.

## Interface

![Interface overview](images/interface.jpg)

*A loaded resort with the sidebar on the left, the 3D terrain in the centre and a selected slope in the right panel.*

| Area | Purpose |
|---|---|
| **Sidebar (left)** | Search, build modes, Undo, resort data and resort summary; ▴ beside the title hides everything but the title and ▾ shows it again |
| **Map (centre)** | 3D terrain with slopes, lifts, nodes and proposals |
| **Panel (right)** | The selected object's statistics, profile, warnings and actions; on a phone it sits at the bottom of the screen |

While the design is empty, a welcome card on the map names the first steps.

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Ribbons: 🔵 blue, 🔴 red, ⚫ black | The ribbon is as wide as the slope's computed width |
| **Lifts** | Purple 3D cable with pylons and station markers | The cable hangs as a true catenary between pylons |
| **Nodes** | White circles; purple for lift stations | Junctions where slopes and lifts meet |
| **Walk connections** | Thin lines: dark green both ways, blue downhill only | Walking or skating links at lift stations only, between a station and a node around it or another station of the same complex; never between two slopes, never across a ridge or a hollow and never steeply uphill |
| **Proposals** | Dashed lines | Suggestions of 🤝 Connect and 🪄 Extend you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

## Choosing a resort

![Searching a resort](images/search.png)

*A search for Ischgl with its one match highlighted.*

Type a resort name into 🔍 and choose a match: **click** it, or press **Enter** for the highlighted one.
The search lists every named ski area in the Alps that has an operating lift or a confirmed downhill piste.

- The map flies to the resort and loads exactly that resort: its operating lifts (never children's lifts, material ropeways or railways) and its operating, confirmed downhill pistes, a novice piste shown blue and an expert piste black. A lift or slope that belongs to no ski area comes along only where it continues the resort's own network. A neighbouring resort loads only when you choose it too, and an object two chosen resorts share loads once.
- Search again to add more resorts, and connect them yourself or with 🤝 Connect.
- The terrain loads around the resorts, as separate patches where resorts lie far apart. The map shows only loaded terrain, with OpenTopoMap tiles draped over it, and nothing outside it.
- **More terrain:** an edge of the loaded terrain lights up green under the mouse; click it to load the next stretch beyond it, while the design is worked out again on the larger terrain. An edge at the end of the data does not light up. This is the only way to add terrain: a sketch, lift or lasso beyond the loaded terrain is refused.
- Real objects are as editable as the ones you draw; real slopes keep their mapped difficulty and real lifts their published capacity, as ✏️ Edit describes.

![The lit south edge of Ischgl's terrain](images/terrain-edge.jpg)

*The lit south edge of the terrain loaded with Ischgl, which a click extends to the south.*

## Resort summary

The sidebar's **📊 Resort summary** shows one connected resort at a time: a network in which you ride a lift up and ski back to it.
Two loaded resorts are two entries until slopes and lifts join them into one.

![The resort summary with its picker open](images/summary.png)

*Two loaded resorts, not yet joined, in the open picker above the figures of the larger one.*

- **Resort picker:** the pill at the top names the shown resort; click it for the list of every connected resort, largest first, each with its unconnected share, and click one to show it. A resort that joins several loaded resorts is named after all of them ("Serfaus Fiss Ladis + See"). The largest is shown until you choose another.
- **Figures:** counts of slopes and lifts, the elevation range, slope length and drop with the km per difficulty, and lift length and rise with the count per type.
- **Unconnected:** the slopes and lifts nearest this resort that lie outside every connected resort, as **Disconnected** (no way from a resort reaches them) and **Dead ends** (reached, but they lead back into none), each list collapsed until you click its title. The figures of all resorts add up to the whole design.

While the design holds no lift circuit, the summary shows the whole design without a picker.

## Building slopes

![Sketching a slope](images/slope-sketch.jpg)

*A sketch of points down an open flank, finished by a double-click.*

1. Click **⛷️ Slope**.
2. Click two or more points **along the line you want to ski**; a sketch drawn bottom-up is turned around.
3. **Double-click** the last point.

The sketch is a **guide, not a rail**: the planner routes a realistic descending run near your points that holds a skiable grade and avoids heavy cross-slope and earthwork.

![Finished slope](images/slope-finished.jpg)

*The finished slope, coloured by its terrain, named after a nearby place and carrying its warnings.*

**The difficulty is discovered, not chosen.** The planner tries blue, red and black and keeps the run that follows your sketch most closely, the easier one on a tie; its colour is then measured from the terrain it crosses, and ✏️ Edit sets another.
The class boundaries are learned from real Alpine runs and compared with the Austrian, German and Swiss piste norms.
If no difficulty fits, nothing is built and the panel names the least steep 300 m section found and the cap it exceeds; a sketch too long to route is refused too.
Nothing steeper than the black limit is ever built: an edit that makes a slope steeper than both the black limit and what it was is refused, while a mapped run keeps its mapped line however steep.

**Width follows the terrain:** a slope is as wide as small earthworks allow, between the narrowest and the widest piste of its difficulty.

**Snapping:** a sketch end, a lift station or a dropped node close to an existing node becomes that node, and one close to a slope's line lands on that slope at a new node; real slope ends and lift stations that close are one node when a resort loads.
A sketch whose two ends snap to the same node is refused, and so is one whose final line no longer descends within its difficulty.

## Slope details

![Slope details panel](images/slope-details.jpg)

*A real black slope's panel with its metrics and steepness profile.*

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** / **Drop** | Horizontal distance and vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest 300 m window, which sets the difficulty |
| **Difficulty** | As mapped or edited, or from the terrain |
| **Cross-slope** | Typical sideways tilt the piste is graded against |
| **Width** | Computed width |

A **profile** shows elevation coloured by steepness, and **📋 Segment details** lists each segment between the slope's nodes with its own measures, colour and warnings.

Crossing slopes connect both ways where they cross; lifts cross above everything without a connection.
**⚠️ Warnings** appear on the object itself, once the design has a lift you can ski back to:

- **Disconnected from the core area:** no resort network reaches it.
- **One-way trip:** a resort reaches it, but no way leads back into one.
- **Needs pushing: N m:** a skier who brakes to a usual cruising speed would stop on its flat or climbing stretches; N is the height the pushing makes up for. Only a sketched or edited slope carries it.
- **🚜 Heavy earthwork: up to X m vertical side cut over N m:** across a steep sidehill even its narrowest piste needs an unrealistically deep cut; X is the deepest cut and N the length affected. A sketched, edited or, over a short stretch, proposed slope can carry it; your sketch is built however much earthwork it needs.

| | |
|---|---|
| ![A slope that needs pushing](images/slope-needs-pushing.jpg) | ![A slope that needs heavy earthwork](images/slope-earthwork.jpg) |
| *A slope along a nearly level valley floor that needs pushing.* | *A slope across a steep sidehill that needs heavy earthwork.* |

### Actions

- **✏️ Edit:** set the name, and a slope's difficulty or a lift's capacity in persons per hour; **✔️ Apply** or Enter keeps the changes. A value you set stays set; a field you leave untouched stays worked out by the planner, and the panel shows which is which. A set or mapped difficulty holds through a node drag while the slope stays within that difficulty's steepness limit or gets no steeper; a set or published capacity holds until a station moves or the type changes. A capacity must be a whole positive number, or it is refused with its reason while the name is saved.
- **🗑️ Delete:** remove it after you confirm.
- **✖️ Close:** back to the map.

### Names

Real slopes and lifts keep their alpinfans names.
Every other slope and lift is named after the nearest real OpenStreetMap place (a lift after its top station, a slope after its start or end) and the noun Lift or Run, for example **Furgler Lift** or **Piz Tasna Run**, so a type or difficulty change never contradicts it.
No two generated names share a place, even inside a longer word, and none repeats a real name in its place.
An accepted proposal first shows a placeholder such as **New funny bear Lift**, which the planner replaces with its place name a moment later, and again after a load; a name you set with ✏️ Edit is never overwritten.
Where every place is taken, the placeholder stays until a place becomes free.

## Building lifts

![Lift type buttons](images/lift-types.png)

*The five lift type buttons below ⛷️ Slope.*

| Button | Type | Use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas |
| 💺 | **Chairlift** | The standard mountain lift |
| 🚡 | **Gondola** | Long or exposed lines; runs both ways |
| 🚠 | **Aerial tram** | Very long spans over rough terrain with few, tall pylons; runs both ways |
| 🚞 | **Funicular** | A straight track on or through the terrain, without pylons or cable; runs both ways |

![Placing a lift](images/lift-place.jpg)

*A chairlift being placed, its first station clicked at the bottom of a slope.*

Choose a type and click both stations in any order; the lower one becomes the bottom station, and the snap rule of building slopes applies.
A lift shorter than three of its type's minimum pylon spacings, or one with no valid pylon layout, is not built, and the panel says why.
The planner places the **pylons** where the terrain needs them, hangs the **cable** as a catenary and estimates the **capacity** from the carriers typical of the type, rounded to the nearest hundred persons per hour.
While a lift is selected, another type button changes its type and rebuilds pylons, cable and capacity, keeping the name.

## Lift details

![Lift details panel](images/lift-details.jpg)

*A new chairlift's panel with its metrics and its profile of terrain, cable and pylons.*

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal / inclined length** | Ground distance and cable distance |
| **Vertical rise** / **Inclination** | Elevation gain and average steepness |
| **Pylons** | Number of towers |
| **Ride time** | At the typical speed of its type |
| **Capacity** | Persons per hour (and cabin size for aerial trams), as published or edited, or estimated |

A **profile** shows terrain, cable and pylons.
**ℹ️ Notes** compare the lift with real lifts of its type and are information only.
**⚠️ Warnings** mark values outside nearly all real lifts of the type, a pylon layout that misses the type's clearance or spacing, and the two connectivity warnings of slopes.
The actions are those of slopes.

## 🤝 Connecting resorts

1. Click **🤝 Connect**.
2. **Click around the resorts and the terrain between them**; **double-click** closes the lasso.
3. A progress bar runs, and the proposals are there within 15 s.

Every resort with a station or slope end inside the lasso is joined, one proposal per pair, browsed and accepted like extensions below. A connection:

- **is skied both ways:** every new lift has its own slope back to its bottom, and further slopes carry you where no lift is needed, so you cross between the resorts both ways without riding a lift down; no proposed slope needs pushing;
- **uses the fewest lifts:** among those, it prefers a crossing on blue and red (black only as an extra slope), then the fewest stations left above where their slopes part, then the fewest tops on a rocky crest, then the least to build;
- **uses real ropeways:** a chairlift or a gondola, and an aerial tram only where neither fits, each at a typical capacity;
- **stays strictly inside the lasso**;
- **tops out where the slopes part:** a new top stands where its slopes split, and a new bottom where its slopes meet, so no lift climbs higher than the join needs;
- **shares stations** with a lift station close by;
- **opens varied slopes:** a blue or red slope down every other side of each new top where the terrain allows one.

Only where no chain of lifts with their own slopes fits inside the lasso, as where rock walls leave no slope, does the planner join the resorts by gondolas or aerial trams you also ride down, marked ⚠️ in the right panel.
The panel says so when the lasso holds fewer than two resorts or needs to be drawn wider.
In 🤝 Connect and 🪄 Extend alike, a lasso too large to plan, or with a point where the terrain holds no height, is refused.

### Examples

Each lasso is a box around a top station of each resort; the first picture shows the proposal, the second the design after ✅ Accept all.

![Ischgl and Scuol: the proposal](images/connect-ischgl-scuol-proposals.jpg)

![Ischgl and Scuol joined](images/connect-ischgl-scuol.jpg)

*Ischgl and Scuol joined by gondolas, each with its own slope.*

![Ski Arlberg and Kappl: the proposal](images/connect-arlberg-kappl-proposals.jpg)

![Ski Arlberg and Kappl joined](images/connect-arlberg-kappl.jpg)

*Ski Arlberg and Kappl joined over the Rossfallscharte saddle.*

![See and Serfaus Fiss Ladis: the proposal](images/connect-see-serfaus-proposals.jpg)

![See and Serfaus Fiss Ladis joined](images/connect-see-serfaus.jpg)

*See and Serfaus Fiss Ladis joined by a gondola and a blue run below the Furgler.*

![The Zugspitze and Ehrwald: the proposal](images/connect-zugspitze-ehrwald-proposals.jpg)

![The Zugspitze and Ehrwald joined](images/connect-zugspitze-ehrwald.jpg)

*The Zugspitze and Ehrwald, where rock walls leave no slope, joined by lifts you also ride down.*

## 🪄 Extending the resort

![Drawing the extension lasso](images/extend-lasso.jpg)

*A lasso along the ridges of the Fimbatal, closed by a double-click.*

1. Click **🪄 Extend**.
2. **Click around the terrain** to open up; **double-click** closes the lasso.
3. A progress bar runs stage by stage, and a valley the size of the Fimbatal is planned within 30 s; meanwhile you can move the map.

![Extension proposals](images/extend-fimbatal-proposals.jpg)

*The dashed proposals of the Fimbatal lasso, the first one listed in the right panel.*

Proposals appear **dashed**, best first: each is a lift with its own slope and further slopes from its top, the systems that open the most new terrain for their lift length first, as many lifts as real resorts hold on that much terrain.
Browse them with **◀ ▶**; if nothing fits, the panel says **No valid extension in this area**.
- **✅ Accept** turns the current proposal into normal slopes and lifts, and **✅ Accept all** takes every proposal.
- **✖️ Discard** drops the current proposal and those built on it; **🗑️ Discard all** asks you to confirm first.

Every proposal keeps the guarantees of a connection (its own slope for every lift, real ropeway types, strictly inside the lasso) and also:

- **climbs like real lifts:** no top behind a summit, no dip on the way up and no lift closer beside another than real lifts stand;
- **leads somewhere:** every top offers a second way on besides its own slope;
- **is reached without black:** every new top is reached from the resort on lifts and blue and red slopes;
- **joins the slopes beside it:** a station close to a slope stands on it, or a short connecting slope joins them;
- **keeps one piste per slope:** slopes that would run side by side become one piste that splits where they part;
- **stands where real stations stand:** never on ground steeper, higher above it or rockier than at any real station, the commonest sites first;
- **keeps every resort connected:** it grows every resort the lasso touches, cuts no connection and never joins two resorts, which is 🤝 Connect's job;
- **follows the mix of real lifts:** an aerial tram only where no chairlift or gondola fits, and a type above its real share ranks lower.

Capacity never decides which proposals appear.
A proposal that uses another's stations, or reaches the resort only through it, can be accepted only after it.
Proposals stay until you accept or discard them or draw a new lasso, which asks to confirm first; an edit that touches where a proposal attaches asks whether to discard that proposal and those built on it.
↩️ Undo brings back the proposals open before the step it undoes, and an accepted extension is one undo step.

### Examples

![Flumserberg: the proposals](images/extend-flumserberg-proposals.jpg)

![Flumserberg extended onto the Spitzmeilen plateau](images/extend-flumserberg.jpg)

*Flumserberg's proposals over the Spitzmeilen plateau, and the design after accepting them all.*

## 🔗 Editing nodes

![Node editor](images/node-editor.jpg)

*The node editor showing every node, with a lift's top station selected.*

Click **🔗 Node editor** to show every node; click or tap a node to select or deselect it. **✖️ Close**, the tool's button again or another tool's button leaves it.

- **Move:** drag a node with the left mouse button, or a selected node with one finger, or select one node and click where it goes. Every lift ending there is rebuilt and every slope through it re-routed at its difficulty, a harder one only where its own no longer reaches. A slope that can no longer descend to the new place stays as it was and detaches; objects joined only by a walk stay put. A drop near another node or slope snaps there by the snap rule, and is refused when nothing at the dragged node can follow it.
- **🔗 Merge:** select several nodes to collapse them to their median position; refused where a slope cannot descend there, where the nodes lie farther apart than the longest real walk, where it would turn a path into a loop or join a lift's two stations.
- **🗑️ Delete node(s):** after you confirm, an interior node of a slope fuses its two parts and an end node trims that end; lift stations, shared junctions and single-segment paths are deleted with their lift or slope instead.
- **✂️ Cut:** select two neighbouring nodes to remove the segment between them, after you confirm.
- **Add a node:** with no node selected, click a slope to add a node there.

## 🧭 Route planner

![Route planner](images/route-planner.jpg)

*A route across two joined resorts, drawn as a wide cyan line and listed leg by leg.*

1. Click **🧭 Route planner**.
2. Click a **start node** and a different **end node**.
3. The best routes appear for each **maximum difficulty** (🔵 🔴 ⚫), browsed with **◀ ▶**:

| Criterion | Colour | Picks the route with |
|---|---|---|
| **Fewest lifts** | Cyan | the fewest lift rides, then the least distance |
| **Shortest slope** | Gold | the least distance, never riding a lift down where it could ski, then the gentlest descent |

"Max red" uses only blue and red slopes, and a route never leaves a slope to rejoin it farther down.
The panel lists the route leg by leg: lifts by type and name, a ride down as **(down)**, slopes by name and colour, and walks as **🚶 Walk**.
When no route exists, the panel says why.

## Sidebar controls

| Control | Action |
|---|---|
| ⛷️ **Slope** | Sketch a new slope |
| 🎿 💺 🚡 🚠 🚞 | Place a lift of that type, or change the selected lift's type |
| 🔗 **Node editor** | Move, merge, delete, cut and add nodes |
| 🧭 **Route planner** | Find routes between two nodes |
| 🤝 **Connect** | Join resorts inside a lasso |
| 🪄 **Extend** | Get proposals inside a lasso |
| 🔍 **Search** | Load a resort |
| ↩️ **Undo** | Reverse the last change |
| 💾 **Save** | Download your design as a JSON file |
| 📂 **Load** | Open a saved design, replacing the current one after you confirm |

The active mode is highlighted, and clicking it again leaves it.
A loaded design reloads its resorts and terrain and re-matches every real object by the line it was loaded with, so edits keep their identity across data releases.
There is no autosave and no shareable link: save before you close the page.

## When something goes wrong

![Crash screen](images/crash.png)

*The crash screen naming what failed, with its Reload button.*

When the planner cannot do what you asked, nothing changes and the right panel says why.
Only inconsistent data, a download that fails for good, a design file that does not match the format, a page framed by another page or an internal error stops the app with a **full-screen message** and a **Reload** button; your saved file is untouched.
Gaps in the real map data are no errors and show as object warnings.

## Mouse and keyboard

| Action | Input |
|---|---|
| Pan / rotate and tilt / zoom | Drag / right-drag / mouse wheel |
| Sketch a slope | Clicks in ⛷️ mode, double-click finishes |
| Place a lift | Two clicks in a lift mode |
| Draw a lasso | Clicks in 🤝 or 🪄 mode, double-click closes |
| Select | Click an object, or a node in 🔗 mode |
| Move a node | Drag it in 🔗 mode, or select it and click where it goes |
| Load more terrain | Click an edge of the loaded terrain |
