# 🎮 User Guide: Ski Resort Designer v2

Design ski resorts on real Alpine terrain with an interactive 3D map.
The mathematics behind every tool is in [ALGORITHM.md](ALGORITHM.md), and the quick start in the [README](../README.md).

![Ischgl extended into the Fimbatal by 🪄 Extend](images/extend-fimbatal.jpg)

*Ischgl extended over the Fimbatal by 🪄 Extend.*

## Loading

![Loading screen](images/loading.png)

*The loading card with its steps under one progress bar.*

Each visit downloads the planner once, and each resort you choose loads its data and terrain; the app keeps only your current design on your device, exactly as its Save file holds it, in the browser's local storage, never terrain, data or code.
Every start restores that design the way 📂 Load opens a file, downloading its resorts and terrain once each; with no design kept, the app starts empty.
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

While the design is empty, a welcome card on the map names the first steps; it gives way to the loading progress as soon as a resort or design starts loading.

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Ribbons: 🔵 blue, 🔴 red, ⚫ black | The ribbon is as wide as the slope's computed width |
| **Lifts** | Purple 3D cable with pylons and station markers | The cable hangs as a true catenary between pylons |
| **Nodes** | White circles; purple for lift stations | Lift stations, ends of runs and junctions where at least three slope pieces meet |
| **Walk connections** | Thin dashed lines: dark green both ways, blue one way only | Walking or skating links from a lift station to another lift's station or a nearby slope node, never between two slopes or where slopes already lead, and beyond a short distance only over gentle ground; a walk leads both ways, downhill only where its ends differ in height by more than the height noise or a ridge or hollow lies between them, apart from a short walk up between two real lifts' stations that nothing else joins; the planner rebuilds every walk after every edit, so moving a node or building a lift updates them at once |
| **Proposals** | Dashed lines | Suggestions of 🤝 Connect and 🪄 Extend you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

## Choosing a resort

![Searching a resort](images/search.png)

*A search for Ischgl with its one match highlighted.*

Type a resort name into 🔍 and choose a match: **click** it, or press **Enter** for the highlighted one.
The search lists every named ski area in the Alps that has an operating lift or a confirmed downhill piste.

- The app loads exactly the chosen resort and flies the map to it, framed in the screen area the menu and tool card leave free. It loads the operating lifts (never children's lifts, material ropeways or railways) and the operating, confirmed downhill pistes, a novice piste shown blue and an expert piste black. A piste mapped twice, as a copy or as short pieces lying along a longer piste within the merge distance over their whole length, loads once, as the longer piste, so no extra slope or node appears. A lift or slope of no ski area comes along only where it continues the resort's network. A neighbouring resort loads only when you choose it too, and an object two chosen resorts share loads once.
- Search again to add more resorts, and connect them yourself or with 🤝 Connect.
- The terrain loads around the resorts, as separate patches where resorts lie far apart. The map shows only loaded terrain, with OpenTopoMap tiles draped over it, and nothing outside it.
- **More terrain:** an edge of the loaded terrain lights up green under the mouse; click it to load the next stretch beyond it, while the design is worked out again on the larger terrain. An edge at the end of the data does not light up. This is the only way to add terrain: a sketch, lift or lasso beyond the loaded terrain is refused.
- Real objects are as editable as the ones you draw; real slopes keep their mapped difficulty and real gondolas, chairlifts and surface lifts their published capacity, as ✏️ Edit describes.

![The lit south edge of Ischgl's terrain](images/terrain-edge.jpg)

*The lit south edge of the terrain loaded with Ischgl, which a click extends to the south.*

## Resort summary

The sidebar's **📊 Resort summary** shows one connected resort at a time: a network in which you ride a lift up and ski back to it.
Two loaded resorts are two entries until slopes and lifts join them into one.

![The resort summary with its picker open](images/summary.png)

*Two loaded resorts, not yet joined, in the open picker above the figures of the larger one.*

- **Resort picker:** the pill at the top names the shown resort; click it for the list of every connected resort, largest first, each with its unconnected share, and click one to show it. A resort that joins several loaded resorts is named after all of them ("Serfaus Fiss Ladis + See"). The largest is shown until you choose another.
- **Figures:** counts of slopes and lifts, the elevation range, slope length and drop with the km per difficulty, and lift length and rise with the count per type and how many lifts ride ⬆️ up only and how many ⬆️⬇️ up and down.
- **Unconnected:** the slopes and lifts nearest this resort that lie outside every connected resort, as **Disconnected** (no way from a resort reaches them) and **Dead ends** (reached, but leading back into none), each list shown only while it holds an object and collapsed until you click its title; clicking a name selects that slope or lift as a click on the map does. The figures of all resorts add up to the whole design.

While the design holds no lift circuit, the summary shows the whole design without a picker.

## Building slopes

![Sketching a slope](images/slope-sketch.jpg)

*A sketch of points down an open flank, finished by a double-click.*

1. Click **⛷️ Slope**.
2. Click two or more points **along the line you want to ski**; until the next click a straight line runs from the last point to the mouse, and nothing is planned before the double-click; a sketch drawn bottom-up is turned around.
3. **Double-click** the last point.

The tool's card, with its **✖️ Close**, names the next click in bold: the first point, then more points and the closing double-click.
The sketch is a **guide, not a rail**: the planner routes a realistic descending run near your points that holds a skiable grade and avoids heavy cross-slope and earthwork.

![Finished slope](images/slope-finished.jpg)

*The finished slope, coloured by its terrain, named after a nearby place and carrying its warnings.*

**The difficulty is discovered, not chosen.** The planner tries blue, red and black and keeps the run that follows your sketch most closely, the easier one on a tie; its colour is then measured from the terrain it crosses, and ✏️ Edit sets another.
The class boundaries are learned from real Alpine runs and compared with the Austrian, German and Swiss piste norms.
If no difficulty fits, nothing is built and the panel names the least steep **steepest section** found and the cap it exceeds; a sketch too long to route is refused too.
Nothing steeper than the black limit is ever built: an edit that makes a slope steeper than both the black limit and what it was is refused, while a mapped run keeps its mapped line however steep.

**Width follows the terrain:** a slope is as wide as small earthworks allow, between the narrowest and the widest piste of its difficulty.

**Snapping:** a sketch end, a lift station or a dropped node close to an existing node becomes that node, and one close to a slope's line lands on that slope at a new node; real slope ends and lift stations that close are one node when a resort loads. Lifts that start or end at one node share it for routes and the network, while their stations stand wall to wall, each moved only sideways or a few metres forward into its own lift's line: side by side where the lines arrive side by side, each a little short of the node where they meet head on, and smoothly in between, so no two overlap; the map draws such a node larger, with a dot per station at its rim on its lift's side.
A sketch whose two ends snap to the same node is refused, and so is one whose final line no longer descends within its difficulty.

**One run, one slope:** where a loaded resort's mapped run passes on into the next with no other slope or lift station meeting there, the two are one slope with no node between them, whatever their names; an unbroken chain of such runs is one slope with the name, difficulty and identity of its longest run, keeping every run it was loaded from, so a saved design finds each again in the data and a deleted one stays deleted. Such a node stays only where a walk from it is the only way between two lifts.

## Slope details

![Slope details panel](images/slope-details.jpg)

*A real black slope's panel with its metrics and steepness profile.*

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** / **Drop** | Horizontal distance and vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest stretch of the length the piste classification measures over, which sets the difficulty |
| **Difficulty** | As mapped or edited, or from the terrain |
| **Cross-slope** | Typical sideways tilt the piste is graded against |
| **Width** | Computed width |
| **Tunnel** | Shown when a ski tunnel is part of the run: its length in metres through the rock |

A **profile** shows elevation coloured by steepness, and **📋 Segment details** lists each segment between the slope's nodes with its own measures, colour and warnings.

A mapped run that would have to climb over a ridge further than a gliding skier carries it runs through a **ski tunnel**, such as Sölden's between the Rettenbach and Tiefenbach glaciers: the planner finds it from the mapped line and the terrain alone, and rather misses a tunnel than takes a surface run for one.
The tunnel keeps the straight mapped line between its two portals at the grade between them, so its difficulty, glide and routes follow that grade and never the ridge over it; it takes no earthwork and never warns of heavy earthwork, and the profile shows its floor.
Once an edit moves the run off the tunnel's line, that stretch runs over the terrain again.

Slopes that meet connect both ways at a shared node: where they cross or touch, and once along each stretch where their lines pass within the snap distance, at a node already there or else at a new node midway where they come closest, both lines led through it; this holds for loaded, drawn and accepted slopes after every load, edit and accept, and lifts cross above everything without a connection.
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

- **✏️ Edit:** set the name, and a slope's difficulty, or a gondola's, chairlift's or surface lift's capacity in persons per hour, a chairlift's **Seats per chair**, one of the chair sizes chairlifts are built with, and with **Rides down** whether skiers also ride a lift down; **✔️ Apply** or Enter keeps the changes. A value you set stays set; a field you leave untouched always shows the object as it is now and stays worked out by the planner, and the panel shows which is which. A set or mapped difficulty holds through a node drag while the slope stays within that difficulty's steepness limit or gets no steeper; a set or published capacity holds until a station moves or the type changes, and a chairlift's set or published seats and a lift's riding down until the type changes. **Rides down** can be ticked or cleared on every lift of every type, a surface lift too. A lift you place, and a lift whose type changes, rides up only until you tick it; a loaded real lift, and a lift 🤝 Connect or 🪄 Extend builds, rides down only where the route planner finds no way from its top back to its bottom without it, over blue and red slopes, walks and other lifts ridden up, a way that needs a black slope counting as none, so skiers take that way rather than ride a lift down. A slope is always skied downhill only. A capacity is set in whole steps of the planner's capacity step within the design range of the lift's type, one range for gondolas and chairlifts and a lower one for surface lifts: the field steps through that range and takes no number above its greatest, and one below its least or between two steps is refused with its reason while the name is saved. An aerial tram's capacity, a real tram's too, always follows from its length, its line speed and the time its cabins wait in the stations, never from a published one, so its edit has no capacity field.
- **🗑️ Delete:** remove it after you confirm.
- **🎯 Centre:** flies the map to the object so it fills the free part of the screen.
- **✖️ Close:** back to the map.

### Names

Real slopes and lifts keep their alpinfans names.
Every other slope and lift is named after the nearest real OpenStreetMap place (a lift after its top station, a slope after its start or end) and the noun Lift or Run, for example **Furgler Lift** or **Piz Tasna Run**, so a type or difficulty change never contradicts it.
No two generated names share a place, even inside a longer word, and none repeats a real name in its place.
An accepted proposal first shows a placeholder such as **New funny bear Lift**, which the planner replaces with its place name a moment later, and again after a load; a name you set with ✏️ Edit is never overwritten.
Where every place is taken, the placeholder stays until a place becomes free.

## Building lifts

![Lift type buttons](images/lift-types.png)

*The four lift type buttons below ⛷️ Slope.*

| Button | Type | Use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas |
| 💺 | **Chairlift** | The standard mountain lift |
| 🚡 | **Gondola** | Long or exposed lines |
| 🚠 | **Aerial tram** | Very long spans over rough terrain with few, tall pylons |

Every lift rides up only until ✏️ Edit sets it to ride down.

![Placing a lift](images/lift-place.jpg)

*A chairlift being placed, its first station clicked at the bottom of a slope.*

Choose a type and click both stations in any order; between the clicks a straight line runs from the first station to the mouse, and nothing is planned before the second click. The tool's card, with its **✖️ Close**, names the next station in bold; the lower station becomes the bottom unless the two are level for the terrain, where the first clicked is, and the snap rule of building slopes applies.
A lift shorter than its type's minimum length, a fixed multiple of its minimum pylon spacing, is not built, and the panel says why; every other lift always gets its pylons.
The planner places the **pylons** where the terrain needs them, never farther apart than the type's longest span, in the layout of least total pylon height, so two low pylons beat one tall one; the rope runs level out of each station to its exit, never climbs from there steeper than a fixed angle above the ground, and rises over the cut of the station's grading until it keeps the type's clearance below its carriers, which it then keeps everywhere above the ground 🏂 Ski shows, pistes, banks and station platforms included, every pylon standing on that ground. The planner hangs the **cable** as a catenary and estimates the **capacity** from the carriers, each carrying its type's carrier size or what a real lift publishes, rounded to a whole multiple of the capacity step. An estimated capacity of a gondola, chairlift or surface lift is held to its type's design range, while a published one stays as published; that capacity, published, set or estimated, spaces the carriers along the line, so they carry exactly it at the line speed; an aerial tram shuttles two cabins.
While a lift is selected, another type button changes its type and rebuilds pylons, cable and capacity, keeping the name, and the lift then rides up only until ✏️ Edit sets it to ride down; the lift's panel says so.

## Lift details

![Lift details panel](images/lift-details.jpg)

*A new chairlift's panel with its metrics and its profile of terrain, cable and pylons.*

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal / inclined length** | Ground distance and cable distance |
| **Vertical rise** / **Inclination** | Elevation gain and average steepness |
| **Pylons** | Number of towers |
| **Ride time** | Its rope's length at the line speed of its type, the speed its carriers run at in 🏂 Ski and its capacity is worked out with |
| **Capacity** | Persons per hour, as published or edited, or estimated, and for an aerial tram always estimated from its cabins |
| **Carriers** | The persons each chair, cabin or hanger carries and their spacing along the line, which carries exactly the capacity; an aerial tram's two cabins and the persons each holds. A chairlift seats its published seats rounded to the nearest chair size, or as edited, and its type's carrier size where none are published or the lift is drawn or proposed; a gondola, surface lift and aerial tram always carry their type's carrier size |
| **Direction** | ⬆️ **Up only**, or ⬆️⬇️ **Up and down** where it rides down, as ✏️ Edit's **Rides down** shows it |

A **profile** shows terrain, cable and pylons.
**ℹ️ Notes** compare the lift with real lifts of its type and are information only.
**⚠️ Warnings** mark values outside nearly all real lifts of the type, a pylon layout that misses the type's clearance or spacing, and the two connectivity warnings of slopes.
The actions are those of slopes.

## 🤝 Connecting resorts

1. Click **🤝 Connect**.
2. **Click around the resorts and the terrain between them**; **double-click** closes the lasso.
3. A progress bar runs, and the proposals are there within Connect's fixed time limit.

Every resort with a station or slope end inside the lasso is joined, one proposal per pair, browsed and accepted like extensions below. A connection:

- **is skied both ways:** every new lift has its own slope back to its bottom, and further slopes carry you where no lift is needed, so you cross between the resorts both ways without riding a lift down; no proposed slope needs pushing;
- **uses the fewest lifts:** among those, it prefers a crossing on blue and red (black only as an extra slope), then the fewest stations left above where their slopes part, then the fewest tops on a rocky crest, then the least to build;
- **uses real ropeways:** a chairlift or a gondola, and an aerial tram only where neither fits, each at a typical capacity;
- **stays strictly inside the lasso**;
- **tops out where the slopes part:** a new top stands where its slopes split, and a new bottom where its slopes meet, so no lift climbs higher than the join needs;
- **shares stations** with a lift station close by;
- **opens varied slopes:** a blue or red slope down every other side of each new top where the terrain allows one.

Only where no chain of lifts with their own slopes fits inside the lasso, as where rock walls leave no slope, does the planner join the resorts by gondolas or aerial trams you also ride down, marked ⚠️ in the right panel.
Every lift a connection or an extension builds rides down only where no way leads from its top back to its bottom without it over blue and red slopes, walks and other lifts ridden up, as for a loaded real lift; a lift with its own blue or red slope rides up only.
The panel says so when the lasso holds fewer than two resorts or needs to be drawn wider.
In 🤝 Connect and 🪄 Extend alike, a lasso too large to plan, or with a point where the terrain holds no height, is refused.

### Examples

Each lasso is a box around a top station of each resort; the first picture shows the proposal, the second the design after ✅ Accept all.
Every connection here joins by blue and red slopes that skiers cross both ways, except the Zugspitze and Ehrwald, where rock walls leave no slope and skiers also ride its lifts down.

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
3. A progress bar runs stage by stage, and a valley the size of the Fimbatal is planned within Extend's fixed time limit; meanwhile you can move the map.

![Extension proposals](images/extend-fimbatal-proposals.jpg)

*The dashed proposals of the Fimbatal lasso, the first one listed in the right panel.*

Proposals appear **dashed**, best first: each is a lift with its own slope and further slopes from its top, the systems that open the most new terrain for their lift length first, as many lifts as real resorts hold on that much terrain.
A proposed lift, of 🪄 Extend or 🤝 Connect, is a straight line between its stations without pylons; its pylons are laid out when you accept it, as for a lift you place.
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
An accept that joins a node another proposal attaches to into a node of its own slopes leaves that proposal attached to the joined node, and closes it, with those built on it, only where the accept removed the node it attaches to.
↩️ Undo brings back the proposals open before the step it undoes, and an accepted extension is one undo step.

### Examples

![Flumserberg: the proposals](images/extend-flumserberg-proposals.jpg)

![Flumserberg extended onto the Spitzmeilen plateau](images/extend-flumserberg.jpg)

*Flumserberg's proposals over the Spitzmeilen plateau, and the design after accepting them all.*

## 🔗 Editing nodes

![Node editor](images/node-editor.jpg)

*The node editor showing every node, with a lift's top station selected.*

Click **🔗 Node editor** to show every node; click or tap a node to select or deselect it. **✖️ Close**, the tool's button again or another tool's button leaves it.

- **Move:** drag a node with the left mouse button, or a selected node with one finger. Every lift ending there is rebuilt and every slope through it re-routed at its difficulty, a harder one only where its own no longer reaches. A slope that can no longer descend to the new place stays as it was and detaches; objects joined only by a walk stay put. A drop near another node or slope snaps there by the snap rule, and is refused when nothing at the dragged node can follow it.
- **🔗 Merge:** select several nodes to collapse them to their median position; refused where a slope cannot descend there, where the nodes lie farther apart than the longest real walk, where it would turn a path into a loop or join a lift's two stations.
- **🗑️ Delete node(s):** after you confirm, an interior node of a slope fuses its two parts and an end node trims that end; lift stations, shared junctions and single-segment paths are deleted with their lift or slope instead.
- **✂️ Cut:** select two neighbouring nodes to remove the segment between them, after you confirm.
- **Add a node:** with no node selected, click a slope to add a node there.

## 🧭 Route planner

![Route planner](images/route-planner.jpg)

*A route across two joined resorts, drawn as a wide cyan line and listed leg by leg.*

1. Click **🧭 Route planner**.
2. Click a **start node** and a different **end node**; between the clicks a straight line runs from the start to the mouse, and nothing is planned before the end is clicked.
3. The best routes appear for each **maximum difficulty** (🔵 🔴 ⚫), browsed with **◀ ▶**:

| Criterion | Colour | Picks the route with |
|---|---|---|
| **Fewest lifts** | Cyan | the fewest lift rides, then the least distance |
| **Shortest slope** | Gold | the least distance, never riding a lift down where it could ski, then the gentlest descent |

A metre walked weighs more than a metre skied, uphill more than downhill, so a route walks only where skiing round is longer by that weight.

"Max red" uses only blue and red slopes, and a route never leaves a slope to rejoin it farther down.
A route skis every slope downhill only and rides a lift down only where that lift rides down, as ✏️ Edit shows it.
The panel lists the route leg by leg: lifts by type and name, a ride down as **(down)**, and slopes by name and colour; walks are the planner's own links between them and are never listed.
When no route exists, the panel says why.

## 🏂 Ski as a guest

1. Click **🏂 Ski**.
2. Click a **node** to start skiing there, standing still and facing down the first slope that leaves it.
   A loading card covers the start while the scene's terrain, forests and lakes, signposts and models load, its progress bar following their real loading; the simulation starts only once all of it is loaded and graded, the skier and every lift standing still and the controls steering nothing until then.
3. Ski anywhere on the loaded terrain, on and off the slopes, and board a lift by choice near one of its stations.

| Control | Keyboard | Touch screen |
|---|---|---|
| Turn left or right | **A** and **D**, or **←** and **→** | **◀** and **▶** |
| Push off to a surface lift's speed with one press, or hold to tuck for speed downhill | **W** or **↑** | **▲** |
| Brake to a stop in a wedge | **S** or **↓** | **▼** |
| Look around the skier | Drag the map with the mouse | Drag the map with a finger |
| Zoom the view in and out | The mouse wheel or a trackpad scroll | Pinch with two fingers |
| Board a lift or pass through a tunnel | Its number key **1** to **9** | Its button |
| Simulation speed | The speed slider on the map, at **×1** (real time) on every entry into 🏂 Ski: its stops are its only speeds, evenly spaced with nothing between them, its label shows the one set, and the slowest, **×0**, pauses the skier and every lift while you still look around; the keys steer the skier while the slider has the focus | The same slider |

The touch buttons sit like a keyboard's arrow keys: **▲** on top, and **◀**, **▼** and **▶** in a row below it.

**Skiing**

- The skier keeps the heading you give it; left and right turn it on the spot when standing and in a wider carve the faster it runs.
- It speeds up downhill and slows uphill, where it stops rather than climbs.
- A press of forward is one skating push that brings a slower skier straight to a surface lift's line speed and does nothing to a faster one, so one press pushes it along level ground and out of a hollow; holding forward tucks for speed downhill, up to the tucked top speed of a typical slope of its difficulty, lower on a blue slope than on a red or black one.
- Backward brakes to a stop in a wedge, even on the steepest slope.
- Dragging the map looks around the skier without turning it, and the wheel zooms, also while waiting in a station and while riding a lift.

**Riding lifts**

- Near a station, numbered buttons list up to nine lifts to board there, closest first, each with its name, its direction (↑ or ↓) and its distance to that lift's own station, which may stand a little along its line from a node it shares with other lifts.
- Every lift goes up from its bottom station, and only a lift that rides down, as ✏️ Edit shows it, also goes down from its top station.
- Near a tunnel's portal, the same list offers **Tunnel to the other portal** with the tunnel's length; its button or number key takes the skier through, and it stands at rest at the other portal, facing out of it along the run, ready to ski on. A portal stands at each end of every tunnel, an arch in the rock.
- A button or its number key boards the lift: the skier waits for its chair, cabin or T-bar, rides to the other station and stands there ready to ski on; for a gondola or an aerial tram it takes off its skis and holds them upright beside it while waiting and riding in the cabin, putting them on again at the other station, and on a chairlift or a surface lift it keeps them on.
- While the skier waits and rides, the panel counts down in whole seconds of simulation time, at the slider's speed and held at **×0**: **Departs in** to the pick-up by the next chair, cabin or T-bar, or on an aerial tram to its cabin's departure at the end of its stop, and once under way **Arrives in** to the arrival at the other station, from the carriers' motion at the line speed over the distance left.

**The scene**

- The map becomes a snow scene: pistes at their real width with coloured edge poles and name plates, and every lift with its towers, stations and moving carriers; an aerial tram stands on steel lattice towers whose legs splay wide towards their foot, under a girder carrying its track ropes on their saddles, every other lift on round steel columns. An aerial tram's station is an open hall whose roof overhangs its open front and rises towards its exit, on steel columns with concrete plinths standing on the snow, its floor as at every station, behind a glazed back wall; its track ropes run on straight from the line to their saddles, over which they bend down to their anchors on the back wall, and its large cabin docks there on the snow, the skier waiting just behind it.
- Only the scene draws the forests and lakes OpenStreetMap maps on the loaded terrain, downloaded each time you enter it, since the map's base map already shows forests, lakes and roads; it draws no buildings or roads. Conifers stand on the mapped forest around the skier, a few per patch at the same places every time, never on a piste, station platform or lake or in a lift's lane, the strip along its line as wide as its carriers plus its type's clearance either side, so no chair, cabin or rope passes through a crown; farther out the forest shows as a dark tint on the snow. On open ground outside the forest sparse grey rocks a third to a whole tree high and, below the height where bushes grow, small green bushes a quarter of a tree high stand at random but always at the same places, far sparser than a forest and never on a track, piste, bank, platform, lake or lift lane. Each mapped lake whose shore lies on the loaded terrain is one flat sheet of deep turquoise water at the height of its lowest shore, set into the ground with a naturally rounded shore along the mapped water and glittering as you look towards the sun; every piste, surface lift track and station platform that crosses a lake runs over it, so no water covers their snow. Leaving the mode removes all of it.
- Each chairlift and gondola station carries its lift's name in black letters on both sides of its hood, and each aerial tram station on both sides and its back, in letters as tall on a hall as on a hood and of one size on all of a station's walls; a surface lift's bull wheel carries none.
- Where slopes part, a signpost stands in the fork where their pistes have parted, however far below the junction, at the pistes' edges and never on a run; every fork has one, and where its pistes never part or the snow between them is another piste's, it stands at the nearest place beside the pistes next to the junction on no piste and in no station. Its left boards point left and its right boards right, both sides from the same top row down; each side's top board names the run it branches onto, in that run's colour, and the boards below list the nearest lifts that run leads to, never back through the junction, as many as a side's boards hold, or the side's other runs where it leads to no lift.
- Pistes and stations sit on ground graded as built; the grading is only drawn and never changes the design.
- Every surface lift has a groomed track, a strip as wide as its station straight up its line from station to station, so its riders are towed up on groomed snow and never through deep snow; a piste that crosses the track keeps its own grade, and the track has no difficulty, route, marker or warning of its own.
- A final smoothing pass over all groomed pistes together removes the bumps and holes where slopes meet, and signposts and piste markers stand on that smoothed snow; markers stand only at the outer edges of the groomed area, so none stands inside pistes that merge or run side by side; a signpost shows once the terrain under it is drawn, on the snow as drawn, its boards clear of it.
- The panel names the slope you are on, off-piste, or the lift you ride, its direction and its countdown to departure or arrival.
- The camera follows behind the skier, and behind its carrier on a lift; where a station stands between it and the skier, it comes nearer the skier rather than rising over the station, so the first view after a start at a station shows the skier and the horizon.
- Every rope reaches straight into its station and never through its body: a chairlift's or gondola's runs level into its hood to the turn of its bull wheel, an aerial tram's track ropes run on into the hall to their saddles. Chairs and cabins pass their stations at one slow station speed from the back to the hood's round pillar and speed up steadily from there to the line speed by the station's front, so they leave and arrive at line speed.
- Every tower stands on a concrete plinth whose level top stands its lift type's plinth height above the snow as drawn, a fixed design value, highest under an aerial tram's lattice towers and none under a surface lift's, whose column starts at the snow, its steel rising from there to its head at the planner's height, and holds its rope as the rope bends over it: from below where the rope bends down over it, from above, as a compression tower, where it bends up over a hollow, and both ways where it runs straight on; its head carries its sheaves along the rope's slope, no wider than its ropes need.

**Starting again and leaving**

- Click another node to start again there; an undo or a load ends the run.
- Names the planner gives new lifts and slopes appear as soon as they arrive.
- **✖️ Close**, 🏂 Ski again or another tool leaves the mode and shows the map where the skier was last.
- The ski simulator is a guest view and never changes the design.

## Sidebar controls

| Control | Action |
|---|---|
| ⛷️ **Slope** | Sketch a new slope |
| 🎿 💺 🚡 🚠 | Place a lift of that type, or change the selected lift's type |
| 🔗 **Node editor** | Move, merge, delete, cut and add nodes |
| 🧭 **Route planner** | Find routes between two nodes |
| 🏂 **Ski** | Ski the resort as a guest |
| 🤝 **Connect** | Join resorts inside a lasso |
| 🪄 **Extend** | Get proposals inside a lasso |
| 🔍 **Search** | Load a resort |
| ↩️ **Undo** | Reverse the last change |
| 💾 **Save** | Download your design as a JSON file |
| 📂 **Load** | Open a saved design, replacing the current one after you confirm |
| 🗑️ **Clear** | Empty the app to its start with nothing loaded, after you confirm |

The active mode is highlighted, and clicking it again leaves it.
A loaded design reloads its resorts and terrain and re-matches every real object by the line it was loaded with, so edits keep their identity across data releases.
The browser keeps your current design after every change and restores it whenever the page starts again, so a reload or a crash loses nothing; 💾 Save keeps a copy as a file for another browser or device, and there is no shareable link.
Where the browser's storage has no room left for a very large design, the right panel says so after each change and a reload restores the last design that fitted, so save such a design as a file.
🗑️ Clear forgets the kept design too, so the next start is empty as well.

## When something goes wrong

![Crash screen](images/crash.png)

*The crash screen naming what failed, with its Reload and Start empty buttons.*

When the planner cannot do what you asked, nothing changes and the right panel says why.
Only inconsistent data, a download that fails for good, a design file that does not match the format, a page framed by another page or an internal error stops the app with a **full-screen message**, a **Reload** button, which starts the app again with the design the browser keeps, and **🗑️ Start empty**, which clears that design first, after you confirm, so a kept design that cannot load never locks the app; your saved file is untouched.
Gaps in the real map data are no errors and show as object warnings.

## Mouse and keyboard

| Action | Input |
|---|---|
| Pan / rotate and tilt / zoom | Drag / right-drag / mouse wheel |
| Sketch a slope | Clicks in ⛷️ mode, double-click finishes |
| Place a lift | Two clicks in a lift mode |
| Draw a lasso | Clicks in 🤝 or 🪄 mode, double-click closes |
| Select | Click an object, or a node in 🔗 mode |
| Move a node | Drag it in 🔗 mode; on a touch screen select it first |
| Load more terrain | Click an edge of the loaded terrain |
