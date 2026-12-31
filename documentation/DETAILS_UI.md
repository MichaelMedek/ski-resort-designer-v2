# 🎮 User Guide: Ski Resort Designer v2

Plan ski resorts on real Alpine terrain with an interactive 3D map, then ski them as a guest.
The quick start is in the [README](../README.md), the mathematics in [ALGORITHM.md](ALGORITHM.md).

![Ischgl extended into the Fimbatal by 🪄 Extend](images/extend-fimbatal.jpg)

*🗺️ **Plan:** Ischgl extended over the Fimbatal by 🪄 Extend.*

![Skiing down to the Seebenalp lakes in Flumserberg](images/ski-hero.jpg)

*🏂 **Ski:** a guest on the Seebenpiste in Flumserberg, above the Seebenalp lakes and the Seeben chairlift.*

## Getting started

### Loading

![Loading screen](images/loading.png)

*The loading card with its steps under one progress bar.*

Each visit downloads the planner once, and each resort you choose downloads its data and terrain.
After every change the browser keeps your design, exactly as its Save file holds it, and every start restores it, so a reload or a crash loses nothing; with no design kept, the app starts empty.
The progress bar follows real progress and only moves forward; a failed download is retried, the card says when a download stalls, and one that still fails shows the [crash screen](#when-something-goes-wrong).

### Interface

![Interface overview](images/interface.jpg)

*A loaded resort with the menu on the left, the 3D terrain in the centre and a selected slope in the right panel.*

| Area | Purpose |
|---|---|
| **Menu (left)** | Search, then **🏗️ Building** with the slope, lift, node, Connect and Extend tools and Undo, **🔭 Exploring** with 🏂 Ski Mode and the route planner, resort data and resort summary; ▴ beside the title folds it to the title, ▾ opens it again |
| **Map (centre)** | The 3D terrain with slopes, lifts, nodes and proposals |
| **Panel (right)** | The selected object or the open tool; on a phone it sits at the bottom of the screen, and in the 3D view of 🏂 Ski Mode at the top under the menu |

While the design is empty, a welcome card names the first steps, the last that 🏂 Ski Mode starts from any node of a loaded resort.
Drag pans the map, right-drag rotates and tilts it, the wheel zooms, and a click selects an object.
A button is greyed out exactly while it cannot act, such as ↩️ Undo with nothing to undo or 🤝 Connect with one resort loaded, and comes back the moment it can; while the app starts, the search and every button but the menu's fold are greyed out, saying so.
Hovering a button with a mouse shows in a few words what it does, and while it is greyed out why, such as "Nothing to undo" or "Waiting for the planner"; a touch screen never pops these hints up.

| Element | Appearance | Meaning |
|---|---|---|
| **Slopes** | Ribbons: 🔵 blue, 🔴 red, ⚫ black | As wide as the slope's computed width |
| **Lifts** | Purple cable with pylons and station markers | The cable hangs between the pylons |
| **Nodes** | White circles; purple for lift stations | Lift stations, ends of runs and junctions where at least three slope pieces meet |
| **Walks** | Thin dashed lines: dark green both ways, blue one way only | Short links from a lift station to a nearby node where no slope leads, downhill only where the way back climbs |
| **Proposals** | Dashed lines | Suggestions of 🤝 Connect and 🪄 Extend you can accept |
| **Selected object** | Highlighted outline | The object shown in the right panel |

### Choosing a resort

![Searching a resort](images/search.png)

*A search for Ischgl with its one match highlighted.*

Type a resort name into 🔍 and choose a match with a click, or press **Enter** for the highlighted one; the search lists every named ski area in the Alps with an operating lift or a confirmed downhill piste.

- The app loads exactly that resort and flies the map to it: its operating lifts and its confirmed downhill pistes, novice shown blue and expert black, and a freeride route, as black, or a children's lift, as a surface lift, only where it makes at least its own length of the resort's slopes and lifts whole; an object two chosen resorts share loads once.
- **Lifts load as built:** a chairlift or gondola mapped as one line through a mid station, a valley, summit or bend where its runs end or start, loads as two lifts where each holds a fair share of the line; a surface lift ends at such a station near its end, and a station that stands a little beyond its slopes moves along its line to where they come close; trams and funiculars always load whole.
- Search again to add more resorts, and connect them yourself or with 🤝 Connect.
- The terrain loads around the resorts, in separate patches where they lie far apart; the map shows only loaded terrain, OpenTopoMap draped over it, and nothing outside it.
- **More terrain:** an edge of the loaded terrain lights up green under the mouse; a click loads the next stretch beyond it. This is the only way to add terrain: a sketch, lift or 🪄 Extend lasso beyond it is refused, and a 🤝 Connect lasso plans on the terrain inside it.
- Real objects are as editable as drawn ones.

![The lit south edge of Ischgl's terrain](images/terrain-edge.jpg)

*The lit south edge of the terrain loaded with Ischgl, which a click extends to the south.*

### Resort summary

![The resort summary with its picker open](images/summary.png)

*Two loaded resorts, not yet joined, in the open picker above the figures of the larger one.*

The menu's **📊 Resort summary** shows one connected resort at a time, a network in which you ride a lift up and ski back to it, so two loaded resorts are two entries until slopes and lifts join them.

- **Resort picker:** the pill at the top names the shown resort, the largest until you choose another; click it for every connected resort, largest first, each with its unconnected share. **🎯 Centre** beside the pill frames every slope and lift of the shown resort on the map. A resort joining several loaded ones is named after all of them ("Serfaus Fiss Ladis + See"). A loaded resort whose network falls apart into islands shows each island large enough to matter as a numbered part of its own, the largest first ("Les Portes du Soleil 1", "Les Portes du Soleil 2"), and the slopes and lifts of every smaller island as disconnected objects of the nearest resort, for you to connect, move or delete; once you join the parts again, the resort shows its name alone. Two loaded resorts of one name are numbered the same way.
- **Figures:** the counts of slopes and lifts with their lengths, always shown; click them to open the 🏔️ elevation range, the km per difficulty and the count per lift type, folded at the start.
- **Unconnected:** one ⚠️ line for each kind of nearby slopes and lifts outside every connected resort, **Disconnected** (no resort reaches them) and **Dead ends** (reached, but leading back into none), with their counts and lengths; a click opens the list of their names, and a name selects its object.

While the design holds no lift circuit, the summary shows the whole design without a picker.

## 🗺️ Planning

### Building slopes

![Sketching a slope](images/slope-sketch.jpg)

*A sketch down an open flank of the empty Fimbatal, its last point still to come.*

1. Click **⛷️ Slope**.
2. Click two or more points **along the line you want to ski**; a straight line runs from the last point to the mouse, and nothing is planned before the double-click. A sketch drawn bottom-up is turned around.
3. **Double-click** the last point.

The tool's card, with its **✖️ Close**, names the next click in bold.
From the double-click the new slope stands at once along its sketch until the planner has built it, or the right panel names why it is refused; building never waits on a loading screen.
You can place, retype, drag nodes, edit, delete, accept and discard as fast as you click: each edit stands in at once while the planner builds them one after another, a dragged node where you dropped it with its slopes and lifts running straight to it, a deleted object gone.
An edit the planner refuses names its reason in the right panel once its turn comes and leaves the design unchanged, and one whose node, object or proposal an earlier edit took away is refused.
↩️ Undo is offered once every edit you queued is built, and the search, 📂 Load, 💾 Save, 🗑️ Clear, the route planner and 🏂 Ski Mode are greyed out until then.
The sketch is a **guide, not a rail**: the planner routes a realistic descending run near your points that holds a skiable grade and avoids heavy cross-slope and earthwork.

![Finished slope](images/slope-finished.jpg)

*The finished slope, coloured by its terrain and named after a nearby place.*

- **The difficulty is discovered, not chosen.** The planner keeps the run that follows your sketch most closely, colours it by the terrain it crosses, and ✏️ Edit sets another. If no difficulty fits, nothing is built and the panel names the least steep **steepest section** found and the limit it exceeds; a sketch too long to route is refused too. Nothing steeper than the black limit is ever built, while a mapped run keeps its mapped line however steep.
- **The width follows the terrain,** as wide as small earthworks allow within its difficulty's range.
- **Snapping:** a sketch end, lift station or dropped node near an existing node becomes that node, and one near a slope's line joins that slope at a new node; a sketch whose two ends snap to the same node is refused. Lifts sharing a node stand wall to wall beside it, and the map draws such a node larger, with a dot per station.
- **Slopes that meet share a node,** where they cross, touch or pass close, so a skier switches between them both ways; lifts cross above everything.
- **One run, one slope:** mapped runs that pass into each other with nothing else meeting there load as one slope, named after the longest.

### Slope details

![Slope details panel](images/slope-details.jpg)

*A real black slope's panel with its metrics and steepness profile.*

| Metric | Description |
|---|---|
| **Top / bottom elevation** | Start and end heights |
| **Length** / **Drop** | Horizontal distance and vertical descent |
| **Average gradient** | Drop ÷ length |
| **Steepest section** | Steepest stretch, which sets the difficulty |
| **Cross-slope** | Typical sideways tilt the piste is graded against |
| **Width** | Computed width |
| **Tunnel** | Shown when a ski tunnel is part of the run: its length in metres through the rock |

A **profile** shows elevation coloured by steepness, and **📋 Segment details** lists each segment between the slope's nodes with its own measures, colour and warnings.
A mapped run that would climb over a ridge runs through a **ski tunnel**, such as Sölden's between its two glaciers, straight between its portals.

**⚠️ Warnings** appear on the object itself once the design has a lift you can ski back to:

- **Disconnected from the core area:** no resort network reaches it.
- **One-way trip:** a resort reaches it, but no way leads back into one. A slope carries either of these two exactly where the longest stretch between two of its nodes does, so a short tail beyond a branch, such as a run's last metres to a village end, never marks a run whose longest part leads into the resort; the resort summary counts each slope by its warning.
- **Needs pushing: N m:** a skier at a usual cruising speed would stop on its flat or climbing stretches; N is the height the pushing makes up for. Only a sketched or edited slope carries it.
- **🚜 Heavy earthwork: up to X m vertical side cut over N m:** across a steep sidehill even its narrowest piste needs an unrealistically deep cut; X is the deepest cut and N the length affected. Your sketch is built however much earthwork it needs.

| | |
|---|---|
| ![A slope that needs pushing](images/slope-needs-pushing.jpg) | ![A slope that needs heavy earthwork](images/slope-earthwork.jpg) |
| *A slope along the nearly level floor of the Fimbatal, which needs pushing.* | *A slope across a steep flank of the Fimbatal, which needs heavy earthwork.* |

### Editing slopes and lifts

- **✏️ Edit** sets, kept by **✔️ Apply** or Enter:
  - the name;
  - a slope's difficulty, which holds through a node drag while the slope stays within that difficulty's steepness limit or gets no steeper;
  - a gondola's, 3S lift's, chairlift's or surface lift's **capacity** in persons per hour, in whole steps within its type's design range; another number is refused with its reason, and the capacity holds until a station moves or the type changes. An aerial tram's capacity follows from its length, so it has none to set;
  - a chairlift's **Seats per chair** or a surface lift's **Persons per bar**, one on a J-bar or two on a T-bar, holding until the type changes; the choice is greyed out while a type change waits for the planner, and a pressed type button drops it from an open edit;
  - **Rides down**, a switch on every lift type, holding until the type changes: a lift you place rides up only, and a loaded real lift, or one 🤝 Connect or 🪄 Extend builds, rides down only where no blue or red way leads from its top back to its bottom.

  A value you set stays set; an untouched field stays worked out by the planner. A slope is always skied downhill only.
- **🗑️ Delete** removes the object after you confirm.
- **🎯 Centre** flies the map to the object so it fills the free part of the screen.
- **✖️ Close** returns to the map.

Real slopes and lifts keep their alpinfans names.
Every other one is named after the nearest OpenStreetMap place and the noun Lift or Run, such as **Furgler Lift** or **Piz Tasna Run**; no two generated names share a place.
An accepted proposal first shows a placeholder such as **New funny bear Lift**, replaced by its place name a moment later; a name set with ✏️ Edit is never overwritten.

### Building lifts

![Lift type buttons](images/lift-types.png)

*The five lift type buttons below ⛷️ Slope.*

| Button | Type | Use |
|---|---|---|
| 🎿 | **Surface lift** | Short beginner areas |
| 💺 | **Chairlift** | The standard mountain lift |
| 🚡 | **Gondola** | Long or exposed lines |
| 🚟 | **3S lift** | Long lines with big cabins of thirty on the tram's lattice towers |
| 🚠 | **Aerial tram** | Very long spans over rough terrain with few, tall pylons |

![Placing a lift](images/lift-place.jpg)

*A chairlift being placed, its first station clicked at the bottom of the new slope and its straight line running to the mouse.*

Choose a type and click both stations in any order; a straight line runs from the first station to the mouse, nothing is planned before the second click, and the tool's card names the next station. Every node shows while you place a lift or sketch a slope, and a click on one puts the station or the point exactly on that node.
The lower station becomes the bottom, and slopes' snapping applies.
A lift shorter than its type's minimum length is refused with the reason, and a real one that short is never imported; every other lift gets its **pylons**, and its **cable** keeps its type's clearance above the ground.
Where two lift lines cross, the higher one carries its carriers over the other's.
A gondola, 3S lift, chairlift or surface lift starts at its published **capacity**, else at the middle of its type's range; an aerial tram shuttles two cabins.
While a lift is selected, another type button changes its type and rebuilds it after you confirm, keeping the name; the panel says that it then rides up only.

### Lift details

![Lift details panel](images/lift-details.jpg)

*The new chairlift's panel with its metrics and its profile of terrain, cable and pylons.*

| Metric | Description |
|---|---|
| **Bottom / top elevation** | Station heights |
| **Horizontal / inclined length** | Ground distance and cable distance |
| **Vertical rise** / **Inclination** | Elevation gain and average steepness |
| **Pylons** | Number of towers |
| **Ride time** | The rope's length at its line speed |
| **Line speed** | Its type's line speed, the same in 🏂 Ski Mode |
| **Capacity** | Persons per hour |
| **Carriers** | Each chair's, cabin's or hanger's persons and how far apart they run, exactly as in 🏂 Ski Mode, or an aerial tram's two cabins |
| **Direction** | ⬆️ **Up only**, or ⬆️⬇️ **Up and down** where it rides down |

A **profile** shows terrain, cable and pylons.
**ℹ️ Notes** compare the lift with real lifts of its type and are information only; **⚠️ Warnings** mark values outside nearly all real lifts of the type, a pylon layout that misses the type's clearance or spacing, and the two connectivity warnings of slopes.
The actions are those of slopes.

### 🔗 Editing nodes

![Node editor](images/node-editor.jpg)

*The node editor showing every node, with the new chairlift's top station selected.*

Click **🔗 Node** to open the node editor and show every node; click or tap a node to select or deselect it.

- **Move:** drag a node with the left mouse button, or a selected node with one finger. Every lift ending there is rebuilt and every slope through it re-routed, harder only where its own difficulty no longer reaches; a slope that can no longer descend there stays as it was and detaches. A drop near another node or slope snaps there.
- **🔗 Merge:** select two or more nodes to make them one at their median position, with no question asked, as ↩️ Undo takes it back. What can no longer exist goes first, a slope's stretch between two of them, which would make a loop, a lift between two of them and a lift that cannot be built there; then each node moves there as a drag moves it, so a slope that cannot follow stays where it was. Only nodes too far apart to be one place are refused.
- **🗑️ Delete node(s):** after you confirm, the nodes go with every lift that has a station there and, of a slope that starts or ends there, its segment there; a slope that runs through a node keeps its line, so a node you added on a slope goes again without changing it. A delete is never refused.
- **✂️ Cut:** select two neighbouring nodes to remove every slope segment between them, with no question asked, as ↩️ Undo takes it back.
- **Add a node:** with no node selected, click a slope to add a node there.

Merge, Delete node(s) and Cut take their nodes out of the selection at once, so you select the next nodes while the planner works.

### 🤝 Connecting resorts

1. Click **🤝 Connect**.
2. **Click around the resorts and the terrain between them**; **double-click** closes the lasso.
3. A progress bar runs, and the proposals are there within Connect's fixed time limit.

Every resort with a station or slope end inside the lasso is joined, one proposal per pair, browsed and accepted as extensions are below. A connection:

- **is skied both ways:** every new lift has its own slope back to its bottom and further slopes carry you where no lift is needed, so you never ride a lift down; no proposed slope needs pushing;
- **uses the fewest lifts:** among those, it prefers a crossing on blue and red, black only as an extra slope, then the least to build;
- **uses real ropeways:** a chairlift or a gondola, and an aerial tram only where neither fits; a gondola whose final line fits a real 3S lift better becomes a 3S lift;
- **stands inside the lasso:** every new station and slope lies inside it, while a lift's straight line may cross outside it, as across the gap of a C-shaped lasso;
- **tops out where the slopes part** and climbs no higher, **shares stations** close by, and opens a blue or red slope down every other side of each new top where the terrain allows one.

Only where no chain of lifts with their own slopes fits inside the lasso, as where rock walls leave no slope, does the planner join the resorts by gondolas or aerial trams you also ride down, marked ⚠️ in the right panel.
The panel says so when the lasso holds fewer than two resorts, or is too small for even such a gondola.

Each example lasso is a box around a top station of each resort; the first picture shows the proposal, the second the design once it is accepted.

![Ischgl and Scuol: the proposal](images/connect-ischgl-scuol-proposals.jpg)

![Ischgl and Scuol joined](images/connect-ischgl-scuol.jpg)

*Ischgl and Scuol joined by gondolas, each with its own slope.*

![Ski Arlberg and Kappl: the proposal](images/connect-arlberg-kappl-proposals.jpg)

![Ski Arlberg and Kappl joined](images/connect-arlberg-kappl.jpg)

*Ski Arlberg and Kappl joined over the Rossfallscharte saddle.*

![See and Serfaus Fiss Ladis: the proposal](images/connect-see-serfaus-proposals.jpg)

![See and Serfaus Fiss Ladis joined](images/connect-see-serfaus.jpg)

*See and Serfaus Fiss Ladis joined below the Furgler by a chairlift and a gondola with their blue and red runs.*

![The Zugspitze and Ehrwald: the proposal](images/connect-zugspitze-ehrwald-proposals.jpg)

![The Zugspitze and Ehrwald joined](images/connect-zugspitze-ehrwald.jpg)

*The Zugspitze and Ehrwald, where rock walls leave no slope, joined by lifts you also ride down.*

### 🪄 Extending a resort

![Drawing the extension lasso](images/extend-lasso.jpg)

*A lasso along the ridges of the Fimbatal, closed by a double-click.*

1. Click **🪄 Extend**.
2. **Click around the terrain** to open up; **double-click** closes the lasso.
3. A progress bar runs stage by stage, and a valley the size of the Fimbatal is planned within Extend's fixed time limit; meanwhile you can move the map.

![Extension proposals](images/extend-fimbatal-proposals.jpg)

*The dashed proposals of the Fimbatal lasso, the first one shown in the right panel.*

Proposals appear **dashed**, those opening the most new terrain for their lift length first, each a lift with its own slope and further slopes from its top, as many lifts as real resorts hold on that much terrain.
A proposed lift is a straight line between its stations; its pylons are laid out when you accept it.
The panel shows one proposal at a time, browsed with **◀ ▶**; if nothing fits, it says **No valid extension in this area**, and a lasso too large to plan, or with a point where the terrain holds no height, is refused.

- **🎯 Centre** flies the map to the shown proposal so all its slopes and lifts fill the free part of the screen.
- **✅ Accept** turns the shown proposal, with the proposals it builds on, into normal slopes and lifts; any proposal can be accepted first.
- **🗑️ Discard** drops the shown proposal and those built on it, without asking.
- **✖️ Close**, the tool's button again or another tool's button leaves the tool and discards every proposal still open, without asking; no undo brings them back.

Every proposal keeps the guarantees of a connection, stays inside the lasso with its lift lines too, and also:

- **climbs like real lifts:** no top behind a summit, no dip on the way up and no lift closer beside another than real lifts stand;
- **leads somewhere:** every top offers a second way on besides its own slope, and is reached from the resort on lifts and blue and red slopes;
- **joins the slopes beside it,** and slopes that would run side by side become one piste that splits where they part;
- **keeps every resort connected:** it cuts no connection and never joins two resorts, which is 🤝 Connect's job.

A proposal that uses another's stations, or reaches the resort only through it, builds on it: accepting it accepts that one with it, and discarding that one discards it too.
Proposals stay until you accept or discard them, draw a new lasso or leave the tool; an edit that touches where a proposal attaches discards it, without asking.
While the tool is open, ↩️ Undo brings back the proposals open before the step it undoes, and an accept is one undo step with every proposal accepted with it.

![Flumserberg: the proposals](images/extend-flumserberg-proposals.jpg)

![Flumserberg extended onto the Spitzmeilen plateau](images/extend-flumserberg.jpg)

*Flumserberg's proposals over the Spitzmeilen plateau, and the design after accepting them all.*

### 🧭 Route planner

![Route planner](images/route-planner.jpg)

*A route across two joined resorts, drawn as a wide cyan line and listed leg by leg.*

1. Click **🧭 Route planner**.
2. Click a **start node** and a different **end node**; a straight line runs from the start to the mouse, and nothing is planned before the end click.
3. The best routes appear for each **maximum difficulty** (🔵 🔴 ⚫), opening at the easiest one that holds a route, and are browsed with **◀ ▶**; once routes show, ▴ in the card's head folds it to its head, so the route shows with the map free, and ▾ opens it again:

| Criterion | Colour | Picks the route with |
|---|---|---|
| **Fewest lifts** | Cyan | the fewest lift rides, then the least distance |
| **Shortest slope** | Gold | the least distance, never riding a lift down where it could ski, then the gentlest descent |

"Max red" uses only blue and red slopes; a route skis every slope downhill only and rides a lift down only where it rides down.
A metre walked weighs more than a metre skied, uphill and downhill alike.
The panel lists the route leg by leg: lifts by type and name, a ride down as **(down)**, and slopes by name and colour; walks are never listed. When no route exists, the panel says why.

## 🏂 Skiing

![Skiing the Fimbatal extension](images/ski-fimbatal.jpg)

*Skiing the design 🪄 Extend built in the Fimbatal, from the top of one of its new lifts.*

### Starting

1. Click **🏂 Ski Mode**.
2. Click a **node**: the guest starts there, facing down the first slope that leaves it. A loading card with a real progress bar covers the start while the scene loads; until then the guest and every lift stand still. The menu folds to its title, so it never covers the skiing; ▾ opens it, and leaving the mode opens it again.
3. Ski anywhere on the loaded terrain, on and off the slopes, and board a lift by choice near one of its stations.

Click another node to start again there.
Leaving the mode, by **✖️ Close**, its button again, another tool or any other action such as a search, a load or an undo, shows the map where the guest was last; the guest view never changes the design.

### Controls

| Control | Keyboard | Touch screen |
|---|---|---|
| Turn left or right | **A** and **D**, or **←** and **→** | **◀** and **▶** |
| Push off with one press, or hold to tuck | **W** or **↑** | **▲** |
| Brake to a stop in a wedge | **S** or **↓** | **▼** |
| Look around the guest | Drag the map with the mouse | Drag the map with a finger |
| Zoom the view in and out | The wheel or a trackpad scroll | Pinch with two fingers |
| Fly over the map, and land again | The **space bar** twice, or the **Fly** switch | The **Fly** switch |
| Climb straight up while flying | Hold the **space bar** | — |
| Board a lift or pass through a tunnel | Its number key **1** to **9** | Its button |
| Simulation speed one stop down or up | **−** and **+** (or **=**, + unshifted), or the speed slider | The speed slider |

The keys steer the guest at all times in the 3D view, even while the speed slider or the Fly switch has the focus.
The on-screen controls always show, on every device: the arrows sit at the left like a keyboard's arrow keys, **▲** above **◀**, **▼** and **▶**, and the speed slider stands at the right.
No panel covers them, and on a touch screen the page never zooms or scrolls: a pinch zooms only the view.

- **Zoom:** every entry starts at the middle zoom, and the guest always shows at its true size.
- **Speed slider:** every entry starts at **×1**, real time; the slider has evenly spaced stops and its label shows the one set, and the slowest, **×0**, pauses the guest and every lift while you still look around and fly.

### The panel

The 🏂 Ski Mode card names what the guest does now, with its speed and elevation: the slope it skis or **Off-piste**, the lift it rides and its direction, **Flying over the map** or **Falling to the snow**.
In the 3D view it adds:

- **Fly**, a switch at its bottom that is on while the guest flies: flipped, it starts or ends a flight, as the space bar pressed twice does, which flips it too;
- **▴** beside ✖️ Close, which folds the card to its head, the Fly switch with it, just as the menu's **▴** folds the menu, and **▾**, which opens it again; every entry starts unfolded.

On an upright phone the view frames the guest in the room the menu, the card and the controls leave free, so no panel covers the guest or the controls.

The map shows the credits; the scene, which shows no map, shows none.

### Skiing and flying

- The guest keeps its heading and never turns on its own; left and right turn it on the spot when standing and in a wider carve the faster it runs, a press as far at every simulation speed as at real time.
- It speeds up downhill and slows uphill, where it stops rather than climbs.
- While it skis, the panel writes its run in the run's colour and, on the stretch above a junction with a signpost, shows that sign as a little sign: how far it stands, and on each side its run and the first few of the boards under it; past the junction or off the pistes it shows none.
- One forward press is a skating push that brings a slower guest straight to a brisk skating speed and leaves a faster one as it is, enough for level ground and out of a hollow; held, forward tucks for speed downhill, faster on red or black than on blue.
- Backward brakes to a stop in a wedge, even on the steepest slope.
- Looking around and zooming never turn the guest and work while riding too; the camera follows behind and keeps the angle and distance you set.
- **Flying:** the guest rises a little above where it was, from the snow or from a lift, its skis held beside it, and leans forward, head down, the way it flies. Left and right turn it, forward and backward fly it along its heading, climbing as you look up and diving as you look down, never below the ground, and holding the space bar climbs it straight up, on a keyboard only. A single press never flies; when the flight ends the guest falls to the snow as fast as a real fall and skis on from where it lands.

### Riding lifts

![Boarding at the Seeben bottom station](images/ski-boarding.jpg)

*Near the Seeben bottom station the numbered buttons list every lift to board there, closest first.*

- Near a station, numbered buttons list up to nine lifts to board there, each with its name, direction (↑ or ↓) and distance to its own station.
- First, highlighted, come the rides the design allows: every lift up from its bottom station, a lift that rides down also down from its top, and a tunnel near its portal. Then, as plain buttons, come the other lifts down from their tops, as a guest may ride any lift down. Each group is listed closest first, and the numbers run on through both.
- A button or its number key boards the lift: the guest waits for its carrier, rides to the other station and stands on the snow where its carrier sets it down, facing the way the lift carried it. In a gondola, a 3S lift or an aerial tram it holds its skis upright beside it; on a chairlift or a surface lift it keeps them on.
- While the guest waits and rides, the panel counts down in whole seconds of simulation time, held at **×0**: **Departs in** to the pick-up by the next carrier, or an aerial tram cabin's departure, then **Arrives in** to the other station.
- At a tunnel's portal, an arch in the rock, **Tunnel to the other portal** shows the tunnel's length and takes the guest through, facing out along the run.

![Riding the Seeben chairlift](images/ski-chairlift.jpg)

*Riding the Seeben chairlift, the panel counting down to the top station.*

### The scene

![Flying over the Seebenalp](images/ski-flying.jpg)

*Flying over the Seebenalp: the forest of the real landscape, the Seeben chairlift with its chairs and the lifts on the slopes beyond.*

- The map becomes a snow scene of the design: pistes at their real width on groomed snow, with edge poles, some of them carrying its run's name, and every lift with its stations, towers, rope and moving carriers, its stations carrying its name.
- A signpost stands at every fork, right where its two runs split at their edges and read looking halfway between them, and none where another piste or a station fills the split: each side's top board names the run it branches onto in that run's colour, and the boards below list the nearest lifts that run leads to, a lift both runs lead to only under the run with the shorter way.
- Only the scene draws the forests and lakes OpenStreetMap maps: trees on the mapped forest, flat lakes on the mapped water, rocks and small bushes on open ground, bare rock on steep faces, and snow cannons beside the pistes. Nothing stands on a piste or in a lift's lane, and the scene draws no buildings or roads.
- The ground is graded as built: each piste lies level across with cut and fill banks, stations and tunnel portals stand on level platforms, and every surface lift has a groomed track up its line.
- Names the planner gives new lifts and slopes appear as soon as they arrive.

## Menu controls

| Control | Action |
|---|---|
| 🔍 **Search** | Load a resort |
| ⛷️ **Slope** | Sketch a new slope |
| 🎿 💺 🚡 🚟 🚠 | Place a lift of that type, or change the selected lift's type |
| 🔗 **Node** | Move, merge, delete, cut and add nodes |
| 🤝 **Connect** | Join resorts inside a lasso |
| 🪄 **Extend** | Get proposals inside a lasso |
| ↩️ **Undo** | Reverse the last change |
| 🏂 **Ski Mode** | Ski the resort as a guest |
| 🧭 **Route planner** | Find routes between two nodes |
| 💾 **Save** | Download your design as a file for another browser or device |
| 📂 **Load** | Open a saved design, replacing the current one after you confirm |
| 🗑️ **Clear** | Empty the app, the kept design too, after you confirm |

The active tool's button is highlighted; ✖️ Close in its card, its button again or another tool's button leaves it.
A loaded design reloads its resorts and terrain and finds each real object again, so edits survive data releases.
Where local storage has no room for a very large design, the right panel says so after each change and a reload restores the last design that fitted; save such a design as a file.

## When something goes wrong

![Crash screen](images/crash.png)

*The crash screen naming what failed, with its Reload and Start empty buttons.*

When the planner cannot do what you asked, nothing changes and the right panel says why.
Only inconsistent data, a download that fails for good, a design file that does not match the format or an internal error stops the app with a **full-screen message**: **Reload** restarts it with the kept design, and **🗑️ Start empty** clears that design first, after you confirm, so a kept design that cannot load never locks the app; your saved file is untouched.
Gaps in the real map data are no errors and show as object warnings.
