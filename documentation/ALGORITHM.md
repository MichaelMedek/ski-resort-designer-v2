# 🏔️ Algorithms: Ski Resort Designer v2

The mathematical theory of the planner: terrain, slope routing, difficulty, width, lifts and pylons, connectivity, capacity, automatic extension and connection, and their validation.

**Provenance tags.** Every constant carries exactly one tag, and every planning value is learned (LRN) or derived from engineering, norms and theory (ENG, W). A learned or measured quantity is stated by its symbol and the statistic that defines it, never by its value.

| Tag | Meaning |
|---|---|
| ENG | Established ski-area engineering design value or exact geometry |
| LRN | Learned from the real Alpine learning resorts (*Learning from real resorts*) |
| W | Literature or norm, listed in *References* |
| MEAS | Measured on the held-out validation set (*Validation*) |
| CHOICE | Protocol value of the learning and validation experiment, never a planning value (*Protocol register*) |

## Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $`\lambda, \varphi`$ | Longitude, latitude | ° |
| $`x, y`$ | Local east/north coordinates | m |
| $`z`$ | Elevation | m |
| $`S`$ | Terrain steepness $`100\,\lVert\nabla z\rVert`$ | % |
| $`g`$ | Along-track grade (positive = downhill) | % |
| $`c`$ | Cross-slope perpendicular to travel | % |
| $`L`$ | Horizontal length | m |
| $`Q`$ | Lift capacity | persons per hour (pph) |
| $`n`$ | Persons per carrier (hanger, chair or cabin) | — |
| $`W`$ | Slope width | m |
| $`\kappa`$ | Run class (blue, red, black) | — |

Grades are percentages, $`100\%`$ being $`45°`$.
A **run** is a directed polyline $`\mathbf{p}_0, \dots, \mathbf{p}_n`$ in the plane with a class; a **lift** is a directed straight segment between two stations with a type.

## Terrain model

### Elevation grid

Terrain is a geographic elevation grid $`z_{i,j}`$ with square cells of side $`\Delta_{\text{cell}}`$ in arc-seconds, the published spacing of the product (W EuroDEM), and an upper-left tie point $`(X_0, Y_0)`$ in arc-seconds read from the grid.
A geographic point maps to fractional grid coordinates by $`\text{col} = \frac{3600\,\lambda - X_0}{\Delta_{\text{cell}}}, \qquad \text{row} = \frac{Y_0 - 3600\,\varphi}{\Delta_{\text{cell}}}`$.

### Bilinear interpolation

Elevation is interpolated **bilinearly on cell centres**, since nearest-cell lookup would terrace a finer routing grid (W bilinear interpolation).
With $`u = \text{col} - \tfrac12`$, $`v = \text{row} - \tfrac12`$, $`i = \lfloor v \rfloor`$, $`j = \lfloor u \rfloor`$, $`\xi = u - j`$ and $`\eta = v - i`$:

```math
z = (1-\xi)(1-\eta)\,z_{i,j} + \xi(1-\eta)\,z_{i,j+1} + (1-\xi)\eta\,z_{i+1,j} + \xi\eta\,z_{i+1,j+1}
```

**Domain.** $`z`$ is defined only where all four cells are known and undefined elsewhere; clamping to the edge would create plateaus a least-cost router exploits.

### Local metric frame

Around a reference point $`(\lambda_0, \varphi_0)`$, the equirectangular approximation with $`M`$ metres per degree of arc (W equirectangular approximation) gives $`x = M \cos\varphi_0 \cdot (\lambda - \lambda_0), \qquad y = M \cdot (\varphi - \varphi_0)`$.

Planning grids are regular in this frame: the routing step $`h`$, and $`2h`$ for extension fields.
The routing step is the step ceiling $`h_1`$ when every learning run routed at the step floor $`h_0`$ is routed at $`h_1`$ too, its class within one boundary of its class at $`h_0`$, and $`h_0`$ otherwise (LRN, fitted with the router weights, *Completing the calibration*).
Both bounds sample one post spacing twice (CHOICE protocol): with $`d_y = M\,\Delta_{\text{cell}} / 3600`$ the north–south post spacing in metres and $`\varphi_N`$ the northern edge of the coverage, where the east–west spacing $`d_y \cos\varphi`$ is finest, $`h_0 = \tfrac12\, d_y \cos\varphi_N, \qquad h_1 = \tfrac12\, d_y`$.

Both lie below every post spacing, so neither aliases relief the posts hold (W sampling theorem); no step is exact, since a sampled profile cuts across the slope breaks of the bilinear surface by up to $`h\,\Delta s / 4`$ for a slope break $`\Delta s`$.

### Gradient, fall line, along-grade and cross-slope

Central differences on a grid of spacing $`h = h_1 / 2`$ give $`\nabla z = (\partial_x z, \partial_y z)`$ (W Zevenbergen & Thorne 1987); bilinear interpolation already smooths the cell noise, so Horn's 3 × 3 stencil is not needed (W Horn 1981). Steepness and fall line are $`S = 100\,\lVert\nabla z\rVert, \qquad \theta_{\text{fall}} = \mathop{\mathrm{atan2}}\!\left(-\partial_x z,\; -\partial_y z\right) \quad (0° = \text{north})`$.

For travel along a unit vector $`\hat{u}`$, the **along-grade** and **cross-slope** are $`g = -100\,\nabla z \cdot \hat{u}, \qquad c = \sqrt{S^2 - g^2}`$.
With traverse angle $`\theta`$ off the fall line, $`g = S\cos\theta`$ and $`c = S\sin\theta`$, so a target grade $`t < S`$ needs $`\theta = \arccos(t/S)`$ and leaves a cross-slope $`\sqrt{S^2 - t^2}`$ to be graded away.

## Learning from real resorts

All learned values are order statistics of the real lifts and runs of the $`N_{\text{learn}}`$ **largest non-overlapping Alpine domains** (CHOICE), draped on the terrain.
Domains are taken in order of descending piste length and kept if their country is AT, CH, FR, IT, DE or SI, their centre lies in the learning centre window of longitude and latitude, they have at least the piste length $`L_{\text{learn}}`$, their bounding box lies in the learning box of longitude and latitude, they are no umbrella pass (Dolomiti Superski, Ski amadé), and at least the share $`u_{\text{learn}}`$ of their features are not yet taken by an earlier domain (CHOICE).
The validation resorts share no feature with them, and no learned value reads a feature of theirs.
A feature is identified by its kind, base id and geometry: a feature several domains hold enters every per-feature statistic once, and a relationship (a nearest distance, two lifts side by side) is taken over the union of the domains holding it, so no learned value depends on the order of the domains.

### Sample of meaningful runs

Every operating, confirmed downhill piste is a real run, except connectors and ski paths by name or use, and runs shorter than the long window $`w_{\text{long}}`$, which have no steepest long window of their own (ENG, *Polyline geometry*, *Difficulty classification*).
Learning reads raw data only, so a piste mapped again (*Imported runs and nodes*) is read as the data holds it: which pistes are mapped again depends on the learned merge distance $`d_{\text{merge}}`$, and no learned value decides what learning reads.
Each run is oriented by the rule of *Imported runs and nodes*, whose height tolerance $`\varepsilon_z`$ is learned first, and resampled at $`h_1`$.
A measurement that is no number breaks the learning; an infinite one lies beyond every percentile.

### Learned run rules

Per class $`\kappa`$, over the kept real runs labelled $`\kappa`$, with grades in % (LRN; steep100 and steep300 are defined in *Polyline geometry*):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`t_\kappa`$ | Along-grade target | p50 of the along-grade of all resampled segments |
| $`\text{cap100}_\kappa`$ | Short-window cap | p75 of steep100 |
| $`\text{cap300}_\kappa`$ | Long-window cap | $`\min(\text{p75 of steep300},\ b_\kappa)`$ |
| $`c_{\text{ok},\kappa}`$ / $`c_{\max,\kappa}`$ | Cross-slope ok / max | p50 / p90 of the cross-slope of all resampled points |

### Aspect weights

The weight of each compass sector $`d \in \{\text{N}, \text{NE}, \dots, \text{NW}\}`$ is the frequency $`n_d`$ of fall-line bearings of real run points in it over that of the most frequent sector (LRN); north-facing terrain is a snow-reliability option for new ski terrain (W Mitterwallner et al. 2024).

```math
\alpha_d = \frac{n_d}{\max_{d'} n_{d'}}
```

### Learned lift rules

Per lift type $`\tau`$ (*Types*), over the real lifts of that type (LRN):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`[L_{p10}, L_{p90}]_\tau`$, $`[i_{p10}, i_{p90}]_\tau`$, $`[v_{p10}, v_{p90}]_\tau`$ | Typical range | p10–p90 of horizontal length, inclination (vertical ÷ length, %) and vertical |
| $`[L_{p1}, L_{p99}]_\tau`$, $`[i_{p1}, i_{p99}]_\tau`$, $`[v_{p1}, v_{p99}]_\tau`$ | Extreme range | p1–p99 of the same; for a generatable type read off $`F_{f,\tau}`$ |
| $`F_{f,\tau}`$ | Commonness distribution | every whole percentile of each line measure $`f`$ of the generatable types: length, inclination, vertical, steepness at the top and the bottom station, top elevation and profile sag (*Commonness of a lift line*) |
| $`X_\tau`$ | Joint line sample | every real lift of a generatable type as the point $`(\ln L, v)`$ (*Type posterior*) |
| $`o_{\max,\tau}`$ / $`\bar c_\tau`$ | Line climb | p95 of the overshoot and of the counter-descent (*Line of a generated lift*) |
| $`Q_{p50}`$ | Capacity | median of the published capacity of a circulating type; an aerial tram has none, as its published data is never read |
| $`\pi_\tau`$ | Type mix | share of the type among real chairlifts, gondolas and aerial trams, the generatable types |
| $`d_{\text{opp}}`$ / $`d_{\text{par}}`$ | Side-by-side gaps | p5 of the mean common-stretch separation to the nearest other lift running the other / the same way (*Line of a generated lift*) |
| $`r_{\text{serve}}`$ | Serving radius | median distance from a skiable cell to the nearest run of its domain; the skiable cells of a domain are the cells of the convex hull of its lifts and runs that the run fields of the admitted classes reach from them in either direction, and a domain whose hull exceeds a lasso's planning budget is left out |
| $`\nu_{\text{run}}`$ | Run length per lift length | median over the same domains of run length over the length of their generatable lifts |
| $`n_{\text{lift}}`$ | Lifts per skiable area | median over the same domains of their generatable lifts per area of skiable cells |

### Design patterns

Each learning domain is imported as a design and its directed graph built (*Directed graph*); $`\mathcal{B}`$ is its set of black runs.
A skier **reaches on skis** what runs and walks lead to, and a skier **without black** also rides lifts up and skis no run of $`\mathcal{B}`$.
The runs a lift's top **serves** leave a place the skier walks to from the top. A lift holds any of four **purposes**:

- **repeat**: the runs its top serves that lead back to its own bottom on skis hold at least two classes;
- **connect**: its top reaches the bottom of another lift on skis;
- **summit**: no ground within $`d_{\text{link}}`$ of its top (*Walks*) lies higher than $`z_{\text{top}} + \varepsilon_z`$;
- **valley**: no ground within $`d_{\text{link}}`$ of its bottom lies lower than $`z_{\text{bottom}} - \varepsilon_z`$.

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`\beta_P`$ | Purpose weight | for each set $`P`$ of purposes, the number of real generatable lifts holding exactly $`P`$ plus one (W Laplace's rule of succession), over the largest such number, so $`\beta_P \in (0, 1]`$ |
| $`n_{\text{cls}}`$ | Classes per top | median number of classes among the runs a real top serves |

### Height tolerance

For a run or lift end point $`\mathbf{p}`$ with nearest grid post $`\mathbf{q}`$, at most half a cell away on each axis, $`e(\mathbf{p}) = \lvert z(\mathbf{p}) - z_{\mathbf{q}} \rvert, \qquad \varepsilon_z = \mathop{\mathrm{p95}}\, e \quad \text{(LRN: over the end points of all real runs and lifts)}`$.

$`e`$ is the height uncertainty of a place known only to the resolution of the grid, not a vertical error of the terrain: on an exact inclined plane $`e = \lvert \nabla z \cdot (\mathbf{p} - \mathbf{q}) \rvert > 0`$.
A walk other than a completing transfer climbs at most $`\varepsilon_z`$ (*Walks*).

### Completing the calibration

The routing step of *Local metric frame* and the router weights and grade-term constants of *Edge cost* are **fitted** on the learning set; every other LRN or ENG value is an order statistic of real runs and lifts or a function of other values.
The over-cap and below-flat grade terms have a single coefficient each, per squared percentage point, since a weight and a scale enter only as their ratio $`w / s^2`$.
Every parameter vector, published or a candidate of the fit, is completed in dependency order: first the values that depend only on real runs and lifts and on the routing step (flat grade, corridor, turn limit, lift layout distances), then those that read other calibrated values (the route budget, the escalation count of *Penalty escalation for the long-window cap*).

## Polyline geometry

- **Resample and drape.** Planned and imported runs are resampled at the routing step and draped by *Bilinear interpolation*.
- **Same object.** A stored line and a line of the data are one object when their symmetric Hausdorff distance is at most $`\tau = h/2 + d_{\text{chain}}`$: resampling moves no point farther than $`h/2`$, and the data chains the parts of one feature within its endpoint chaining tolerance $`d_{\text{chain}}`$ (ENG). Stored and data objects of one kind are paired one to one by the assignment that matches the most pairs at the least total distance (W Kuhn 1955).
- **Steepest window.** For a draped polyline with cumulative distance $`s`$ and window length $`w`$, $`S_{\max}(w) = \max_{s_0} \; 100 \cdot \frac{z(s_0) - z(s_0 + w)}{w}`$ is exact over the starts $`s_0 \in \{s_i\} \cup \{s_i - w\}`$ inside $`[0, s_n - w]`$, since the drop is piecewise linear in $`s_0`$ and bends only at vertices. steep100 and steep300 are $`S_{\max}`$ at the short window $`w = w_{\text{short}}`$ and at the long window $`w = w_{\text{long}}`$ (ENG).
- **Chaikin smoothing** (W Chaikin 1974). Each edge $`P_iP_{i+1}`$ becomes $`Q_i = \tfrac34 P_i + \tfrac14 P_{i+1}`$ and $`R_i = \tfrac14 P_i + \tfrac34 P_{i+1}`$, endpoints kept, in $`n_{\text{Ch}}`$ passes (W, same source).
- **Point in polygon.** A cell lies inside a polygon iff a ray from it crosses the boundary an odd number of times.

## Sketch → slope routing

The router turns a sketch into **one** realistic descending run near it; the sketch is a soft corridor, not waypoints.

### State graph

- The grid is the lattice of step $`h`$ within $`W_c = \mathop{\mathrm{clip}}(\sigma\,L_{\text{sketch}},\ \sigma L_1,\ \sigma L_{99})`$ of the sketch (LRN: $`\sigma`$ is the p99 over real learning runs of the largest distance from the straight line between their ends per metre of their sketch of $`n_{\text{sk}}`$ points, and $`L_1`$, $`L_{99}`$ the p1 and p99 sketch lengths; $`n_{\text{sk}}`$ is the sketch size the router is fitted and its corridor learned on, CHOICE).
- With $`R = W_c + \sqrt 2\,h`$, the $`n`$ corridor cells satisfy $`n h^2 \le 2RL + \pi R^2`$, and with $`k`$ turns per cell the graph holds at most $`nk`$ edges; a sketch is routed when this bound is at most the **route budget** $`E_{\max}`$, the bound of the longest real learning run's sketch (LRN).
- States are (cell × 16 headings) plus a start state; moves are the 8 king and 8 knight steps.
- A turn of more than $`\delta_{\max}`$ per step is forbidden (LRN: p99 turn between consecutive routing steps of real learning runs); a lattice turn $`\delta`$ counts as $`\delta - \arctan\tfrac12`$, the smallest real turn it represents, $`\arctan\tfrac12`$ being the widest gap between neighbouring headings (ENG).
- The run is the least-cost path (W Dijkstra 1959).

### Edge cost

For a move of length $`\Delta s`$ with along-grade $`g`$, cross-slope $`c`$, distance $`d`$ to the sketch, backtracking indicator $`b`$ and heading change $`\Delta\theta`$:

```math
\text{cost} = \Delta s\left[1 + w_g P_g(g) + w_x\,P_x(c) + w_e\,e_\kappa(c) + w_d\left(\frac{d}{W_c}\right)^2 + w_b\,b\right] + w_\theta\,h\left(\frac{16\,\Delta\theta}{360°}\right)^2
```

with $`w_g = 1`$ initially and $`360° / 16`$ the mean spacing of the 16 headings.
The weights $`w_x`$, $`w_e`$, $`w_d`$, $`w_b`$, $`w_\theta`$ come from a coordinate search (factors ½ and 2 over $`n_{\text{pass}}`$ passes, CHOICE) that makes re-routed learning runs most like the real ones without routing fewer within their cap (LRN). It minimises the sum of three terms, each relative to its start value: the median distance between re-routed and real runs, the mean gap of their mean absolute cross-slopes, and the mean gap of their earthwork-equivalent lengths $`L_e`$ (*Earthwork*).
Every candidate is evaluated as the complete parameter vector it would be published as, and the routing step and the weights are fitted in turn until the step the weights choose is the step they were fitted at; the search, the resolution study and the report use disjoint random samples of learning runs (CHOICE).

**Grade term** around the class target $`t`$ and cap $`\bar g = \text{cap100}`$, with constants $`a_0, \dots, a_5`$ (LRN, the same search) and the flat grade $`g_f`$ (LRN: p5 along-grade of real learning runs):

```math
P_g(g) =
\begin{cases}
a_0 + a_1\lvert g\rvert & g < 0 \quad \text{(uphill)}
\\ a_2\left(\dfrac{t - g}{t}\right)^2 + F(g) & 0 \le g < t
\\ a_3\left(\dfrac{g - t}{\bar g - t}\right)^2 + F(g) & t \le g \le \bar g
\\ a_3 + a_4\,(g - \bar g)^2 & g > \bar g
\end{cases}
\qquad
F(g) = a_5 \max\!\left(0, g_f - g\right)^2
```

$`P_g`$ is continuous at $`\bar g`$, minimal at $`t`$ and jumps at $`g = 0`$ by design: a quadratic deviation cost with an against-direction penalty (W Tobler 1993, Alberti 2019).

**Cross-slope term** with the learned tolerances (W ÖNORM S 4611 and SKUS RABU limit cross-slope too): $`P_x(c) = \max\!\left(0,\ \frac{c - c_{\text{ok}}}{c_{\max} - c_{\text{ok}}}\right)^2`$.

**Earthwork term.** $`e_\kappa(c)`$ is the excavation beyond the class's cut limit in metres of normally graded piste per metre (*Earthwork*), zero wherever the narrowest piste keeps within the limit.

### Penalty escalation for the long-window cap

An edge cost cannot see a long window, so while the path has steep300 > cap300, $`w_g \leftarrow 2w_g`$ and the search runs again (W exterior penalty method; doubling as in exponential search, W Bentley and Yao 1976).
Doubling stops at the escalation count $`n_{\text{esc}} = \min\{n : a_3\,2^n > 1 + w_x + w_d + w_b\}`$ (LRN, derived from the fitted weights), a heuristic rule that guarantees no path within the cap.
If the last escalation misses the cap, the class is refused and the refusal reports the smallest steep300 found next to cap300.

Each escalated search is bounded by the cost $`U`$ of the previous path at the doubled weight, and the first by exponential search from $`U_0 = \max(\lVert x_{\text{end}} - x_{\text{start}} \rVert, h)`$, since every edge costs at least its length (ENG, exact): a search bounded by $`U \ge d^*`$ returns the unbounded search's path, and beyond the sum of all edge costs it runs unbounded, so an unsettled end is unreachable.

### Post-processing

The path is smoothed by $`n_{\text{Ch}}`$ Chaikin passes, resampled at $`h`$ and draped; its drop must be positive, and a generated run must glide (*Glide*). A climb refuses no line by itself; the uphill grade term makes it costly.

### Glide

Along a line with horizontal steps $`\Delta s_i`$, height changes $`\Delta z_i`$ and slope lengths $`L_i = \sqrt{\Delta s_i^2 + \Delta z_i^2}`$, the energy head $`\eta = v^2 / 2g`$ of a skier of mass $`m`$ with ski–snow friction $`\mu`$ and air drag obeys, exactly over each step,

```math
\frac{d\eta}{d\ell} = a_i - \beta\,\eta, \qquad a_i = \frac{-\Delta z_i - \mu\,\Delta s_i}{L_i}, \qquad \beta = \frac{\rho\, c_D A}{m}, \qquad \eta(\ell) = \frac{a_i}{\beta} + \Big(\eta_0 - \frac{a_i}{\beta}\Big) e^{-\beta \ell}
```

Skiers brake to their cruising speed $`v_c`$, so $`\eta \leftarrow \min(\eta, \eta_c)`$ with $`\eta_c = v_c^2 / 2g`$.
A run is entered with the head of its start node: zero at a lift top and at a node no run reaches, and otherwise the best head $`\eta(u) = \max_r \eta_r(u)`$ of the runs passing or ending at $`u`$, between two vertices the lower of their heads; the heads take at most as many passes as runs share nodes with a run, so runs elsewhere never change them.
Where the head of a step with $`a_i < 0`$ reaches 0 after $`\ell_0 = \beta^{-1} \ln\!\big((a_i - \beta\eta_0) / a_i\big)`$, the skier pushes $`-a_i`$ per metre, and the **push** is $`P = \sum_{i:\ \eta \text{ reaches } 0} -a_i\,(L_i - \ell_0), \qquad \text{the run glides} \iff P \le \varepsilon_z`$ in metres of head; a push within $`\varepsilon_z`$ cannot be told from a glide.
Every generated run glides from its start node's head (physical rule, *Run gates*); routing holds a line to the glide rule at the entry head $`\eta_c`$ and escalates the grade weight while it does not glide, as for the cap.
A sketched run is never refused for its push and **needs pushing** where $`P > \varepsilon_z`$; a real run on its mapped line, each end within $`d_{\text{link}} + \tau`$ of the imported line and every other vertex either within $`\tau`$ (*Same object*) of the imported line, in order along it within $`\tau`$, a chain vertex a meeting led through a node beside it within $`d_{\text{merge}} + \tau`$ (*Junctions*), or, before the first and after the last such vertex, on a stretch carried on to a station within $`d_{\text{link}} + \tau`$ of the imported line carried straight on to the two ends, is skied as mapped, and held to the push like a sketched run once an edit changes its line.
The imported line of a run joined at pass-through nodes is its pieces' imported lines in skiing order (*Pass-through nodes*).

| Symbol | Meaning | Source |
|---|---|---|
| $`\mu`$ | ski–snow friction | the high end of the range for alpine skis on winter snow (W Wolfsperger, Meyer and Gilgien 2021) |
| $`c_D A`$ | drag area of a skier | the representative wind-tunnel drag area of its skiers (W, same study) |
| $`\rho`$ | air density | the representative air density at ski-area altitude (W, same study) |
| $`m`$ | skier mass | the representative skier mass (W, same study) |
| $`v_c`$ | cruising speed | the mean speed of skiers on alpine slopes (W Shealy, Ettlinger and Johnson 2005) |
| $`g`$ | gravity | standard gravity (ENG) |

- **Glide factor** (definition). $`\gamma = e^{-P/\varepsilon_z}`$, and the deficit is $`1 - \gamma`$; it ranks lines in *Connecting resorts* and *Lift and system* without a chosen weight.
- **Energy bound** (definition). A run is entered with at most $`\eta_c`$ and loses at least $`\mu`$ of head per horizontal metre, so $`P \ge \mu\,d - \Delta z - \eta_c`$ for ends $`d`$ apart dropping $`\Delta z`$: two points with $`\Delta z + \varepsilon_z + \eta_c < \mu\,d`$ hold no run that glides.
- **Validation.** The share of real learning runs, re-routed along their own lines, whose push exceeds $`\varepsilon_z`$ (MEAS).

### Automatic difficulty

The class is not an input. For each class $`\kappa`$ the router returns $`r_\kappa`$; with $`K`$ the classes whose routing meets its cap and $`D_\kappa`$ the mean deviation of $`r_\kappa`$ from the sketch, $`D^* = \min_{\kappa \in K} D_\kappa, \qquad \kappa^\dagger = \text{easiest } \kappa \in K \text{ with } D_\kappa = D^*`$.

If $`K = \varnothing`$, no run is produced. The result is $`r_{\kappa^\dagger}`$, labelled by its **terrain classification** (*Difficulty classification*), not by $`\kappa^\dagger`$; it is never farther from the sketch than the forced-class run of the mapped label.
Mapped labels often disagree with their terrain class (MEAS: share of validation runs whose terrain class equals their label), so the bar is agreement within one class (*Regression thresholds*).

### Router accuracy with a forced class

The validation runs with a length inside the router validation range and a drop of at least the router validation drop are re-routed with their mapped class forced, from $`n_{\text{sk}}`$-point sketches whose inner points are jittered by up to the sketch jitter $`j_{\text{sk}}`$ either way (CHOICE). Per class (MEAS):

| Metric | Definition (MEAS) |
|---|---|
| Routed share | share of sketches for which a run is returned |
| Distance to real | p50 and p90 of the mean distance from routed to real run |
| Cap compliance | share of routed runs, and of real runs, with steep300 ≤ cap300 |
| Label agreement | share of routed runs, and of real runs, whose terrain class equals the label |
| Cross-slope | median over routed runs, and over real runs, of each run's median cross-slope |

Real mapped lines are less cap-compliant because of mapping noise and short steep pitches, which the norms exempt (W *Piste*).

## Difficulty classification

A run is classified by its **steepest long window**, steep300 (ENG, *Polyline geometry*), into exactly three classes, against boundaries midway between neighbouring class medians $`m_\kappa`$ of steep300 (LRN), classes numbered 1 (blue) to 3 (black): $`b_\kappa = \tfrac12\left(m_\kappa + m_{\kappa+1}\right), \qquad \kappa = 1, 2`$.

The alpinfans grades fold into the classes for learning and import: novice and easy as blue, intermediate as red, advanced and expert as black.

| steep300 | Class |
|---|---|
| $`< b_1`$ | 🔵 blue |
| $`b_1`$ to $`b_2`$ | 🔴 red |
| $`b_2`$ to $`\text{cap300}_{\text{black}}`$ | ⚫ black |
| $`> \text{cap300}_{\text{black}}`$ | no piste |

Black has no upper boundary, so $`\text{cap300}_{\text{black}} = \text{p75}_{\text{black}}`$.
A run steeper than the black cap is no piste: nothing built is ever that steep, while a mapped real run of that steepness keeps its published difficulty and only an edit that makes it steeper is refused (*Graph edits*).
The boundaries are compared with the norms (W): ÖNORM S 4611 and DIN 32912 give the greatest grade of blue and of red, SKUS RABU 2025 the greatest inclination of each, short sections exempt.

## Slope width

A run is built at the terrain-feasible width, bounded by its class's narrowest and widest piste; traffic never widens it, because demand does not make larger earthworks feasible.

**Belt model.** Grading a piste of width $`W`$ across cross-slope $`c`$ cuts and fills each edge by (W Medek) $`H_{\text{edge}} = \frac{c}{100}\cdot\frac{W}{2}`$.

The cut limit of class $`\kappa`$ is the edge cut of its full width on its median cross-slope, $`H_{\text{th},\kappa} = c_{\text{ok},\kappa} W_{\max,\kappa} / 200`$, so

```math
W_{\text{terrain}} = \frac{200\,H_{\text{th},\kappa}}{\lvert c\rvert} = W_{\max,\kappa}\,\frac{c_{\text{ok},\kappa}}{\lvert c\rvert}, \qquad W = \min\!\left(\max\!\left(W_{\text{terrain}},\ W_{\min,\kappa}\right),\ W_{\max,\kappa}\right)
```

with $`W_{\text{terrain}} = \infty`$ at $`c = 0`$.
Per class, the widest piste $`W_{\max,\kappa}`$ is taken from the FIS course widths (W FIS ICR) and the narrowest piste $`W_{\min,\kappa}`$ is the minimum belt width of the class (W Medek).

The full widths lie within the FIS course widths; the grading norms give no piste width and the mapped runs carry none, so no width is learned.

### Earthwork

Where the terrain-feasible width falls below $`W_{\min,\kappa}`$, the piste is built at $`W = W_{\min,\kappa}`$ and its edge cut $`H = \lvert c\rvert\,W / 200`$ exceeds $`H_{\text{th},\kappa}`$. The part of the triangular half-cut deeper than the limit is the similar triangle scaled by $`(H - H_{\text{th}})/H`$, so per metre (ENG, geometry)

```math
V = \frac{W\,(H - H_{\text{th},\kappa})^2}{4H} \quad (H > H_{\text{th},\kappa}), \qquad V = 0 \text{ otherwise}, \qquad e_\kappa(c) = \frac{V}{V_{\text{ok},\kappa}}, \qquad V_{\text{ok},\kappa} = \frac{H_{\text{th},\kappa} W_{\max,\kappa}}{4}
```

$`e_\kappa`$ is the excavation beyond the limit in metres of normally graded piste per metre, and $`L_e = \int e_\kappa\,ds`$ (trapezoid rule) a run's earthwork as an equivalent length.

- **Graded share** (definition). $`\chi = L / (L + L_e)`$ ranks generated systems and rejects none.
- **Unrealistic earthwork.** Where $`e_\kappa > 1`$ the earthwork more than doubles. A generated run may cross such ground only on stretches no longer than the short window $`w_{\text{short}}`$ (ENG, *Polyline geometry*), a stretch being a maximal sequence of segments whose both ends have $`e_\kappa > 1`$.
- **Heavy earthwork**. A built slope not on its mapped line with $`\max e_\kappa > 1`$ carries the warning with the deepest edge cut $`\max H`$ over those points and the length of the segments touching them; a sketch is never refused for its earthwork, and a real slope on its mapped line never carries it.
- **Validation.** The shares of real learning runs, re-routed along their own lines, that cut beyond the limit, that need unrealistic earthwork anywhere, and that hold an unrealistic stretch longer than $`w_{\text{short}}`$ (MEAS).

### Graded surface

The ski view draws every slope, real, drawn or proposed, as its belt model builds it, and judges nothing by it: no warning, change or refusal follows from it, and its volume enters no measure.
A slope's stretch inside a tunnel (*Ski tunnels*) runs through the rock and has no belt; each stretch on the surface has its own.

**Lakes.** The water mask $`M`$ marks pixels of one arc second, $`M_{ij} \in \{0, 1\}`$ at the pixel centres, and a lake is a 4-connected set of marked pixels. Its shore is the level set $`\tilde M = \tfrac12`$ of the bilinear interpolation $`\tilde M`$ of $`M`$: in every square of four neighbouring pixel centres it runs straight between the midpoints of the square's edges that join a marked and an unmarked centre, and a square whose marked centres meet only diagonally holds two pieces, so each lake keeps a shore of its own. Through these midpoints $`P_k`$, in their order along the shore with the water on the left, the shore is rounded by the uniform Catmull-Rom spline

```math
C_k(t) = \tfrac12\Bigl(2P_k + (P_{k+1} - P_{k-1})\,t + (2P_{k-1} - 5P_k + 4P_{k+1} - P_{k+2})\,t^2 + (3P_k - 3P_{k+1} + P_{k+2} - P_{k-1})\,t^3\Bigr), \qquad t \in [0, 1],
```

sampled at $`n_\ell`$ points per span (CHOICE). It passes through every midpoint and each span stays inside its square, so the shore lies within half a pixel of the half level and no water lies farther than half a pixel from a marked pixel. A lake's level is its lowest shore, $`z_\ell = \min_{C} T`$ over the natural terrain $`T`$; a lake whose shore leaves the loaded terrain has none. The graded surface starts from the terrain sunk under every lake, $`T \leftarrow \min\bigl(T,\ z_\ell - \delta_\ell\bigr)`$ at every surface sample within one sample spacing of its water, so the surface between samples never rises above the level inside the shore, with $`\delta_\ell`$ (CHOICE) less than the height the skis ride above the snow; every later step grades on that surface. The water is a level sheet at $`z_\ell`$ over the lake's region less every surface lift's track, slope belt and station platform, which override it, its edge reaching $`e_\ell`$ (CHOICE) into the ground so no gap opens where the shore falls below the level. A basin only lowers the surface, so a cable at height $`h_c`$ keeping its clearance $`h`$ above the surface without lakes keeps it with them: $`h_c - \min\bigl(T,\ z_\ell - \delta_\ell\bigr) \ge h_c - T \ge h`$.

**Belt.** At each point $`s`$ of a slope's line, with height $`z(s)`$ on the terrain and width $`W(s)`$, the surface across the line is level: $`G = z(s)`$ for $`\lvert x\rvert \le W/2`$, with $`x`$ across the bisector of the line's directions in and out of its vertex.

**Banks** (ENG, road-works earthworks, the regular bank slope $`m_b`$ of RAL, ZTV E-StB and RVS, in metres of height per metre across). From each edge $`x_e = \pm W/2`$ a bank of slope $`m_b`$ runs out, rising where the terrain at the edge lies above the belt (a cut) and falling where it lies below (a fill), $`\sigma = \mathrm{sign}\bigl(T(x_e) - z\bigr)`$:

```math
B(u) = z + \sigma\,m_b\,u, \qquad u^\ast = \min\bigl\{u > 0 : \sigma\,\bigl(T(x_e + u) - B(u)\bigr) \le 0\bigr\}
```

The bank ends at its toe $`u^\ast`$, where it first meets the natural terrain $`T`$, so it never reaches back into the terrain beyond a ridge or a cliff; where the loaded terrain ends first, it ends at the last known terrain and nothing beyond is drawn. The search samples $`T`$ at the difference step $`h_1 / 2`$ and bisects the step that brackets the toe.

**End banks.** At both ends of the line the same bank runs out along the line's direction from each edge of the belt.

**Junctions and overlaps.** Each graded belt is both an upper and a lower bound of the surface, a bank below the terrain an upper bound $`U_i`$ and a bank above it a lower bound $`L_i`$; a cut bank continues beyond its toe as the upper bound $`\max(B, T)`$, which cuts no natural terrain but caps another slope's fill. With $`U = \min_i U_i`$ and $`L = \max_i L_i`$ the surface is

```math
G = \min\bigl(U,\ \max(T, L)\bigr),
```

the terrain raised to the highest fill and lowered to the lowest cut. It is continuous: one slope alone gives its own graded section, two belts at different heights join by the lower one's bank of slope $`m_b`$, and where belts overlap the lower belt prevails, so neighbouring runs never stand in terraces.

**Surface lift track.** Every surface lift's track is a belt of its own, graded by the same belt and banks before every slope: its centre line runs straight from station to station on the terrain $`T`$, sampled at the difference step $`h_1 / 2`$, as wide as its station's plan and level across at $`G = T(s)`$, so the track equals the terrain under the lift's line. It is graded on the lakes' surface and the slopes on its surface: wherever a slope's belt or bank reaches the track, the slope prevails, so a track never changes a slope, and no lake's water lies over a track.

**Station platform.** Every station stands level on a platform graded by the same belt, its centre line along the lift from the plan's back to its front and its width the plan's. A platform lies at its station's terrain height, so no station stands in a pit, unless a neighbouring platform at the same end stands closer than $`|\Delta z|`$ divided by the bank slope $`m_b`$, so that no bank at the norm slope fits between their levels: such neighbours, and chains of them, share one level, the highest of their terrain heights for top stations, so a skier skis out of every top, and the lowest for bottom stations, so a skier skis into every bottom. Platforms are graded after the slopes and notches and prevail over them: each platform's belt stands at its own level over the carved surface, its banks running out to it, each a cut or a fill as against the natural terrain $`T`$, so a cut bank only digs and never fills a notch or a slope's cut below $`T`$, and a top platform prevails over a bottom one where the two meet. Where the rope leaves a chairlift, gondola or aerial tram station, a notch follows the rope (*Carrier motion*) to the end of the station's protected box (*Pylon placement*), where the rope first keeps the clearance, at most $`L/2`$, its floor $`H_s`$ below the rope at the plan's width; an upper bound only, it digs where the ground is higher, so the rope never comes nearer the ground than the station height. Stations of lifts that share a node stand apart by *Station placement*, each on its own lift's side, every rope straight. A moved station takes its line end, docking point and platform with it, and the lift's line is built anew between its moved ends, its cable clearing the top of every other lift's station it crosses by the clearance; where no layout holds over those stations, the layout over the terrain alone stands, and where the moved line holds no layout, the line between the nodes stands. A slope that ends or starts at a station node meets the platform flush, its belt taking the platform's level there, so a skier skis into a bottom and out of a top without a step; where one lift's top and another's bottom share the node, a slope starting there takes the top's level and every other slope the bottom's. A chairlift's or gondola's housing encloses the rope's turn at $`H_s`$ above the platform, its carriers hanging below at boarding height.

**Final smoothing**. Once every slope, notch and platform is graded, one last pass smooths the groomed area, the union of all slopes' belts, as a whole, so where slopes meet their overlaps and banks run into one another without a bump, a hole or a crease. Off every platform, each groomed point $`p`$ relaxes $`n_s`$ times (CHOICE) by a damped Jacobi step of the discrete Laplacian, $`G_p \leftarrow G_p + \tfrac{1}{2}\bigl(\overline{G}_{N(p)} - G_p\bigr)`$, the mean taken over its four grid neighbours that are groomed or on a platform, and, where another slope's bank cuts through the belt, also over the bank beyond it. A lone belt, level across and falling evenly, stays exactly as it is, every platform holds its level, and the skier, signposts and piste markers stand on the smoothed surface.

## Lifts: types, catenary, pylons, capacity

### Types

Real lifts map onto four types (ENG); railways, material ropeways and children's lifts (rope tows and moving carpets) are not imported. Automatic extension and connection generate chairlifts, gondolas and aerial trams only.

| Lift type | Real lifts | Direction |
|---|---|---|
| surface_lift | drag lifts, T-bars, J-bars, platters | up only |
| chairlift | chairlifts | up only |
| gondola | gondolas, funitels, 3S tricable gondolas, mixed lifts | both ways |
| aerial_tram | reversible aerial tramways | both ways |

**Known limitation.** The planner has no rail type: a real funicular, such as the Pitztal Glacier's Gletscherexpress, is imported as an aerial tram, so it is planned, drawn and ridden with pylons, a cable and the tram's learned ranges, which its data also feeds.

### Per-type parameters

EN 12929-1 sets the clearances of ropeways but is not freely published, so no value here is claimed from it.

Each lift type $`\tau`$ has its own value of every parameter:

| Symbol | Parameter per lift type | Source |
|---|---|---|
| $`H_p`$ | tallest pylon | ENG, design value of the lift type; a surface lift's a fixed design value |
| $`H_s`$ | station height, the rope's height above its platform | ENG, design value of the lift type; a surface lift's a fixed design value |
| $`s_{\min}`$ | shortest span between two pylons | ENG, design value of the lift type |
| $`s_{\max}`$ | longest span between two towers, none for an aerial tram | ENG, fixed design value of the lift type, never learned |
| $`h_{\min}`$ | clearance of the cable above the ground: the drop of the carriers below the rope and the ground margin under them | ENG, design value of the lift type |
| sag | sag factor, the design mid-span sag per span length | ENG, design value of the lift type |
| $`v_\tau`$ | line speed along the rope, of the ride time, the carriers and the capacity alike, for a real lift whatever ride time it publishes | ENG, design value of the lift type |
| $`[Q_{\min}, Q_{\max}]`$ | design capacity range of a circulating lift, which its set and derived capacity lie within; an aerial tram has none | ENG, design capacity range of circulating ropeways |
| $`S_{\text{seat}}`$ | the chair sizes, the seats per chair a chairlift is built with, which a real chairlift's published occupancy rounds to and an edit sets | ENG, the chair sizes of chairlift designs (W Wikipedia *Sesselbahn*) |
| $`n_\tau`$ | carrier size, the persons per hanger, chair or cabin of a type: always a surface lift's, gondola's and aerial tram's, and a chairlift's where it seats no published or set chair size | ENG, the carrier of the type's current design: a T-bar's hanger (W Wikipedia *Schlepplift*), a detachable chairlift's chair and a detachable gondola's cabin (W Wikipedia *Chairlift*, *Gondola lift*), a reversible tram's cabin (W Wikipedia *Aerial tramway*) |

A surface lift's haul rope runs between its station height and its tallest pylon above its track, both fixed design values (ENG); its clearance is the drop of a stowed T-bar below the rope and the ground margin under it, a fixed design value (ENG).
A chair or cabin hangs $`H_s`$ below the rope, so the clearance keeps a chair's seat and a cabin's floor high enough above the ground.
A pylon stands a whole number of metres tall, from $`h_{\text{low}} = \lceil h_{\min} \rceil`$ to $`H_p`$.
The minimum lift length is $`k_L\,s_{\min}`$ for placed and generated lifts, with $`k_L`$ the whole number of minimum spacings a lift spans at least (ENG, design value); a real lift keeps its mapped stations. Maps draw an ascending lift from its valley station up (W OpenStreetMap *aerialway*), so the first station, mapped or clicked first, is the bottom unless it lies more than $`\varepsilon_z`$ above the second; two stations closer in height than that are level for the terrain and keep their order, the twin of the run rule of *Imported runs and nodes*.

### Cable: a true catenary

The cable between anchors $`(x_0, z_0)`$ and $`(x_1, z_1)`$, span $`L = x_1 - x_0`$, is the exact catenary $`z(x) = z_c + a\cosh\!\left(\frac{x - x_m}{a}\right), \qquad z_c = z_0 - a\cosh\!\left(\frac{x_0 - x_m}{a}\right)`$ (W *Catenary*), not the parabolic shortcut; its mid-span sag below the chord is the design sag $`f = \text{sag}\cdot L`$ on level and inclined spans alike. With the chord slope $`r = (z_1 - z_0)/L`$ and $`t = L/2a`$, $`t`$ is the unique root of

```math
\frac{\cosh t - 1}{t}\,\sqrt{1 + \left(\frac{r\,t}{\sinh t}\right)^2} = 2\,\text{sag}, \qquad a = \frac{L}{2t}, \qquad x_m = x_0 + \frac{L}{2} - a\,\mathop{\mathrm{asinh}}\!\left(\frac{r\,t}{\sinh t}\right)
```

The left side rises strictly with $`t`$ from 0; Newton's method starts from the small-sag limit $`t_0 = 4\,\text{sag}/\sqrt{1 + r^2}`$ and converges quadratically. The level-span value $`a = L/(8\,\text{sag})`$ would over-sag inclined spans.

### Pylon placement

- **Profile:** the ground along the straight line between the stations at every step $`h_1`$, exact between them on the bilinear terrain.
- **Exit:** the rope runs level at $`H_s`$ above its station out to the exit $`E`$, the exit tower of a surface lift, chairlift or gondola, or the station itself for an aerial tram, whose track ropes run straight; the spans start at the exits.
- **Places:** a pylon may stand at every profile position between the two exits and at both edges of every other station's plan the line crosses, never inside such a plan, a whole number of metres tall from $`h_{\text{low}}`$ to $`H_p`$.
- **Station rope angle:** the rope never climbs steeper than the station rope angle $`\theta`$ (ENG, design value) above the ground line under it, the terrain's chord from the exit. A rope from $`E`$ may stand at most $`\ell_\phi(x) = z_E + x\tan\bigl(\arctan\frac{z_g(x) - z_g(E)}{x} + \phi\bigr)`$ at a distance $`x`$ from the exit, the ground line to $`x`$ steepened by $`\phi`$; the first pylon's top, and mirrored the last, stands under $`\ell_\theta`$ at its foot, $`z_{P} \le \ell_\theta(x_{P})`$. The cable sags under its chord, so the whole station span stays under it.
- **Protected box:** each station's one fixed box is its plan and the stretch to $`b^* = \min\{x > 0 : \ell_{\theta/2}(x) - z_g(x) \ge h_{\text{low}}\}`$, where a rope half the station rope angle steeper than the ground line first stands the lowest pylon's top above the terrain; the steepened ground line always gains on the ground, so the box always ends, and half the angle leaves every rope between the two lines a layout that keeps the clearance at its end. Inside it the rope rises over the cut the station's grading makes under it, which reaches exactly that far, so the rope never runs below the ground; no two stations' fixed boxes overlap (*Station placement*).
- **Shown ground:** beyond the boxes the ground under the line is $`\bar G(x) = \max\bigl(T(x),\ \max_{x \in \tau} P_\tau(x)\bigr)`$, the exact terrain $`T`$ raised to the plane $`P_\tau`$ of every triangle $`\tau`$ of the slopes' and station platforms' graded rows (*Graded surface*) that covers $`x`$. Each $`P_\tau`$ is linear along the line, so with a knot at both ends of every stretch and wherever two of them, or one and the terrain's quadratic, cross, $`\bar G`$ is exact. It bounds the shown surface from above off every slope's belt, $`G = \min(U, \max(T, L)) \le \max(T, L)`$, since every fill and platform level is a $`P_\tau`$, cuts, notches and lake basins only lower the surface, and the final smoothing moves only belt points. Every pylon beyond the boxes stands on $`\bar G`$; the exits, the boxes and the station rope angle stand on $`T`$.
- **Holding span:** a span between two pylons lies in $`[s_{\min}, s_{\max}]`$, a station span at most $`s_{\max}`$. With $`d_\theta`$ the distance past the exit at which $`\ell_\theta(x) - \bar G(x) \ge h_{\min}`$ first holds and $`k_r`$ the rise factor leaving room for the cable's sag below that line (ENG), the cable keeps $`h_{\min}`$ above $`\bar G`$ and above every other station's top beyond the boxes from $`k_r\,d_\theta`$ past the exit on, and nearer the exit only stays above $`\bar G`$, as does a surface lift's span from a station to its first pylon, whose hangers ride on the snow.
- **Layout:** of all layouts over holding spans, the one of least total pylon height $`\sum_k h_k`$, then the fewest pylons, found exactly by dynamic programming over every place and whole-metre height (W Mitra and Wolfenden 1968). A cable only rises with its ends, so the heights a span holds at form a staircase, per start height the least end height; a station span, capped by the station rope angle, is judged at each height of its pylon.
- **Best clearance:** where no layout keeps $`h_{\min}`$, only the pieces no holding span passes over at $`h_{\min}`$ at any pylon heights ask less: the greatest clearance $`c^* < h_{\min}`$ any layout keeps there while every other piece keeps $`h_{\min}`$, found by bisection on $`c`$ to the step $`\delta_c`$ (CHOICE) from a bound below the highest terrain and station top under the line, as the cable's least height only grows as the asked clearance falls; the least total pylon height chooses among those layouts. Where no layout holds so, the whole line asks the greatest clearance any layout keeps, found the same way, and a line no layout holds under the station rope angle even below its whole relief drops the angle there.

On the exact bilinear terrain the line crosses patch edges at known positions, and between them the ground is a quadratic $`g(x)`$; the gap $`f = z_{\text{cable}} - g`$ has $`f'' = \cosh\frac{x - x_m}{a}/a - 2\gamma/L^2`$ for the piece's quadratic coefficient $`\gamma`$, so its minimum lies at a piece end or the one root of $`f'`$, and $`f \ge c`$ there, on the terrain raised by $`c`$, makes the cable keep the clearance $`c`$ everywhere.

**Strictness.** Every lift has a layout; it is strict where it keeps $`h_{\min}`$ above $`\bar G`$ wherever a holding span asks it, and only a real lift shorter than $`k_L\,s_{\min}`$ keeps a straight cable where no strict layout exists.
The placer is validated by the share of real lifts with a strict layout and the median pylons per km of each type (MEAS, *Regression thresholds*).

### Station placement

Each station $`k`$ has its protected box $`R_k`$ (*Pylon placement*), the rectangle of its plan and the stretch ahead along its lift's axis, with centre $`\mathbf{c}_k`$, and the unit axis $`\mathbf{d}_k`$ from its line's end into its line. Two boxes of different lifts overlap where no edge normal of either parts them by more than the resolution $`\delta_s`$ (CHOICE) (W separating axis theorem); the two stations of one lift never part from each other. Every pair of overlapping boxes is parted along the line through their centres by the least displacement along it that parts them, shared equally between the two, each station moving by a displacement $`\mathbf{u}_k`$ only sideways or forward into its own lift's line and never back, $`\mathbf{u}_k \cdot \mathbf{d}_k \ge 0`$, its line end moving with it.

**Direction.** The relative motions both stations allow form the cone $`C_{ij} = \{\mathbf{r} : \mathbf{r} \cdot \mathbf{d}_i \ge 0,\ \mathbf{r} \cdot \mathbf{d}_j \le 0\}`$. The pair parts along the unit direction $`\mathbf{e}_{ij} \in C_{ij}`$ nearest in angle to the line through the centres, $`\mathbf{c}_i - \mathbf{c}_j`$: that line itself where it lies in $`C_{ij}`$, and where it would move a station back the edge of $`C_{ij}`$ nearest it, square to one station's axis.

**Least displacement.** The least relative motion along $`\mathbf{e}_{ij}`$ that parts the boxes is the least, over the edge normals $`\mathbf{k}`$ of both boxes with $`\mathbf{e}_{ij} \cdot \mathbf{k} > 0`$, of

```math
b_{ij} = \min_{\mathbf{k}} \frac{\max_{\mathbf{q} \in R_j} \mathbf{q} \cdot \mathbf{k} - \min_{\mathbf{p} \in R_i} \mathbf{p} \cdot \mathbf{k}}{\mathbf{e}_{ij} \cdot \mathbf{k}},
```

so the boxes just touch, and a lone pair moves $`\tfrac12 b_{ij}`$ each, $`\mathbf{u}_i = \tfrac12 b_{ij}\,\mathbf{e}_{ij} = -\mathbf{u}_j`$. Two lines that arrive side by side have a cone close to the line square to both, so their stations stand side by side, wall to wall, each on its own line's side; two that meet head on have the half plane ahead as their cone and the line through the centres along their axis, so each stops short of the node by half the overlap of their backs; between the two, $`\mathbf{e}_{ij}`$ turns continuously with the angle and the boxes' centres, with no case of its own.

**Several stations** (W Lawson and Hanson 1974, least distance programming). The displacements are the least in total square that part every overlapping pair, which for a lone pair is the equal share:

```math
\min \sum_k \lVert \mathbf{u}_k \rVert^2 \quad \text{subject to} \quad (\mathbf{u}_i - \mathbf{u}_j) \cdot \mathbf{e}_{ij} \ge b_{ij}, \qquad \mathbf{u}_k \cdot \mathbf{d}_k \ge 0.
```

Where the solution leaves a pair overlapping, or makes one overlap, that pair's bound becomes its motion along $`\mathbf{e}_{ij}`$ so far plus the least further motion along it that parts the moved boxes, and the programme is solved again. Each round raises some bound by more than $`\delta_s`$, and no bound passes the overlap $`\max_{R_j} \mathbf{q} \cdot \mathbf{e}_{ij} - \min_{R_i} \mathbf{p} \cdot \mathbf{e}_{ij}`$ of the pair's extents along $`\mathbf{e}_{ij}`$, at which the line square to it parts them for good, so the rounds end. The programme is always feasible: every pair whose cone holds a forward motion of both stations parts once each moves far enough forward, and the others, of parallel axes, part sideways in the order of their centres. Its objective is strictly convex, so its solution is unique, and the placement depends on the order of no station.

### Ride time and capacity

The ride time is $`T = L_{\text{incl}} / v_\tau`$ with $`L_{\text{incl}} = \sqrt{L^2 + \Delta z^2}`$ and $`v_\tau`$ the type's design line speed (*Per-type parameters*), for every lift alike, a published ride time never entering it.
A circulating lift's published capacity is taken as given, even outside the design range, and so is a capacity the user sets on one, a whole multiple of the capacity step $`\Delta Q`$ in its type's design range $`[Q_{\min,\tau}, Q_{\max,\tau}]`$ (ENG); an aerial tram's capacity is never set or read from the data. Every other capacity follows from the carriers alone, never from the runs or the network, since operators choose the carrier, not the skier flow: carriers leave at an interval $`\tau`$ (ENG, the ropeway capacity definition), $`Q = \frac{3600\,n}{\tau}`$ with $`n`$ a chairlift's seats $`n_{\text{seat}}`$ where it holds them and the type's carrier size $`n_\tau`$ otherwise, always for placed and generated lifts and for every gondola, surface lift and aerial tram, whatever it publishes. A real chairlift's seats are its published occupancy rounded to the nearest chair size $`S_{\text{seat}}`$ (*Per-type parameters*), halves up and beyond the largest to the largest; the user sets one of $`S_{\text{seat}}`$ instead.

- **Chairlifts and gondolas:** the interval is a headway $`a_\tau`$ plus a boarding time $`b_\tau`$ per person (per seat for chairs), $`Q = \frac{3600\,n}{a_\tau + b_\tau\,n}`$ with $`a_\tau > 0`$ and $`b_\tau \ge 0`$ minimising $`\sum_\ell \lvert \ln\big(3600\,n_\ell / (a_\tau + b_\tau n_\ell)\big) - \ln Q_\ell \rvert`$ over the learning lifts with published capacity (LRN), $`n_\ell`$ read exactly as above, of chairlifts that publish their seats, the estimator consistent with the median $`\lvert \ln \rvert`$ error validated; $`Q`$ saturates at $`3600 / b_\tau`$. A type of one carrier size, as the gondola, fits the one headway $`a_\tau`$ at its $`n_\tau`$ by the same estimator, $`b_\tau = 0`$, whose minimiser is $`a_\tau = 3600\,n_\tau / \tilde Q`$ with $`\tilde Q`$ the median published capacity.
- **Aerial tram** (reversible jig-back): one cabin departs uphill per ride plus dwell, $`Q = \frac{3600\,n}{T + t_{\text{dwell}}}, \qquad T = \frac{L_{\text{incl}}}{v_{\text{aerial\_tram}}}`$ with $`t_{\text{dwell}}`$ the time its cabins wait in each station (ENG, a design value, never learned), the one dwell of its capacity and cabin motion (*Carrier motion*). Its cabin holds $`n`$ persons, and its capacity, a real tram's too, is always this one rounded (*Rounding*), never a published one.
- **Surface lifts:** $`Q = Q_{p50,\tau}`$ (LRN), as their sparse occupancy predicts no better.
- **Carrier spacing:** circulating carriers hang $`d = \frac{3600\,v\,n}{Q}`$ apart along the line, with $`v = L / T`$ the horizontal line speed, $`n`$ as above and $`Q`$ the lift's capacity, published, set or derived, so its carriers carry exactly $`Q`$ (ENG, the ropeway capacity definition read backwards); an aerial tram shuttles two cabins, one up while the other comes down, and has none.
- **Carrier count:** a lift with a carrier spacing $`d`$ circulates $`N = \max\!\left(1,\ \left\lfloor \frac{2L}{d} + \frac12 \right\rfloor\right)`$ carriers, the loop $`2L`$ over the spacing rounded to the nearest carrier, evenly spaced at the line speed $`v`$ (ENG, the capacity definition over the closed haul rope).
- **Carrier motion** (W Wikipedia *Detachable chairlift*). Every rope reaches straight into its stations, fixed to them: a surface lift's haul rope to its bull wheel at the line's end, a chairlift's or gondola's level at the rope height into its housing to the bull wheel at the line's end, and an aerial tram's track ropes straight on at the line's end slope until they rest tangentially on their saddles, over which they bend down to anchors at the station's back. On a surface lift, chairlift or gondola the rope leaves each station level at $`H_s`$ above the platform, round a level bull wheel, to a deflection tower $`e`$ beyond the station front (ENG, the exit tower of detachable and surface lifts), from whose head it follows the lift's cable; an aerial tram's rope runs straight from station to station, leaving each at $`H_s`$ above its platform. Stations, ropes and carriers stand on the platform level (*Station platform*); where a shared level differs from the station's terrain, the cable's station end moves onto the rope height above that level and the offset fades linearly to nothing at the next pylon, or at the other station where none stands, so every pylon keeps its head on the rope. A chair or cabin follows the rope at the line speed $`v`$ and inside a station runs level at the platform's height: at the station speed $`v_s`$ of a detached carrier, one for chairs and cabins (W, same source), from the line's end to the station's round pillar at a distance $`p`$, and from the pillar to the front at $`f`$ with its speed changing uniformly in time, $`u(x)^2 = v_s^2 + \frac{x - p}{f - p}\,\left(v^2 - v_s^2\right)`$ at a distance $`x`$ from the line's end, so it leaves and enters every station at $`v`$; the pillar stands between half and two thirds of the way from the plan's back to its front (ENG, the acceleration section of a detachable terminal), and on a lift shorter than its two stations' fronts both stretches end at $`L/2`$. The carrier flow $`v/d`$ is continuous, so carriers at speed $`u`$ stand $`d\,u/v`$ apart. A surface lift's hangers follow the rope at $`v`$ to its bull wheel. Every tower, pylon or exit tower, holds the rope by the sign of its bend over the head, the slope just after less the slope just before, each read one-sided to second order so a span's own sag never decides it: bent down, the rope rests on sheaves under it (support tower); bent up, as over a hollow, sheaves hold it down from above (compression tower); straight on, both hold it (combined tower). An aerial tram's two cabins follow the rope at $`v`$ to its end positions and stand there for $`t_{\text{dwell}}`$; a guest who boards rides the next cabin to stand at that station.
- **Rounding**. Every derived capacity is rounded to the nearest whole multiple of the capacity step $`\Delta Q`$ in pph, halves up, and is at least one step: $`\hat Q = \max\!\left(\Delta Q,\ \Delta Q\,\left\lfloor \frac{Q}{\Delta Q} + \frac12 \right\rfloor\right)`$; a circulating lift's is then held to its type's design range, $`\min\!\left(Q_{\max,\tau},\ \max\!\left(Q_{\min,\tau},\ \hat Q\right)\right)`$, a design rule of the lift and never a repair of data, as a published capacity stays as published.

### Typical and extreme ranges

A lift value is **typical** inside p10–p90 and **extreme** outside p1–p99 of its type in length, inclination and vertical (W statistical convention, values LRN).
**Type rule**. A generated lift is a chairlift or a gondola wherever its line lies inside that type's extreme range, and an aerial tram only where neither may serve, its line inside the tram's own extreme range and no longer than $`L_{\max} = \max_\tau L_{p99,\tau}`$ over the generatable types. Every other learned measure ranks and never rejects. Of the admitted types, the highest posterior $`\pi_\tau \hat f_\tau(\ln L, v)`$ comes first (*Type posterior*), and the type mix of *Build loop* and the score decide among them.

### Commonness of a lift line

A percentile table $`q_0 \le \dots \le q_{100}`$ defines a distribution function $`F`$, linear between percentiles and at the middle share of a run of equal ones. Beyond the extreme percentiles the tail falls geometrically at the rate it falls from the p95 (p5) to the p99 (p1) percentile, continuous there (ENG, a modelling assumption needing no parameter):

```math
1 - F(x) = \bigl(1 - F(q_{99})\bigr) \cdot 5^{-(x - q_{99}) / (q_{99} - q_{95})} \quad (x > q_{99}), \qquad F(x) = F(q_1) \cdot 5^{-(q_1 - x) / (q_5 - q_1)} \quad (x < q_1),
```

with $`F(q_{99})`$ and $`F(q_1)`$ the interior's values. A tail without spread, $`q_{95} = q_{99}`$ (or $`q_1 = q_5`$), holds no mass beyond it; a tail that ranks needs a spread, and a tie there is a broken table.

A measure rare at both ends (length $`L`$, inclination $`i`$, vertical $`v`$) has the tail probability $`p = \min(1, 2\min(F, 1 - F))`$, one rare only where large (station steepness at top and bottom, top elevation, profile sag) $`p = 1 - F`$. The profile sag is $`\max_s(\text{chord}(s) - g(s)) / \Delta z`$, the deepest ground below the chord as a share of the rise. Two of length, inclination and vertical fix the third, so they count once: $`C_\tau = \min(p_L, p_i, p_v) \cdot p_{S_{\text{top}}} \cdot p_{S_{\text{bottom}}} \cdot p_{z_{\text{top}}} \cdot p_{\text{sag}}, \qquad \rho = -\ln C_\tau \ge 0`$.

Each factor is the share of real lifts at least as unusual, so the product needs no weight; $`\rho`$ is the rarity.

### Type posterior

Length and vertical are dependent, so which type real lifts of a line more often are is their joint frequency. For a line $`x = (\ln L, v)`$,

```math
P(\tau \mid x) \propto \pi_\tau \hat f_\tau(x), \qquad \hat f_\tau(x) = \frac{1}{n_\tau} \sum_{i=1}^{n_\tau} \varphi_{H_\tau}(x - x_i), \qquad H_\tau = n_\tau^{-2/(d+4)}\, \hat\Sigma_\tau, \quad d = 2,
```

a Gaussian kernel density over $`X_\tau`$ with Scott's bandwidth (W Scott 1992) and $`\hat\Sigma_\tau`$ the sample covariance. Only the types the type rule admits compete; station terrain, top elevation and sag rank a line through $`C_\tau`$, not its type.

### Line of a generated lift

Along the straight line from bottom to top, with $`g_i`$ the ground at the profile positions, the overshoot and the counter-descent are $`o = \max_i g_i - g_{\text{top}}, \qquad c = \sum_i \max(0,\ g_i - g_{i+1})`$ and a generated lift keeps $`o \le o_{\max,\tau}`$ and $`c \le \bar c_\tau`$ (LRN), so it neither crosses a summit nor dips on the way up.
A new top whose chairlift fails the climb moves back along the line onto its highest ground, repeatedly until $`o = 0`$, and is offered there first, at its own place second; station steepness ranks and never rejects.
A proposed lift is the straight chord between its stations without pylons, which *Pylon placement* lays out once it joins the design, as for a placed lift, so no pylon layout rejects or ranks a proposal.

**Side by side.** The common stretch of two lift lines is the part of each whose perpendicular foot falls inside the other; with $`a^\ast`$, $`b^\ast`$ the two parts, the separation is

```math
\bar d(a, b) = \frac{\int_{a^\ast} \mathop{\mathrm{dist}}(x, b)\,ds + \int_{b^\ast} \mathop{\mathrm{dist}}(y, a)\,ds}{\lvert a^\ast \rvert + \lvert b^\ast \rvert},
```

exact since the distance is linear along a line; they run the same way when $`(a_1 - a_0) \cdot (b_1 - b_0) > 0`$. A generated lift crosses no lift and keeps $`\bar d \ge d_{\text{par}}`$ to lifts running the same way and $`\bar d \ge d_{\text{opp}}`$ to the others (LRN).

**Leading somewhere**. A generated lift's top offers at least two ways on, counting the top being a design node, every slope start and every other lift's station it is walked to within $`d_{\text{walk}}`$ and no higher than $`z(t) + \varepsilon_z`$ (*Walks*), its own slope included:

```math
W(t) = [\,t \in N\,] + \#\{ r : \lVert s(r) - t \rVert \le d_{\text{walk}} \} + \#\{ x \text{ a station of a lift } q \ne \ell : \lVert x - t \rVert \le d_{\text{walk}} \} \ge 2,
```

with $`N`$ the design's nodes and $`s(r)`$ the start of slope $`r`$; a lift through which a later system reaches the network leads somewhere whatever $`W(t)`$ counts. The share of real chairlift and gondola tops with $`W \ge 2`$ is a learning check (MEAS).

## Resort graph and connectivity

### Directed graph

The nodes are the design's nodes plus one node at every crossing of two runs; the edges are directed:

- a run: a sub-edge between consecutive stops, downhill along the run;
- a lift: bottom → top, and also top → bottom exactly where it rides down, whatever its type;
- a walk (*Walks*): in each direction its ground allows, built anew with the graph after every edit.

The graph is a multigraph, every edge weight strictly positive.
A run is skied downhill only, never both ways.

**Riding down** (owner rule). A lift rides up only unless it is set to ride down: by an edit, which may set or clear it on a lift of any type and holds until its type changes, or by the way-back check below for every lift the import of real resorts or a lasso tool (*Automatic extension*, *Automatic connection*) builds; a lift placed by hand, and a lift whose type changes, rides up only.

**Way-back check** (owner rule). For the graph $`G`$ of the design the lifts stand in, its walks built, let $`E^{\uparrow}`$ be its edges a skier capped at red may use who rides no lift down: every run sub-edge of a blue or red run, every walk and every lift's bottom → top edge. A lift $`\ell`$ from its bottom $`b_\ell`$ to its top $`t_\ell`$ rides down exactly where no path of the edges $`E^{\uparrow}`$ without its own edge $`b_\ell \to t_\ell`$ leads from $`t_\ell`$ to $`b_\ell`$, so a way back that needs a black run counts as none. Leaving $`\ell`$ out changes nothing: a path from $`t_\ell`$ that rides $`\ell`$ reaches $`b_\ell`$ before it, so such a path exists in $`E^{\uparrow}`$ exactly where one exists without $`\ell`$, and one search from every top over $`E^{\uparrow}`$ decides every lift alike, whatever their order. A route that leaves a run to rejoin it farther down may ski on along that run instead (*Route planning*), so the check finds a way exactly where the route planner finds a route from $`t_\ell`$ to $`b_\ell`$ at the red cap without riding a lift down. The import decides each lift it builds on the design it builds them into; a lasso tool decides each lift of a proposal on the design with that proposal and the proposals it builds on, since it is accepted only with them, so the check holds for every set of proposals accepted with it.

### Imported runs and nodes

**Members of a resort** (definition). A resort holds every lift and run the data assigns it, plus every unassigned operating lift and confirmed downhill piste joined to it by a chain of such features, each end within $`d_{\text{merge}}`$ of the next feature's run line or lift stations; only the mapped geometry decides.

**A piste mapped again** (definition). The operating, confirmed downhill pistes of a resort are taken longest first and, at equal length, in the order the data lists them, every line in the local metric frame centred on the bounding box of them all (*Local metric frame*). A piste $`r`$ is that piste mapped again, and the planner never designs with it, when every point of its line lies within $`d_{\text{merge}}`$ of the line of one piste $`r'`$ taken before it and kept,

```math
\max_{\mathbf{p} \in r}\ \min_{\mathbf{q} \in r'} \lVert \mathbf{p} - \mathbf{q} \rVert \le d_{\text{merge}},
```

the directed Hausdorff distance from $`r`$ to $`r'`$ over every point of the lines, not their vertices alone. It is decided exactly: the points within $`d_{\text{merge}}`$ of a segment of $`r'`$ form a capsule, which is convex, so a segment $`\mathbf{a} + t\,(\mathbf{b} - \mathbf{a})`$, $`t \in [0, 1]`$, of $`r`$ meets it in one interval of $`t`$, the union of its meetings with the two discs of radius $`d_{\text{merge}}`$ round the ends of the segment of $`r'`$ and with the band along it, and $`r`$ lies within $`d_{\text{merge}}`$ of $`r'`$ where these intervals over the segments of $`r'`$ cover $`[0, 1]`$ for every segment of $`r`$. Only a kept piste keeps another one out, so the longest piste always stays, and a resort offers a piste exactly when its operating, confirmed downhill pistes hold one.

Piste maps draw downhill runs downhill (W OpenStreetMap *piste:type*), so an imported run is turned round only when its mapped end lies more than $`\varepsilon_z`$ above its start.
Ends are joined into nodes on their mapped coordinates, nearest pairs first, within the merge distance $`d_{\text{merge}}`$, the p75 gap from a real end point to the nearest end of another object (LRN), which is also the snap distance of new, moved and generated ends (*Graph edits*).
A node holds at most one existing node and never both ends of one object, and sits on its existing node, else at the component-wise median of its lift stations, else of its ends. Its existing node and lift stations lie pairwise within $`d_{\text{merge}}`$, so stations of different lifts that close share one node; a node of run ends alone holds them pairwise within $`d_{\text{merge}}`$; and every end lies within $`d_{\text{merge}}`$ of its node, on which its run's line then ends.

**Runs carried on to a station** (a real resort is one network). A new node holding run ends but no lift station gives way to a station of a real lift that shares a resort with each of its runs, lies within the link distance $`d_{\text{link}}`$ (*Walks*) of each of its run ends, ahead of each end along its run's own direction there so no run turns back into a hook beside its line, and is joined to the node by no run: the nearest such station, by the distance of the farthest run end, nodes in the order of that distance. Every run end at the node then ends at the station's node, its line carried straight on to it, so the runs that met there still meet and no run joins a station to itself.

### Ski tunnels

A skier entering a stretch at the cruising head $`\eta_c`$ (*Glide*) glides over a rise of at most $`\eta_c + \varepsilon_z`$, so a mapped run that would climb more over its terrain runs through the rock; the rule judges only the mapped line and the terrain, and rather misses a tunnel than takes a surface run for one.

**Tunnel segment** (physical rule). Of a run's mapped vertices $`\mathbf{p}_0, \dots, \mathbf{p}_n`$ in its skiing direction, a vertex within the chaining tolerance $`d_{\text{chain}}`$ (*Same object*) of the one before being one point with it, a segment from $`\mathbf{p}_k`$ to $`\mathbf{p}_{k+1}`$ with terrain heights $`z_k, z_{k+1}`$, its terrain sampled every $`h_1`$ (*Local metric frame*), rises

```math
r_k = \max_{0 \le t < 1} z\big(\mathbf{p}_k + t\,(\mathbf{p}_{k+1} - \mathbf{p}_k)\big) - \max(z_k, z_{k+1}), \qquad \text{in the rock} \iff r_k > \eta_c + \varepsilon_z .
```

**Portals.** A tunnel $`[i, j]`$ starts as such a segment and grows by the neighbouring vertex $`\mathbf{p}_{i-1}`$, else $`\mathbf{p}_{j+1}`$, while every vertex strictly inside the grown span stands more than $`\eta_c + \varepsilon_z`$ above the straight grade between its ends; tunnels that overlap are one. Its ends $`\mathbf{p}_i, \mathbf{p}_j`$ are the portals and its length $`\ell_T`$ is the mapped line's between them.

**Floor.** Inside, the run keeps its straight mapped line and lies on the floor $`z_f(\sigma) = z_i + (z_j - z_i)\,\sigma / \ell_T`$ at the distance $`\sigma`$ along the tunnel's line, level across: its cross-slope and bend are zero and its steepness is its own grade. A slope's vertex lies inside where it lies within $`\tau`$ (*Same object*) of the tunnel's line strictly between the portals, so a slope an edit moves off the line runs on the terrain again; the class (*Difficulty classification*), the glide (*Glide*) and the route planning (*Route planning*) follow the floor, the stretch inside takes no earthwork and no graded surface (*Graded surface*), and no slope carries heavy earthwork for it (*Earthwork*).
The tunnels are found anew from each real run's imported line, in learning and on every import alike.

- **Validation.** Of every run of the learning, validation and connect sets, the runs with a tunnel are exactly the mapped ski tunnels among them (MEAS).

### Junctions

1. **Ends that share a node** are joined by it.
2. **A node beside a run's interior** within $`d_{\text{merge}}`$ becomes a stop of the run at its nearest point, so a skier on the run reaches it and leaves it only downhill along the run. A lift station moves onto that point only where each of its lifts keeps a strict pylon layout there, or, being real, stays shorter than $`k_L\,s_{\min}`$ (*Per-type parameters*); otherwise it stays where it is. An end or a station whose point lies within $`d_{\text{merge}}`$ along the run of a chain node, itself within $`d_{\text{merge}}`$ of that node, becomes that node on the same terms.
3. **Crossings.** Two runs that cross or touch between their chain nodes get one common node at the terrain height there, so a skier switches both ways; where each holds a node of its own at the crossing, the two merge. Meetings closer along both runs than the position resolution are one place (ENG), and one within that resolution of a chain node of the other run is that node, judged where the other run is led through. A meeting within $`d_{\text{merge}}`$ of a chain node or stop of each run that is not a node both hold is that node too, as nodes closer than $`d_{\text{merge}}`$ are one, so no landing later moves a station or end onto a second node beside it and landing and crossing again change nothing; beside a node both hold, which no landing moves, a meeting is one of its own. Two runs that coincide along a stretch are one piste there, met at the stretch's upper end: every stop on it is a stop of both, so the touches along it and at its lower end, where they part, make no node.
   **Near meetings.** Two runs whose lines come within $`d_{\text{merge}}`$ without meeting share a node too. Segments $`a`$ and $`b`$ of the two runs are close where $`\min_{\mathbf{p} \in a,\ \mathbf{q} \in b} \lVert \mathbf{p} - \mathbf{q} \rVert \le d_{\text{merge}}`$, exact since two disjoint straight segments come closest at an end of one and its foot on the other. Close segments form stretches, joined through every close pair and through consecutive close segments of one run. A stretch holding a chain node of both runs is joined already; every other is met once, at its closest approach $`(\mathbf{p}^\ast, \mathbf{q}^\ast)`$ over its close segment pairs, with midpoint $`\mathbf{m} = \tfrac12 (\mathbf{p}^\ast + \mathbf{q}^\ast)`$. The meeting node is the node nearest $`\mathbf{m}`$ that either run holds as a chain node or stop, or that lies within $`d_{\text{merge}}`$ of $`\mathbf{m}`$, and that lies within $`d_{\text{merge}}`$ of the closest place $`\mathbf{p}^\ast`$ or $`\mathbf{q}^\ast`$ of each run not passing through it; where no node lies within $`d_{\text{merge}}`$ of $`\mathbf{m}`$ it is a new node at $`\mathbf{m}`$ at the terrain height, and a stretch with a node within $`d_{\text{merge}}`$ of $`\mathbf{m}`$ but none such makes no node. Each line not passing through the meeting node is led through it, its vertex at the node's foot moving onto it, so no line moves farther than $`d_{\text{merge}}`$; where a run's nearest place to that node is a chain node of its own, both runs keep their nodes, as no meeting merges two nodes. Near meetings are sought once no crossing is left, as a crossing's node joins the stretch around it; a meeting within $`d_{\text{merge}}`$ of a node an earlier meeting of the same search joined at waits for the next search, and crossings and near meetings are sought again until a search changes nothing.

Lift lines cross above the ground and meet nothing (ENG).

### Walks

Maps model walks as connection ways, one-way where the incline demands (W OpenStreetMap *piste:type=connection*), but many are unmapped, so a walk joins two places only in the directions the ground allows:

| Symbol | Scale | Definition (LRN) |
|---|---|---|
| $`d_{\text{link}}`$ | Link distance | p95 of the distance from a real lift station to its nearest run end |
| $`d_{\text{walk}}`$ | Longest walk | p99 of the length of the operating mapped connection ways of no validation resort |
| $`\varepsilon_z`$ | Height noise | *Height tolerance* |
| $`h_{\text{transfer}}`$ | Transfer height | p95 of the height difference of two stations of different lifts at most $`d_{\text{link}}`$ apart |

Walks exist only at lift stations: between a station and another lift's station or a node within $`d_{\text{walk}}`$, never between the two stations of one lift, never between two nodes neither of which is a station and never to a point of a run's line that is no node of it; runs join only by sharing a node.
For a pair at distance $`d`$ whose end lies $`\Delta z`$ above its start, it is

- **gentle** when $`100\,\lvert\Delta z\rvert \le t_{\text{blue}}\, d`$;
- a **cliff** when $`100\,(\lvert\Delta z\rvert - \varepsilon_z) > \text{cap100}_{\text{black}}\, d`$;
- a **transfer** when both ends are stations of lifts no single lift joins and $`d \le d_{\text{link}}`$.

The climb $`c = \max_{0 \le t_1 \le t_2 \le 1} \big(h(t_2) - h(t_1)\big)`$ along the straight line over the bilinear terrain is exact from its values at the ends, the patch edges and each piece's stationary point; a line over unknown terrain is no walk.
A direction $`u \to v`$ is a walk when its ends are one place, or when its line lies over known terrain, is no cliff, is gentle wherever $`d > d_{\text{link}}`$ and climbs $`c \le \varepsilon_z`$, and no path of run sub-edges alone leads from $`u`$ to $`v`$, since there the skier skis. So a walk leads both ways, downhill only where its ends differ in height by more than $`\varepsilon_z`$ or a ridge or hollow on the way climbs beyond it.

**Completing transfer**. For the import of real resorts only, once these walks stand, a second pass builds a transfer $`u \to v`$ climbing beyond $`\varepsilon_z`$ where riders leave a real lift at $`u`$ and board another at $`v`$, the pair a transfer over known terrain and no cliff that no path of runs, rides and walks joins; candidates go least rise $`z_v - z_u`$ first, each built only where no path leads from $`u`$ to $`v`$ after those before it. Slope nodes, drawn lifts and proposed lifts never take part, so planning never builds one.

The distance of two points is $`d = M \sqrt{(\Delta\lambda \cos\bar\varphi)^2 + \Delta\varphi^2}`$ with $`M`$ the metres per degree (*Local metric frame*) at their mean latitude $`\bar\varphi`$, so a walk depends only on the objects it compares; a lift's horizontal length is this distance of its stations.

### Pass-through nodes

**Degree** (definition). Counted over the slope pieces and never over walks, a node $`n`$ has an in-degree $`\delta^-(n)`$ and an out-degree $`\delta^+(n)`$: each slope adds one to the out-degree of its first chain node, one to the in-degree of its last and one to both at each inner chain node. A node that is no lift station with $`\delta^-(n) = \delta^+(n) = 1`$ is a **pass-through node**; every other node is a lift station, an end of a run, or a junction where at least three slope pieces meet.

**Lift reach.** With $`L`$ the stations where riders leave a lift, $`B`$ those where riders board one and $`W`$ a set of walks of the walk rule, $`R(W) \subseteq L \times B`$ holds the pairs $`(u, v)`$ such that a path of run sub-edges and walks of $`W`$, no ride and no completing transfer, leads from $`u`$ to $`v`$.

**Joining** (the import of real resorts only). Once the ends are joined, carried on and landed and every crossing shares a node, and before the completing transfers, let $`p_1, \dots, p_m`$ be the pass-through nodes the import made, in the order of their ids, $`W_0`$ the walks of the walk rule and $`W_p`$ those with an end at $`p`$. With $`W \leftarrow W_0`$, each $`p_i`$ in turn is removed with its walks, $`W \leftarrow W - W_{p_i}`$, where $`R(W - W_{p_i}) = R(W_0)`$, and stays with them otherwise. Every unbroken chain of slopes, each next one starting at a removed node the last one ends at, becomes one slope: its chain nodes are its pieces' in order without the removed ones, its line their lines in order, and its sources all of theirs in skiing order; its name and identity are those of its single longest original piece by length along its line, the higher of equal ones, and so is its difficulty, held on the joined line as an edit holds a mapped class (*Graph edits*). A chain stops before a piece that would lead it back to one of its own nodes.

### Core resort

Strongly connected components follow from Tarjan's algorithm (W Tarjan 1972). Runs only descend and a walk climbs at most the noise, so a circuit gaining height takes a lift, and every component holding both stations of a lift is a **core area** (definition): $`\mathcal{A} = \{\, K \text{ SCC} : \#\{\ell : \ell \subset K\} \ge 1 \,\}, \qquad \mathcal{C} = \arg\max_{K \in \mathcal{A}} \lvert K \rvert`$.

With $`R`$ the nodes reached from a core area, an entity $`e = (u \to v)`$ is exactly one of:

| Property | Definition |
|---|---|
| In core | $`\text{scc}(u) = \text{scc}(v) \in \mathcal{A}`$ |
| Dead end (one-way trip) | not in core and $`u \in R`$ |
| Disconnected | not in core and $`u \notin R`$ |

A lift that rides down lies in one component with both its stations, so it is always in core; the properties are undefined while $`\mathcal{A}`$ is empty.

- **Objects of a core area** (definition). An entity in core belongs to its core area, and a loose entity to the core area nearest it in the plane,
- ```math
K(e) = \arg\min_{K \in \mathcal{A}} \; \min\Big(\min_{p \in V(e)} d\big(p, S(K)\big),\; \min_{q \in V(K)} d\big(q, S(e)\big)\Big) ,
```
- with $`V`$ the vertices and $`S`$ the segments of the plan lines, since no network distance exists for a loose entity. Core areas are ordered by summed lift length, longest first, which breaks exact ties, so the figures of all core areas add up to the whole design.
- **Name of a core area** (definition). The loaded resort listing most of its real lifts, the first loaded on a tie, unless an earlier core area holds that name or it holds a number; else the nearest free place to its highest lift station (*Names*).

## Automatic extension

Inside a polygon $`A`$ the planner searches for **slopes first** and then the lifts that serve them, one round at a time on the extension grid of step $`2h`$.

### Run fields

1. **Sources.** Every network $`A`$ touches (an SCC holding a lift and a node inside $`A`$, grown by earlier rounds); its places a skier without black reaches (*Design patterns*) are the sources: the cells of each non-black run starting at such a place and of such nodes and stations, so a new lift starts or ends where blue and red skiers are.
2. **Fields.** Per class, two multi-source least-cost fields with the length, grade and cross-slope terms of *Edge cost*, whose predecessor pointers are the slopelines (W Douglas 1994): $`\Phi^{\downarrow}_\kappa`$ on the reversed graph, the cost to ski from $`\mathbf{x}`$ into the network (a new top), and $`\Phi^{\uparrow}_\kappa`$ on the forward graph, the cost to ski from the network down to $`\mathbf{x}`$ (a new valley station). The earthwork term enters when a slopeline is re-routed.

### Candidate stations

With $`\Delta z`$ the drop to the network, $`\alpha`$ the aspect weight and realism $`\psi = \Phi_{\text{ideal}} / \Phi`$, the cost at the target grade over the field cost:

```math
\text{typicality}(\mathbf{x}) = \Delta z \cdot \alpha \cdot \min(\psi, 1) \cdot \min(1, 2F(\Delta z)) \cdot \max_{\tau \in \{\text{chairlift}, \text{gondola}\}} p_{S_{\text{top}},\tau}\, p_{z_{\text{top}},\tau}
```

with $`F`$ the vertical distribution of real chairlifts and the last factor the station commonness (*Commonness of a lift line*); the distance to the network enters only as the length of the lift the score ranks.
Candidates are the local maxima of typicality within the suppression radius $`r_{\text{nms}}`$ (LRN: median distance from a real lift top to the nearest other top), inside $`A`$, with $`\Delta z > 0`$ and $`\psi > 0`$, and at least $`r_{\text{in}} = \min_\tau L_{p1,\tau}`$ from the network, the shortest line the type rule admits.

### Run gates

A slopeline is **re-routed by the router of *Sketch → slope routing***, its ends snapped onto its stations within $`d_{\text{merge}}`$, and draped, measured, labelled and gated on that final line:

| Gate | Threshold |
|---|---|
| Drop | > 0 |
| steep300 | ≤ class cap300 |
| Glide | push $`P \le \varepsilon_z`$ (*Glide*) |
| Earthwork | no unrealistic stretch longer than $`w_{\text{short}}`$ (*Earthwork*) |
| Inside $`A`$ | the whole run |

Length, cross-slope and climbs reject and rank no run beyond the push and earthwork they cost.

**Strictly inside.** A line lies strictly inside $`A`$ iff it meets $`\partial A`$ nowhere and a vertex lies inside. Two closed segments meet iff they cross properly, $`\mathop{\mathrm{orient}}(b_0, b_1, a_0)\cdot\mathop{\mathrm{orient}}(b_0, b_1, a_1) < 0`$ and $`\mathop{\mathrm{orient}}(a_0, a_1, b_0)\cdot\mathop{\mathrm{orient}}(a_0, a_1, b_1) < 0`$, or an endpoint of one lies on the other, so a line touching the boundary is never inside.

### Lift and system

1. **Type.** The lift runs from the run's network end to its fresh end, of the fitting type (the type rule of *Typical and extreme ranges*) that ranks first by the type mix of *Build loop*.
2. **Lift constraints.** Both stations and the line lie inside $`A`$, the line crosses no lift, the new station lies farther than $`d_{\text{merge}}`$ from every other station (else it is that station), and its line keeps the climb of *Line of a generated lift*. The station separation $`s_{\text{sep}}`$ (LRN: median distance from a real lift top to other lifts' stations) never rejects.
3. **More runs.** Further runs of other classes from or to the new station are added when distinct (mean gap > $`\delta_{\text{run}}`$, LRN: the p5 mean gap between distinct real runs starting within $`d_{\text{link}}`$ of one top), no shorter than the short window $`w_{\text{short}}`$, and gated, and the first non-black one is added at an all-black station even when not distinct. From a new top also, per class, the cheapest slopeline to every node of the grown networks below it. A station whose lift spans $`\ell`$ holds about $`\nu_{\text{run}} \ell`$ of run: after its own runs, it takes first the shortest slopeline of each class it lacks up to $`n_{\text{cls}}`$ classes, then the rest shortest first, each when distinct and unless it overshoots by more than the length still lacking. A slopeline several classes find on the same cells counts once and is routed as each. Further runs are offered only to a station whose own run and lift form a system.
   **Stations beside a run.** A new station **stands on** a run of the grown design passing farther than $`d_{\text{merge}}`$ and at most $`d_{\text{link}}`$ away, or at most $`d_{\text{walk}}`$ where the connecting slope would be one piste with a run of its class, and moves onto its nearest place; a station left beside a run within $`d_{\text{link}}`$ that no connecting slope joins places no system. Every station and run end a proposal makes stands where accepting lands it (*Graph edits*): within $`d_{\text{merge}}`$ of a slope line on the line's chain node within $`d_{\text{merge}}`$ along it, the proposal's own nodes on that line counting, else at its foot on the terrain; a system of which accepting would still move a node, its nodes beside a slope landed exactly as accepting lands them, places no system.
   **Connecting slopes.** Every pair of a place on a run and a station inside $`A`$ within $`d_{\text{walk}}`$, with no cliff and no climb beyond $`\varepsilon_z`$ between them, and on gentle ground beyond $`d_{\text{link}}`$, gets a straight connecting slope from the upper end down, gated as every generated run at the class of its steep300 (no unjoined dead end beside a new station). This holds for new stations against the grown design's runs and for new runs against every station, a station nearest a new run at an end left to that end's node, except a station riders do not board beside a new end of the run's own that is no station, which no walk joins to it (*Walks*); a failing further run is not proposed, and a failing station or own run places no system. A system beside a run of a system admitted in the same round waits for the next round. A place within $`d_{\text{merge}}`$ of a node is that node, so runs meeting at a node get one connecting slope.
   **One piste per run in a system.** The system's runs are merged by *One piste per run* exactly as a join's, easiest class and longest first, in the first of the two orders that keeps its own run. Its **own way down** is its own run's pieces with the runs they ride; a system without one places no system.
4. **Capacity** is that of *Ride time and capacity* at $`n_\tau`$ and never rejects or ranks.
5. **Station sites.** A station's site is every DEM cell centre within $`d_{\text{link}}`$ of its cell's centre, with the steepest grade $`g_{\max}`$, the relief $`h_{\text{rel}} = \max z - z_{\text{station}}`$, and the rock share $`\rho`$ of cells steeper than $`g_{\text{rock}}`$ (LRN: the steepest DEM-cell grade any real learning run crosses). Their distributions over the stations of the generatable real learning lifts, per role (top or bottom), are learned (LRN). A proposed station whose site lies beyond the observed maximum of any measure for its role, or is not wholly loaded, is not buildable; within that support, the upper tail of $`g_{\max}`$ times the two-sided tail of $`h_{\text{rel}}`$ ranks a fresh station, and $`\rho`$ ranks only a join's tops (*Connecting resorts*). A station the user places is never refused for its site.
6. **Score.** What a system opens for what its lift costs:

```math
\text{score} = \frac{|A_{\text{new}}|}{\ell_{\text{lift}}} \cdot \Delta z_{\text{lift}} \cdot \alpha \cdot \beta_{P} \cdot \gamma \cdot \chi
```

$`|A_{\text{new}}|`$ is the area of the skiable cells in the strip of its runs, within $`r_{\text{serve}}`$ of a run and nearest a vertex that is not an end (no half discs beyond its ends), and within $`r_{\text{serve}}`$ of no run of the grown design; $`\ell_{\text{lift}}`$ and $`\Delta z_{\text{lift}}`$ are its lift's plane length and rise, $`\alpha`$ the aspect weight of its main run, $`\beta_P`$ the purpose weight of its lift on the grown networks (a station within $`d_{\text{merge}}`$ of a run being a stop of it), $`\gamma = e^{-\bar P / \varepsilon_z}`$ the glide factor of its runs' mean push and $`\chi`$ their graded share. No tail probability enters, since a product of them would spend the room on the commonest lines wherever they stand.

### Build loop

- Each round plans its systems on the networks earlier rounds grew and admits its best one; a system only an aerial tram may serve ranks after every system a chairlift or a gondola may serve.
- **Type mix.** Of $`n`$ lifts with $`c_\tau`$ of type $`\tau`$ before the next, the mix with the next of type $`\tau`$ is as common as $`M_\tau = \min\bigl(1,\ 2\,P(X_\tau \ge c_\tau + 1)\bigr), \qquad X_\tau \sim \mathrm{Bin}(n, \pi_\tau)`$, and the fitting types of a line rank by $`\pi_\tau \hat f_\tau \cdot M_\tau`$, a rank and never a cap; the score carries no mix factor. Joining lifts count toward their own tool's mix.
- **SCC gate.** Both ends of each run and lift of a system lie in one SCC holding a network $`A`$ touched; every network keeps a component of its own (no SCC of the grown design holds nodes of two networks, and all of a network's nodes lie in one); and every generated top is reached from a network without black, while a black hill whose bottom only black reaches stays. Extension thus never splits a network and never joins two. A system whose further runs fail the gate keeps those the gate admits in order and is ranked again.
- **Ranking.** Each system takes the fitting type whose climb its line keeps that ranks first under the current mix and is scored for it; the highest score is picked, systems whose top leads somewhere on the proposals before it first, exact ties in a fixed order.
- **Room.** The skiable cells of a round are those its run fields reach from the grown networks in either direction. The extension holds $`n_{\text{lift}} |S_0|`$ lifts (LRN), with $`|S_0|`$ the skiable area within $`r_{\text{serve}}`$ of no run of the design before it, and a round admits a system only while $`N_{\text{gen}} + \tfrac{1}{2} < n_{\text{lift}} |S_0|`$ and the system newly serves a cell. The rounds stop when the room is filled or nothing is admitted.
- **Leading somewhere.** On the finished extension, every lift whose top has fewer than two ways on and through which no later system reaches the network is removed with the runs from its top, proposals that then lack a station or fail the SCC gate go too, dependencies are found anew, and this repeats to a fixed point.
- **Dependencies.** A system depends on the earlier systems whose stations it uses and their dependencies, and otherwise on the fewest earlier systems it reaches the network through, found by leaving out groups latest first and halving any group it cannot do without; how close another run passes never makes a dependency.

### Connecting resorts

On a lasso $`A`$ touching $`m \ge 2`$ networks that hold a whole lift, the planner joins all of them into one network a skier crosses both ways by skiing, walking and riding lifts up, never down, except by the two-way lifts of the last resort.
A join is a set of **systems**, each a lift with its own run from its top back to its bottom, offering an arc up by its lift and an arc down by its run alone, and of **runs skied alone**.

- **Stations** are the networks' nodes inside $`A`$, the cells of a square lattice over $`A`$ of spacing $`s_{\text{sep}}/\sqrt{2}`$, or $`s_{\text{sep}}`$ where that lattice holds more pairs within $`L_{\max}`$ than the pair budget $`P_{\max}`$, and the peaks of $`A`$, the highest cells within $`r_{\text{nms}}`$; a lattice cell or peak holding a node is that node, one within $`d_{\text{merge}}`$ of a slope line stands where accepting lands it (*Graph edits*), at its foot or on the chain node it lands on, so its runs are routed to that place, and one a lift ends at stands on a buildable site for its role (*Station sites*). A station holding nodes of both networks is a start, so every chain rides a system.
- **A system edge** joins two stations within $`L_{\max}`$ whose run could glide, $`\Delta z + \varepsilon_z + \eta_c \ge \mu\,\ell`$ (*Glide*); it offers its lift arc only where the type rule admits a lift on a line that climbs as real lifts do, measured at the stations' own positions, and its run arc alone otherwise. Its rarity is $`\rho = -\ln C_\tau`$ of the type of highest posterior.
- **The systems in view.** Systems leaving a top within each compass sector form a group ranked from the lowest bottom up, and those reaching a bottom a group ranked from the highest top down, chairlift and gondola lines before tram-only lines; at depth $`d`$ the first $`d + 1`$ of every group still held are in view, and a system that fails or is excluded brings the next one into view, its run arc staying.
- **The join** is the cheaper of two unions, the cheapest directed path between the networks and then the cheapest path back with the first path's lifts free, or the reverse (W Dijkstra 1959), at the least depth where both exist, found by bisection. With $`n`$ stations, $`\rho_{\max}`$ the largest rarity and $`\delta = 1 - \gamma\chi`$ the deficit of a system's run (1 until routed), a lift arc costs $`1 + (\rho / \rho_{\max} + \delta) / (2(2n + 1)^2)`$, a run arc $`(1 + \delta)/(2(2n + 1)^2) + \beta/(2n + 1)`$ with $`\beta = 1`$ while its run is black or unrouted and 0 once routed blue or red, and a lift ridden free costs $`(1 + \delta)/(2(2n + 1)^2)`$. As the two paths hold at most $`2n`$ arcs, the fewest lifts come first, then the fewest black runs across, then common lifts, gliding and normally graded runs and the fewest runs; an unrouted run ranks as the worst routed one, and every bound restarts when a cost is learned. Run arcs of edges no lift may serve join only where no other join exists.
- **Each system's run** is the cheapest slopeline of an admitted class from top to bottom, re-routed and gated by *Run gates*: first the easiest of blue and red whose slopeline keeps that class's cap on the planning terrain, else the hardest of them with a slopeline, black only where neither has one, then the others in the order blue, red, black; the first that passes is kept. The slopelines from one top come from one search bounded by a cost doubling from the plane distance to the farthest bottom until every bottom is reached or no new cell is. Each lift is the joining lift of the admitted types, highest posterior first, the one the type mix admits else the first, whose line keeps its climb, inside $`A`$ and in conflict with no lift, at $`n_\tau`$.
- **Failures.** Lifts are checked before runs: one whose line leaves $`A`$, conflicts with a design lift or fails its climb loses its lift arc. A system with no admitted run leaves the graph, and a lift conflicting with an earlier join's lift loses its arc for this join only. Each step builds the cheapest join together with one alternative per system it uses, and every bound of the search restarts from depth 0 and cost 0 when a system comes into view.
- **Conflicting pairs.** Two systems of one chain whose lifts conflict exclude only the chains riding both: the branch splits into one without each (W Lawler 1972), each from depth 0, and a branch leaves when no chain is left with everything in view; every step removes a system or excludes a pair, so the search ends.
- **One run per line.** A run of a built join that a longer run from the same start follows within $`\delta_{\text{run}}`$ on average and passes at its end within $`d_{\text{merge}}`$ is left out, its end becoming a stop of the longer run; runs are compared longest first.
- **No braids.** A run braids with a longer run of the join or a design run that it properly crosses at least twice beyond $`d_{\text{merge}}`$ from its start, each crossing farther down both lines. The braid spans its first to its last crossing, widened to the stretch where the two are one piste. The run meets the other line at a node near the foot of the first contact and leaves it at a node near the foot of the last, a node within $`d_{\text{merge}}`$ being that node, the piece above or below left out where the other line carries the skier past the run's start or end. A piece is the run's own line up to where it leaves it, within the short window around the contact, and then a crossing routed for its class along the straight sketch to the node, or straight where closer than one step. Every piece is gated (*Run gates*), a piece below entered with the head carried down the other line, and must be no piste with it, and a branch, a piece below or one above from a node where the run left another line, no shorter than the short window; otherwise the node steps along the other line by $`d_{\text{merge}}`$ out to the short window, nearest first. Where no piece below holds or it is shorter than the short window, the skier continues on the other line; where no other piece holds, the run is refused. Runs are taken longest first, and every piece is examined again.
- **One piste per run**. A run's belt is its centreline widened by half its width $`W`$ (*Slope width*), and two belts overlap where the centrelines lie closer than the sum of the half-widths, measured from every vertex of each to the other's segments and ending exactly where that margin crosses zero. Overlaps parted for less than the short window are one braid, unless the ground between the branches rises more than $`\varepsilon_z`$ above both (a hill). Two runs lie side by side where they braid, both running down, for more than the short window along either line; such a run is one piste with the other on that stretch, ending where its belt meets the other's, at a stop, and starting again where they part as a branch, the pieces built and held as in *No braids*. Runs are taken easiest class and longest first, so a shared piste keeps the easier class; a refused run is left out whole (strict). Where runs are left out, the merge runs again with them first in their class, and the first order that holds is taken: one that still joins the networks, keeps every lift's own way down and crosses at no harder class. A join holding in neither order is none, and the systems the first order leaves out leave the search of that pair.
- **Shared stations.** A new station within $`d_{\text{link}}`$ of another lift's station, over known ground climbing $`c \le h_{\text{transfer}}`$ in each direction (*Walks*), moves onto it, nearest first, and the join is built again, kept only when every system still builds and the networks are joined.
- **Landing.** Every node a join makes or moves lands as an extension's nodes do (*Stations beside a run*); a station that would land on a chain node of a line is that node or is not moved there, and a node where runs meet (*No braids*) stands on a line's chain node within $`d_{\text{merge}}`$ along it, else at its foot. A run of the join passing a node of the join within $`d_{\text{merge}}`$, farther than $`d_{\text{merge}}`$ along it from its ends, is led through that node and split there into pieces, each gated, the lower entered with the head carried down the upper; a last piece shorter than the short window leading to a node nothing else of the join reaches is left out, the run ending at the node it passes, and where another piece fails or is shorter than the short window the run stays whole; the pieces are kept only while the networks stay joined and no more runs lie side by side. A join of which accepting would still move a node, merge it into another or lead a line through one, all nodes landed as accepting lands them, is no candidate; such a two-way lift cannot be built, and such a further run is not kept.
- **The search budget.** Each verifying round routes its runs in one or two passes, promising classes first; the search routes at most $`B_{\max}`$ passes (the bound within which the must-join pairs join on every lasso), a round that could pass it is not started, and from then on no chain search runs again; a pair left unjoined is joined by the last resort.
- **Stations where the runs part** (a new top moves down to where its runs split, a new bottom up to where they meet). After one piste per run, tops first and then bottoms, the **paths** of a station are every way along the join's runs away from it, down from a top and up from a bottom, branching into every run leaving within $`d_{\text{merge}}`$. With two or more paths, the first is the **trunk**, and the **split point** is the least arc $`s`$ along it of its last vertex before its belt parts from another path's belt, capped by the first point within $`d_{\text{merge}}`$ of an end of another run of the join, of a path's unconnected far end or of another lift's station; within $`d_{\text{merge}}`$ of the station it is the station. The station moves to the trunk at $`s`$, else to $`s - d_{\text{merge}}`$, $`s - 2 d_{\text{merge}}`$ and on while beyond $`d_{\text{merge}}`$; a top also tries the crest point its lift lines move it back to when that lies within $`d_{\text{merge}}`$ of the trunk point. At the new point, runs wholly above go, runs passing it are cut and gated anew, runs below stay, and every lift is built again as the joining lift of its new line, never a tram where a chairlift or gondola stood. A move holds when the cuts pass, every lift keeps its climb and own run, the networks join and no two runs become one piste; otherwise the station stays, ranking its join lower. A mid-station or a station a run of the join reaches at a top or leaves at a bottom stays.
- **The join built** (least landscape development, W Alpine Convention Tourism Protocol Art. 14(2)). The first chain that builds whole opens a set of candidates: each built chain is excluded, and the search builds every further chain of no more lifts whose runs are routed already and, while every candidate needs black, every chain of any number of lifts that skis no routed black run; it stops at a chain of more lifts or one needing an unpromising route. A candidate a skier crosses only on black is no join, black being only a further slope, and the runs routed black it skis across leave the search. The join is the candidate of, in order, the fewest lifts; the easiest crossing, the least class $`c`$ at which the networks lie in one SCC over the lifts ridden up, the walks and the slopes up to $`c`$; the fewest stations left above where their runs part; the fewest new tops on a rocky crest, a site with $`\rho > 0`$ and $`h_{\text{rel}} \le \varepsilon_z`$ (ranked below, never refused); the least built length $`\sum_{\text{lifts}} \ell + \sum_{\text{runs}} L`$; and the first found.
- **Further runs from the new tops**. Once joined, every new top opens the blue and red runs the terrain offers in every other direction, each ending where it first meets the design. Per class, the slopelines are one per king step off the top continued by the class's field down to the nearest place within $`d_{\text{merge}}`$ of a node or run not leaving the top, plus the top's least-cost slopeline to every such place, cut where it first meets one. The heading of a line points to its point the short window $`L_w`$ down it; two lines at angle $`a`$ with half-widths $`h`$, $`h'`$ part within the short window where $`2 \sin(a/2) > (h + h') / L_w`$. Slopelines are taken farthest heading first, with the narrowest half-width, and one not parting from all taken before is not routed; the rest are routed, snapped, gated and kept only blue or red and no shorter than the short window, then kept, farthest heading first, when parting by the built half-widths, beyond $`\delta_{\text{run}}`$ on average from each run of the top, and neither braiding nor lying beside a run of the design or the joins. No lift is added for them.

The networks are joined pair by pair, the largest pair first. When the networks left cannot all be joined and lifts of a join conflicted with systems their searches tried, that join is searched again for its cheapest chain without all of those lifts and every later join anew; otherwise the next pair is joined first, and when no pair is left the step before is searched again. Each repeat excludes the chain it replaces, so the search ends.

**Two-way lifts, the last resort** (a lasso touching two or more networks always joins them). When no sequence of joins ends with one network within the budget, the search runs again and a pair no chain of systems joins may be joined by **two-way lifts** of the generatable types (gondola and aerial tram), ridden down as well as up and without a run of their own: the cheapest undirected path at the lift-arc cost with $`\delta = 0`$ (W Dijkstra 1959) over the system edges and the station pairs whose run could not glide, each lift of a two-way type its line admits, highest posterior first, inside $`A`$, conflicting with no earlier lift and keeping its climb. Two conflicting lifts of one chain branch the search, each branch without one of them. No join exists only when not even two-way lifts link the groups inside $`A`$.

## Graph edits

Every derived quantity (route, class, width, capacity, pylons, core membership) is a function of the geometry, so every edit determines it anew.
A real slope's mapped difficulty, a real lift's published capacity, a real chairlift's published seats, and a difficulty, a circulating lift's capacity or a chairlift's seats the user sets are taken as given instead; a capacity holds until an edit changes the lift's geometry or type, and seats until an edit changes its type.
An edit makes a line of steep300 $`s`$ **steeper** when its new $`s'`$ satisfies $`(s' - s) \cdot w_{\text{long}} / 100 > \varepsilon_z`$, its steepest window dropping more than the height tolerance beyond before.
A mapped or set class $`\kappa`$ holds while the edited line keeps $`s' \le \text{cap300}_\kappa`$ or is not made steeper, and beyond both the slope takes its class from the terrain; an edit that leaves a line beyond the black cap that it made steeper or newly built is refused.

- **Node move.** Every endpoint in the moved node's cluster moves with it: each lift ending there is rebuilt, and each run through it is re-routed with its previous line resampled to the $`n_{\text{sk}}`$-point sketch the router is fitted on and only the moved end replaced, as its own class and as the next steeper class only where its own has no admitted route.
A run or lift joined to the node only by a walk stays. A run with no descending route to the new position keeps its geometry exactly and detaches at its old end; nothing is interpolated.
- **Snapping.** A node moved within $`d_{\text{merge}}`$ of another node merges with it; else within $`d_{\text{merge}}`$ of a path's centreline, the nearest such path is split there by an insert and the node merged onto it, and a placed station lands the same way.
On every change, every station and slope end lands so on each path passing within $`d_{\text{merge}}`$, nearest first (an imported run end stays where landing would add more than $`\varepsilon_z`$ of push, *Glide*), and slopes that cross share a node, so landing again changes nothing and a saved design loads as saved.
- **The final line.** Wherever a routed run's end is placed onto a node after routing, its final line must pass the router's admission: drop > 0 and steep300 ≤ cap300 of its class, on known terrain. A sketch whose two ends snap to one node is infeasible.

**Chain operations.** A path is a chain $`[n_0, \dots, n_N]`$ whose segments each join two distinct nodes:

- **Merge:** the nodes become one at the median of their positions; infeasible above a span of $`d_{\text{walk}}`$ (LRN reuse), and when a re-routed incident segment has no descending route; zero-length segments collapse.
- **Delete:** an interior node fuses its two segments, a clean endpoint of a multi-segment path trims that end; lift stations, shared junctions and sole segments are infeasible.
- **Cut:** removes the segment between two adjacent nodes, splitting the path.
- **Insert:** splits the centreline at a projected point by a new node, or yields the chain node within $`d_{\text{merge}}`$ along it.

## Route planning

For a difficulty cap $`\kappa_{\max}`$, harder slopes are **removed before searching**, so "shortest, max red" is a true optimum over blue and red; walks and lifts stay. Each criterion is a lexicographic order of whole-number costs, counted in units of the position resolution (ENG):

| Criterion | Costs, most important first |
|---|---|
| Fewest lifts | lift rides, a ride down counted as one; rides down; distance skied and weighed distance walked |
| Shortest slope | rides down; distance skied and weighed distance walked; total drop $`\sum_e \lvert\Delta z_e\rvert`$ over its slopes |

A walk $`u \to v`$ of length $`L`$ weighs $`w_\downarrow L`$ where $`z_v \le z_u`$ and $`w_\uparrow L`$ where it climbs, the prescribed walk weights $`1 < w_\downarrow < w_\uparrow`$ of a metre walked downhill and uphill against a metre skied.

Each order is solved exactly with shortest-path searches (W Dijkstra 1959): with $`n`$ nodes, the $`k`$-th search minimises $`c_k(e)\,n + 1`$ over the edges left, $`D_k(v) = \lfloor \mathrm{dist}_k(v) / n \rfloor`$ is the least total of $`c_k`$, and only the edges with $`D_k(u) + c_k(e) = D_k(v)`$ go on to the next cost.
A route never leaves a slope to rejoin it farther down. This is part of the search, a shortest path with resource states (W Irnich and Desaulniers 2005): where the least route breaks the rule, the edge it left the slope by is remembered, and the search repeats over states of a node and the highest point each remembered slope was left at, dropping a state dominated by an earlier one at its node, until no rule is broken.
A route needs two different nodes; where no cap has one, the components name the cause: no chain joins the networks, only the way back exists, or no chain leads between the nodes in their shared network.

### Signs for a guest

A guest leaves a node along a slope edge, a lift ride up or the ride down of a lift that runs both ways, and never along a walk. A lift's boarding stations are its bottom and, for a lift that also rides down, its top.
**Sides.** At a node where slopes part, a skier facing the leaving slopes looks against the middle of the widest gap between their directions; ordered left to right by their turn from that heading, they split into a left and a right side at the widest gap between neighbours that lead on to different nodes, since slopes leading on to the same node still run together. A side $`S`$ lists the lifts $`\ell`$ along its innermost slope way $`e = (u, v)`$, the one its top board names, in increasing order of $`D_\ell(S) = L_e + \min_{b \in B_\ell} d(v, b)`$, with $`L_e`$ the length of $`e`$, $`B_\ell`$ the boarding stations of $`\ell`$ and $`d`$ the least total length of a path over slope and walk edges alone that never touches $`u`$ again, $`D_\ell(S) = \infty`$ where none exists (W Dijkstra 1959); equal distances go by name, and the side keeps the first $`n_{\text{sign}}`$ distinct lifts of finite distance, the number a sign lists per side, fewer where fewer are reached; a side reaching no lift names its own runs.
**Place.** The sign stands where the two sides' innermost slopes first lie apart, each continued from its slope's end along the straightest slope leaving it that it has not yet run along, until none leads on. Along both, at equal distances $`s`$ from the node in steps $`\Delta s`$ (CHOICE), the foot stands at the first $`s`$ where the gap between their centre lines exceeds the sum of their half widths and the middle of the snow between their edges lies off every slope's belt (farther from each segment than half its width there), inside no station's plan, and in the fork, right of the left slope and left of the right one, each judged at its nearest point by its direction there; it faces the bisector of the two slopes' directions there, its left side's boards pointing left and its right side's right, both sides from the same top row down. Where no such $`s`$ exists, because the slopes never lie apart or the snow between them always lies on another slope's belt, the foot stands at the place nearest the node off every belt and inside no station's plan, sought on circles of radii $`k\,\Delta s`$, $`k = 1, 2, \dots`$, each with places $`\Delta s`$ apart taken outward both ways from the bisector of the slopes' directions at the node, so of equally near places the one most in the fork wins: first within the angle between the two directions, out to the farther slope's end, and only then all round; every belt and plan is bounded, so some circle holds a free place. It faces that bisector, at the node's height, so every fork has its sign and none stands on a run. Signs whose feet lie within the wider piste width of a sign of more slopes merge into that sign.

**Piste markers.** A slope's markers stand on its two edges, its centre line offset by half its width either side, square to the line, only where that edge lies off the belt of every other slope of the design, judged every $`\Delta m`$ (CHOICE) along the slope; the free places form stretches along the slope, and a marker stands only on a stretch, so where slopes merge or run side by side the merged piste is marked at its outer edges only.
A ride shows its own lift.
The guest's speed along its heading follows the glide model (*Glide*): gravity along the snow's grade, the ski–snow friction $`\mu`$ and the air drag $`\beta`$; each skating push sets its speed $`v`$ to $`\max(v, v_{\text{push}})`$ with $`v_{\text{push}} = v_{\text{surface}}`$, the surface lift's design line speed, the slowest lift's, so only gravity drives a guest faster and one push carries it along level ground and out of a hollow.
A guest holding forward tucks, with the lower drag $`\beta_t`$ of a tucked skier and no push of its own, and tops out where gravity balances friction and drag, $`g(\sin\theta - \mu\cos\theta) = \tfrac12 \beta_t v_t^2`$ on a grade $`\tan\theta`$; untucked it runs with the upright drag $`\beta`$ to its own balance speed, never braked to $`v_c`$ on its own, which only a run's glide rule assumes.
Its top speed is the prescribed tucked top speed $`v_{\text{blue}}`$ on the typical blue grade $`t_{\text{blue}}`$ and $`v_{\text{rb}}`$ on the typical red or black grade $`\tfrac12(t_{\text{red}} + t_{\text{black}})`$, the class targets $`t_\kappa`$ (*Learned run rules*, in percent); one drag cannot hold both exactly with the real $`\mu`$, so $`\beta_t`$ fits both alike in log speed, the geometric mean of the drag each needs:

```math
\beta_t = \sqrt{\beta_{\text{blue}}\,\beta_{\text{rb}}}, \qquad \beta_k = \frac{2g\,(\sin\theta_k - \mu\cos\theta_k)}{v_k^2}, \qquad \theta_k = \arctan\frac{t_k}{100}
```

A guest boards a lift only by choice, at a station within the merge distance $`d_{\text{merge}}`$ of it in plan, within which a place is the station's own, whatever the heights of the guest and the station.

## Names

Every generated slope and lift is named after a real point of the map near it and the neutral noun of its kind, with a place no other generated name holds and never a number.

- **Segments.** A name is read in NFC without format characters (Unicode category Cf). It splits into station segments at a spaced hyphen or dash and at the commas of a list of places, and a trailing Arabic or Roman number of a segment is its ordinal.
- **Places.** A real point is a named peak, saddle, col, ridge, valley, hut, lake or locality of the map within the terrain window of a resort of the design, at its mapped position (a line or outline at its vertex nearest its mean vertex). Real points are the only places of generated objects; the segments of a resort's name are places that name only core areas.
- **Choice.** A lift is named from its top, a slope from its start and end, places ordered by distance from the nearest anchor (W equirectangular) and a place holding a digit naming nothing. Each place gives the candidate place + Lift or place + Run, so neither a type nor a difficulty appears.
- **Uniqueness.** The **place parts** of a name are its segments without type noun and ordinals, in lower case. The name is the first candidate whose place parts equal none of a real name and neither contain nor lie inside any of another generated or user-set name; when every place is taken, the object gets no name. Unnamed lifts, then slopes, are named in id order.

## Validation

### Protocol

- **Validation set:** continuing the learning order, the first $`N_{\text{val}}`$ areas in AT/CH/FR/IT/DE with a piste length inside the validation range, at least $`n_{\text{val}}`$ lifts and a bounding box in the validation box of longitude and latitude, sharing no feature with the learning set or an earlier validation area (CHOICE). No learned value is fitted on it, and every threshold below is MEAS on it.
- **Router:** *Router accuracy with a forced class*.
- **Capacity:** with every validation capacity treated as unpublished, each real gondola, chairlift and surface lift with a published $`Q`$, once however many resorts hold it, is compared with $`\hat Q`$ by the median $`\lvert \ln(\hat Q / Q) \rvert`$, the shares with $`\lvert \hat Q / Q - 1 \rvert \le r_{\text{near}}`$ and $`\le r_{\text{far}}`$, the near and far capacity tolerances (CHOICE), and the bias $`\exp(\mathop{\mathrm{median}} \ln(\hat Q / Q)) - 1`$, over all of them and per type, beside the baseline $`\hat Q = Q_{p50,\tau}`$ (MEAS); an aerial tram takes no part, as no step of the planner, its learning or its validation reads a tram's published data.
- **Pylons:** every real validation lift (*Pylon placement*).
- **Half rebuild:** with each feature at its length-weighted centroid, the features on one side of the median lift centroid along their long axis are kept, and the box of the hidden ones is $`A`$. An attempt is an *opportunity* when a kept core area has a node in $`A`$ and the hidden half holds a real generatable lift, a screen and no feasibility proof; an *empty* attempt proposes nothing and is counted apart. *Recall* is the share of hidden serious lift tops matched one to one (W Kuhn 1955) to generated tops within the recall radius $`r_{\text{rec}}`$; *coverage* the share of hidden run length within the coverage radius $`r_{\text{cov}}`$ of a generated run (both match radii CHOICE) and *precision* the reverse, over pieces of at most one routing step; *usefulness* the share of opportunity attempts proposing a system.
- **Names:** every real lift and run whose map name yields a place is named by the rule from every other place, its own left out; the *score* is the share named after a place of its real name, beside the *baseline* chance of a random place no farther than the nearest right one and the score of one-segment lift names anchored at the bottom; the extraction *precision* is the share of real places in a random sample of $`n_{\text{pl}}`$ extracted places (CHOICE), labelled by inspection; and the *distance* from each new object of the half rebuilds and connect cases to its place is reported (MEAS).
- **Connecting resorts:** each must-join pair names a top station in each of two resorts: Piz Val Grondabahn (Ischgl) and Champatsch I (Scuol), Gampbergbahn (Ski Arlberg) and Alblittkopfbahn (Kappl), and Furglerblick (See) and Pezidbahn (Serfaus Fiss Ladis). The lasso is the box around the two stations padded by the pair's own padding, plus $`n_{\text{seed}}`$ lassos whose sides each shift by up to the jitter share $`j_c`$ of the padding, one per seed (CHOICE). A pair is *joined* when afterwards both stations lie in one SCC of the graph without downhill lift rides.

### Half-rebuild results

| Metric | Definition (MEAS) |
|---|---|
| Attempts | half-rebuild attempts, opportunity and empty ones counted apart |
| Usefulness | share of opportunity attempts that propose a system |
| SCC gate | non-empty attempts whose proposal passes the SCC gate, out of all non-empty attempts |
| Systems per resort | median admitted systems per attempt |
| Recall @ $`r_{\text{rec}}`$, Coverage @ $`r_{\text{cov}}`$, Precision @ $`r_{\text{cov}}`$ | medians over the attempts |
| Generated mix | count and share of generated chairlifts, gondolas and aerial trams, against $`\pi_\tau`$ |

Medians include empty attempts. One real layout is one plausible answer among many, so what matters is that the connectivity gate holds, every generated lift keeps its climb, its type's extreme range and its carrier capacity, generated runs fall where real runs are, and opportunity attempts usually propose something.

### Regression thresholds

The minimum bar every re-learning and model change keeps, each threshold $`\theta`$ MEAS (*Protocol*):

| Model | Threshold |
|---|---|
| Learning | every learned table and learned or derived calibration value, regenerated under the published fitted values, within the relative tolerance $`\theta_{\text{learn}}`$ of the published value (class boundaries within $`\theta_b`$ percentage points), every text equal; the fitted values are reproduced by repeating the deterministic fit |
| Router | routed share ≥ $`\theta_{\text{routed}}`$; median distance to the real run ≤ $`\theta_{\text{dist}}`$; every returned run within its class cap300; automatic difficulty within one class of the mapped label for a share ≥ $`\theta_{\text{label}}`$ |
| Lifts | a share $`\ge \theta_{\text{strict}}`$ of the real validation lifts of $`k_L\,s_{\min}`$ or more strictly feasible over the shown ground of their whole loaded resort; clearance and span per type; catenary mid-span sag equal to $`f = \text{sag}\cdot L`$ on level and inclined spans; the reversible-tram capacity formula |
| Connectivity | SCC gate cases; every automatic walk joins a lift station to another lift's station or a slope node where no path of run sub-edges leads, both ways but where a direction climbs beyond $`\varepsilon_z`$, which only a completing transfer between two real lifts does |
| Automatic extension | usefulness ≥ $`\theta_{\text{use}}`$; SCC gate in every non-empty attempt; every generated element strictly inside $`A`$; every generated lift strict, in its type's extreme range and at its carrier capacity; the generated mix over lines both a chairlift and a gondola may serve within $`m_\tau(n)`$, the p99 of $`X_\tau`$ (*Build loop*), of the learned shares, reported and never a bar |
| Capacity | median $`\lvert \ln(\hat Q / Q) \rvert \le \theta_{\ln}`$, at least the share $`\theta_{\text{near}}`$ within $`r_{\text{near}}`$ and $`\theta_{\text{far}}`$ within $`r_{\text{far}}`$, $`\lvert\text{bias}\rvert \le \theta_{\text{bias}}`$; per type median $`\lvert \ln \rvert \le \theta_{\ln,\tau}`$ for chairlifts and for gondolas; surface lifts bounded by the type-median baseline; over gondolas, chairlifts and surface lifts only; every gated median at most the rounded type-median baseline's |
| Names | every generated object of the half rebuilds and connect cases is a real point plus the noun of its kind, with no digit and no place part equal to a real name's or containing or inside another generated name's |
| Connecting resorts | each must-join pair joined on its lasso and every jittered lasso, every time, by built blue and red slopes, with both top stations in one SCC over the lifts ridden up, the walks and the blue and red slopes; the Zugspitze and Ehrwald alone joined with no slope, by lifts ridden down; no pair of proposed runs lying side by side as one piste, with each other or with a run of the design |

## Protocol register

These values fix only the experiment, never a planning value; the one exception is the terrain resolution, which fixes how finely the terrain is sampled.

| Area | Protocol values (CHOICE) |
|---|---|
| Terrain resolution | the step floor $`h_0`$ and ceiling $`h_1`$, the resample at $`h_1`$ and the difference step $`h_1 / 2`$ (*Local metric frame*) |
| Learning and validation | the learning set (*Learning from real resorts*); the validation set, the half split, the match radii and the connect lassos (*Validation*); the router validation runs and sketches (*Router accuracy with a forced class*); the coordinate search, its samples and the resolution study (*Edge cost*) |

## References

- Medek, M., *Ski Resort Designer*: belt model, side slope, edge cut and fill, minimum and maximum belt widths per difficulty: https://github.com/MichaelMedek/ski-resort-designer
- FIS, *International Competition Rules, Book IV, Joint Regulations for Alpine Skiing* (2022), rules 702.3, 802.2, 902.1 and 1002.1, course widths: https://assets.fis-ski.com/f/252177/7e44d6152b/icr_nov2022_1.pdf
- SKUS RABU 2025 (Richtlinien Schneesportanlagen) §14, §18, §20–24: https://www.skus.ch/de/recht-2.html
- ÖNORM S 4611 classification excerpt, Tirol Pistengütesiegel report: https://www.tirol.gv.at/fileadmin/themen/sport/berg-und-ski/downloads_berg_und_ski/guetesiegel/Pistenguetesiegel_Bericht.pdf
- DIN 32912 / ÖNORM S 4610: https://de.wikipedia.org/wiki/Skipiste
- Alpine Convention, Tourism Protocol (2005), Art. 12 and 14: *Official Journal of the European Union* L 337, 43–48: https://www.alpconv.org/fileadmin/user_upload/Convention/EN/Protocol_Tourism_EN.pdf
- *Piste*: https://en.wikipedia.org/wiki/Piste
- Wikipedia: *Schlepplift* https://de.wikipedia.org/wiki/Schlepplift, *Sesselbahn* https://de.wikipedia.org/wiki/Sesselbahn, *Pendelbahn* https://de.wikipedia.org/wiki/Pendelbahn
- EN 12929-1:2015+A1:2022 (title and scope only; not freely published, so none of its clearances is used)
- OpenStreetMap, *piste:type=connection*: https://wiki.openstreetmap.org/wiki/Tag:piste:type%3Dconnection
- OpenStreetMap, *Piste Maps* (piste:type, direction of downhill ways): https://wiki.openstreetmap.org/wiki/Piste_Maps
- EuroGeographics, *EuroDEM*: https://eurogeographics.org/maps-for-europe/
- Wolfsperger, F., Meyer, F., Gilgien, M. (2021). The snow-friction of freestyle skis and snowboards predicted from snow physical quantities. *Frontiers in Mechanical Engineering* 7:728722. doi:10.3389/fmech.2021.728722
- Shealy, J. E., Ettlinger, C. F., Johnson, R. J. (2005). How fast do winter sports participants travel on alpine slopes? *Journal of ASTM International* 2(7). doi:10.1520/JAI12092
- Catenary: https://en.wikipedia.org/wiki/Catenary
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. doi:10.1007/BF01386390
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. doi:10.1137/0201010
- Mitra, G., Wolfenden, K. (1968). A computer technique for optimizing the sites and heights of transmission line towers — a dynamic programming approach. *The Computer Journal* 10(4), 347–351. doi:10.1093/comjnl/10.4.347
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2(1–2), 83–97. doi:10.1002/nav.3800020109
- Bentley, J. L., Yao, A. C. (1976). An almost optimal algorithm for unbounded searching. *Information Processing Letters* 5(3), 82–87. doi:10.1016/0020-0190(76)90071-5
- Lawler, E. L. (1972). A procedure for computing the K best solutions to discrete optimization problems and its application to the shortest path problem. *Management Science* 18(7), 401–405. doi:10.1287/mnsc.18.7.401
- Irnich, S., Desaulniers, G. (2005). Shortest path problems with resource constraints. In *Column Generation*, Springer, 33–65. doi:10.1007/0-387-25486-2_2
- Penalty method: https://en.wikipedia.org/wiki/Penalty_method
- Chaikin, G. M. (1974). An algorithm for high-speed curve generation. doi:10.1016/0146-664X(74)90028-8
- Catmull, E., Rom, R. (1974). A class of local interpolating splines. In *Computer Aided Geometric Design*, Academic Press, 317–326. doi:10.1016/B978-0-12-079050-0.50020-5
- Douglas, D. H. (1994). Least-cost path in GIS using an accumulated cost surface and slopelines. *Cartographica* 31(3). doi:10.3138/D327-0323-2JUT-016M
- Tobler, W. (1993). *Three presentations on geographical analysis and modeling*, NCGIA Technical Report 93-1; Tobler's hiking function: https://en.wikipedia.org/wiki/Tobler%27s_hiking_function
- Alberti, G. (2019). *movecost*. doi:10.1016/j.softx.2019.100331
- Zevenbergen, L. W. & Thorne, C. R. (1987). Quantitative analysis of land surface topography. doi:10.1002/esp.3290120107
- Horn, B. K. P. (1981). Hill shading and the reflectance map. doi:10.1109/PROC.1981.11918
- Mitterwallner, V., Steinbauer, M., Mathes, G., Walentowitz, A. (2024). Global reduction of snow cover in ski areas under climate change. *PLOS ONE* 19(3). doi:10.1371/journal.pone.0299735
- Scott, D. W. (1992). *Multivariate Density Estimation: Theory, Practice, and Visualization*. Wiley, New York.
