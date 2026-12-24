# 🏔️ Algorithms: Ski Resort Designer v2

This document is the mathematical theory of the planner: terrain, slope routing, difficulty, width, lifts and pylons, connectivity, capacity and automatic extension, and how each model was validated.

**Provenance tags.** Every constant carries exactly one tag. Every planning value is learned from real data (LRN) or derived from engineering practice, norms and theory (ENG, W), and nothing else is allowed; CHOICE marks only the protocol of the learning and validation experiment, which domains and runs values are learned and validated on and how validation measures them, and never a value of the planning mathematics. A learned (LRN) or measured (MEAS) quantity is stated by its symbol and the statistic, population and percentile that define it, never by its value; where a norm or a published source gives a typical range for it, that range is stated with its source.

| Tag | Meaning |
|---|---|
| ENG | Established ski-area engineering design value (lift types, the ropeway capacity definition, geometry) |
| LRN | Learned from 60 real Alpine resorts (*Learning from real resorts*) |
| W | Literature or norm, listed in *References* |
| MEAS | Measured on the held-out validation set (*Validation*) |
| CHOICE | Protocol value of the learning and validation experiment, never a planning value, listed in *Protocol register* |

An **owner rule** is a rule or design value the owner sets where no data, norm or published source fixes one, approved by the owner on the results it gives real resorts; it is named as such wherever it applies, in place of a tag.

---

## Table of contents

- [Notation](#notation)
- [Terrain model](#terrain-model)
- [Learning from real resorts](#learning-from-real-resorts)
- [Polyline geometry](#polyline-geometry)
- [Sketch → slope routing](#sketch--slope-routing)
- [Difficulty classification](#difficulty-classification)
- [Slope width](#slope-width)
- [Lifts: types, catenary, pylons, capacity](#lifts-types-catenary-pylons-capacity)
- [Resort graph and connectivity](#resort-graph-and-connectivity)
- [Automatic extension](#automatic-extension)
- [Graph edits](#graph-edits)
- [Route planning](#route-planning)
- [Names](#names)
- [Validation](#validation)
- [Protocol register](#protocol-register)
- [References](#references)

---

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
| $`n`$ | Persons per carrier (chair or cabin) | — |
| $`W`$ | Slope width | m |
| $`\kappa`$ | Run class (blue, red, black) | — |

Grades are percentages throughout: $`100\%`$ is $`45°`$.
A **run** is a directed polyline $`\mathbf{p}_0, \dots, \mathbf{p}_n`$ in the plane with a class; a **lift** is a directed straight segment between two stations with a type.

---

## Terrain model

### Elevation grid

Terrain is a geographic elevation grid $`z_{i,j}`$ with 2″ cells, the published grid spacing of the product (W EuroDEM), which is ≈ 42 m × 62 m at 47° N, and an upper-left tie point $`(X_0, Y_0)`$ in arc-seconds of longitude and latitude, a property of the published grid that is read from it, never set.
A geographic point maps to fractional grid coordinates by

```math
\text{col} = \frac{3600\,\lambda - X_0}{2}, \qquad \text{row} = \frac{Y_0 - 3600\,\varphi}{2}
```

### Bilinear interpolation

Elevation is interpolated **bilinearly on cell centres**; nearest-cell lookup would terrace a routing grid finer than a cell into steps of a whole cell (W bilinear interpolation).
With $`u = \text{col} - \tfrac12`$, $`v = \text{row} - \tfrac12`$, $`i = \lfloor v \rfloor`$, $`j = \lfloor u \rfloor`$, $`\xi = u - j`$ and $`\eta = v - i`$:

```math
z = (1-\xi)(1-\eta)\,z_{i,j} + \xi(1-\eta)\,z_{i,j+1} + (1-\xi)\eta\,z_{i+1,j} + \xi\eta\,z_{i+1,j+1}
```

**Domain.** $`z`$ is defined only where all four cells are known; elsewhere $`z`$ is undefined.
Extending $`z`$ by clamping to the domain edge would create artificial plateaus that a least-cost router exploits, for example a "blue" run with a long dead-flat section.

### Local metric frame

Around a reference point $`(\lambda_0, \varphi_0)`$, the equirectangular approximation gives

```math
x = 111\,320 \cdot \cos\varphi_0 \cdot (\lambda - \lambda_0), \qquad y = 111\,320 \cdot (\varphi - \varphi_0)
```

Planning grids are regular in this frame: the routing step $`h`$, and $`2h`$ for extension fields. The routing step is the step ceiling $`h_1`$ when every learning run routed at the step floor $`h_0`$ is routed at $`h_1`$ too, its class within one boundary of its class at $`h_0`$, and $`h_0`$ otherwise (LRN, fitted with the router weights, *Completing the calibration*).

Both bounds are a resolution protocol (CHOICE protocol): each samples one post spacing of the DEM twice, and the resolution study chooses between them by accuracy. No step is exact, so no sampling theorem fixes one. The posts are point samples $`d`$ apart, so they hold no relief of a wavelength shorter than $`2d`$ (W sampling theorem), and a profile at a step below $`d`$ aliases none of the relief the posts hold; the bilinear surface between them is no band-limited signal, though, because along a line it is a quadratic within each patch with a slope break wherever the line crosses a patch edge, and a sampled profile cuts across every break that falls between two samples by up to $`h\,\Delta s / 4`$ for a slope break $`\Delta s`$, at every finite step $`h`$. The posts are $`2''`$ apart; in metres that is $`d_y = 2/3600 \cdot 111\,320 \approx 61.8`$ m north–south and $`d_x = d_y \cos\varphi`$ east–west, the finer of the two. Over the coverage $`d_x`$ is finest at its northern edge, $`\varphi_N \approx 48.50°`$ N, so

```math
h_0 = \tfrac12\, d_y \cos\varphi_N \approx 20.5\ \text{m}, \qquad h_1 = \tfrac12\, d_y \approx 30.9\ \text{m}
```

sample the finest post spacing anywhere in the coverage and the coarser post spacing twice each; both lie below $`d_x`$ and $`d_y`$, so neither aliases the relief the posts hold.

### Gradient, fall line, along-grade and cross-slope

On a grid of spacing $`h`$, central differences give $`\nabla z = (\partial_x z, \partial_y z)`$ (W Zevenbergen & Thorne 1987); bilinear interpolation already smooths the cell noise, so Horn's (1981) wider 3 × 3 stencil is not needed (W).
Measurements use $`h = h_1 / 2`$ (*Local metric frame*), so each difference spans one step $`h_1`$.

```math
S = 100\,\lVert\nabla z\rVert, \qquad \theta_{\text{fall}} = \mathop{\mathrm{atan2}}\!\left(-\partial_x z,\; -\partial_y z\right) \quad (0° = \text{north})
```

For travel along a unit vector $`\hat{u}`$, the **along-grade** and **cross-slope** are

```math
g = -100\,\nabla z \cdot \hat{u}, \qquad c = \sqrt{S^2 - g^2}
```

so $`g^2 + c^2 = S^2`$.
With traverse angle $`\theta`$ off the fall line this is the traverse identity $`g = S\cos\theta`$, $`c = S\sin\theta`$.
A target grade $`t`$ on terrain of steepness $`S > t`$ therefore needs $`\theta = \arccos(t/S)`$ and leaves a cross-slope of $`\sqrt{S^2 - t^2}`$ to be graded away.

---

## Learning from real resorts

All learned values are order statistics of real lifts and runs of the **60 largest non-overlapping Alpine domains**, draped on the terrain of *Terrain model*.
Domains are taken in order of descending piste length and kept if their country is AT, CH, FR, IT, DE or SI, their centre lies in 5.5–16.5° E and 44–48.2° N, they have at least 25 km of piste, their bounding box lies in 4.6–16.9° E and 42.8–48.4° N inside the terrain grid, they are not an umbrella pass (Dolomiti Superski, Ski amadé), and at least 60 % of their features, each identified by its kind, base id and geometry, are not yet taken by an earlier domain; selection stops at 60 (CHOICE).
The 20 validation resorts (*Validation*) share no feature with the 60, and no learned value reads a feature of theirs, whichever other domain also holds it.
Each domain is measured with every feature it holds, so a relationship between features (the gap to the nearest end of another object, the runs starting below one top, two lifts side by side) sees the whole neighbourhood the domain maps.
A feature several domains hold is one feature, identified by its kind, base id and geometry: it enters every per-feature statistic once, and a relationship of a feature or a pair is its value over the union of the domains holding it, which for a nearest distance is the least distance in any of them; no learned value depends on the order in which the domains are taken.

### Sample of meaningful runs

Runs are the core of a resort and lifts serve them, so learning starts from runs. Every confirmed piste the planner designs with is a real run, so a run piece is kept unless one of these exclusion rules applies:

| Excluded because |
|---|
| Connector or ski path by name or use: a link, not a piste |
| Length < 300 m: shorter than the long classification window, so it has no steepest 300 m window of its own (ENG, *Difficulty classification*) |

Each run is oriented by the rule of *Imported runs and nodes*: it keeps its mapped direction unless its mapped end lies more than $`\varepsilon_z`$ above its mapped start; $`\varepsilon_z`$ (*Height tolerance*) depends on no orientation, so it is learned first. Each run is resampled at the step ceiling $`h_1`$ (*Local metric frame*). A measurement that is no number breaks the learning; an infinite one, such as the sag of a level line, is the rarest value and lies beyond every percentile.

### Learned run rules

Per class $`\kappa`$, each rule is an order statistic over the kept real runs labelled $`\kappa`$, with grades in % and lengths in m (LRN; cap300 is defined in *Difficulty classification*):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`t_\kappa`$ | Along-grade target | p50 of the along-grade of all resampled segments |
| $`\text{cap100}_\kappa`$ | Short-window cap | p75 of steep100 |
| $`\text{cap300}_\kappa`$ | Long-window cap | $`\min(\text{p75 of steep300},\ b_\kappa)`$ |
| $`c_{\text{ok},\kappa}`$ / $`c_{\max,\kappa}`$ | Cross-slope ok / max | p50 / p90 of the cross-slope of all resampled points |

The norms' grade limits (W), against which these rules are compared, are listed in *Difficulty classification*.

### Aspect weights

The weight $`\alpha_d`$ of each of the eight compass sectors $`d \in \{\text{N}, \text{NE}, \dots, \text{NW}\}`$ is the frequency of fall-line bearings in that sector among the resampled points of real runs, divided by the frequency of the most frequent sector, so $`0 \le \alpha_d \le 1`$ and the most frequent sector has weight 1 (LRN):

```math
\alpha_d = \frac{n_d}{\max_{d'} n_{d'}}
```

North-facing terrain is named as a snow-reliability option for new ski terrain (W Mitterwallner et al. 2024).

### Learned lift rules

Per lift type $`\tau`$ (*Types*), each rule is an order statistic over the real lifts of that type (LRN):

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`[L_{p10}, L_{p90}]_\tau`$ | Typical length | p10–p90 of the horizontal length |
| $`[i_{p10}, i_{p90}]_\tau`$ | Typical inclination | p10–p90 of vertical ÷ horizontal length, in % |
| $`[v_{p10}, v_{p90}]_\tau`$ | Typical vertical | p10–p90 of the vertical |
| $`[L_{p1}, L_{p99}]_\tau`$, $`[i_{p1}, i_{p99}]_\tau`$, $`[v_{p1}, v_{p99}]_\tau`$ | Extreme bounds | p1–p99 of length, inclination and vertical; for a generatable type both ranges are read off its commonness distribution $`F_{f,\tau}`$ and equal it exactly |
| $`F_{f,\tau}`$ | Commonness distribution | every whole percentile, p0 to p100, of each line measure $`f`$ of the generatable types: length, inclination, vertical, terrain steepness at the top and at the bottom station, top-station elevation and profile sag (*Commonness of a lift line*) |
| $`X_\tau`$ | Joint line sample | every real lift of the generatable type as the point $`(\ln L, v)`$ of its horizontal length and vertical (*Type posterior*) |
| $`o_{\max,\tau}`$ / $`\bar c_\tau`$ | Line climb | p95 of the overshoot and of the counter-descent (*Line of a generated lift*) |
| $`Q_{p1}, Q_{p10}, Q_{p50}, Q_{p90}, Q_{p99}`$ | Capacity | p1, p10, p50, p90 and p99 of the published capacity |
| $`n_{p10}, n_{p50}, n_{p90}`$ | Occupancy | p10, p50 and p90 of the published persons per chair or cabin |
| $`v_\tau`$ | Line speed | p50, over the lifts with a published ride time $`T_\ell`$, of the mean speed between the stations $`L_{\text{incl},\ell} / T_\ell`$ (*Ride time and capacity*); the median is the speed whose ride time $`L_{\text{incl}} / v_\tau`$ has the least median $`\lvert \ln \rvert`$ error against the published ride times, and it holds the type's mix of fixed-grip and detachable carriers, whose line speeds differ by about half (W Wikipedia *Sesselbahn*), acceleration and deceleration included |
| $`\pi_\tau`$ | Type mix | share of the type among real chairlifts, gondolas and aerial trams, the generatable types |
| $`d_{\text{opp}}`$ / $`d_{\text{par}}`$ | Side-by-side gaps | p5, over the real lifts, of the mean common-stretch separation to the nearest other lift running the other / the same way (*Line of a generated lift*) |
| $`r_{\text{serve}}`$ | Serving radius | the median, over every skiable cell of the real learning domains, of the distance from the cell to the nearest run of its domain; a domain's skiable cells are the cells of the convex hull of its lifts and runs that the run fields of the admitted classes reach from those lifts and runs in either direction, on the planning grid, and a domain whose hull is beyond the planning budget of a lasso is left out |
| $`\nu_{\text{run}}`$ | Run length per lift length | the median over the same domains of the length of their runs divided by the length of their chairlifts, gondolas and aerial trams |
| $`n_{\text{lift}}`$ | Lifts per skiable area | the median over the same domains of the number of their chairlifts, gondolas and aerial trams divided by the area of their skiable cells |

### Design patterns

Each learning domain is imported as a design is imported and its directed graph built (*Directed graph*); $`\mathcal{B}`$ is the set of its black runs. A skier **reaches on skis** what runs and walks lead to, and a skier **without black** also rides lifts up and skis no run of $`\mathcal{B}`$. The runs a lift's top **serves** are the runs leaving a place the skier walks to from the top. A lift holds any number of four **purposes**:

- **repeat**: the runs its top serves that lead back to its own bottom on skis hold at least two classes;
- **connect**: its top reaches the bottom of another lift on skis;
- **summit**: no ground within $`d_{\text{link}}`$ of its top (*Walks*) lies higher than $`z_{\text{top}} + \varepsilon_z`$, a local terrain maximum;
- **valley**: no ground within $`d_{\text{link}}`$ of its bottom lies lower than $`z_{\text{bottom}} - \varepsilon_z`$, a valley-floor station.

| Symbol | Rule | Definition (LRN) |
|---|---|---|
| $`\beta_P`$ | Purpose weight | for each of the 16 sets $`P`$ of purposes, the number of real chairlifts, gondolas and aerial trams holding exactly $`P`$, plus one (W Laplace's rule of succession), divided by the largest such number, so each weight lies in $`(0, 1]`$ and no set is impossible |
| $`n_{\text{cls}}`$ | Classes per top | the median, over the same lifts, of the number of classes among the runs their top serves |

### Height tolerance $`\varepsilon_z`$

For a run or lift end point $`\mathbf{p}`$ with nearest grid post $`\mathbf{q}`$, the offset $`\mathbf{p} - \mathbf{q}`$ is at most half a cell on each axis (about 21 m × 31 m at 47° N), and

```math
e(\mathbf{p}) = \lvert z(\mathbf{p}) - z_{\mathbf{q}} \rvert, \qquad \varepsilon_z = \mathop{\mathrm{p95}}\, e \quad \text{(LRN: over the end points of all real runs and lifts)}
```

$`e`$ is not the vertical error of the terrain: on an exact inclined plane $`e = \lvert \nabla z \cdot (\mathbf{p} - \mathbf{q}) \rvert > 0`$. It is the height uncertainty of a place whose position is known only to the resolution of the grid, the height change over a horizontal displacement of at most half a cell, and $`\varepsilon_z`$ bounds it for 95 % of the real end points.
The heights of two nearby end points are no reference for it, because their difference also holds the real relief between them.
A walk other than a station transfer rises at most $`\varepsilon_z`$, and by the chain bound of *No climbing chain* a whole chain of walks through a climbing walk over steeper ground climbs at most $`\varepsilon_z`$ as well; on ground of steepness $`S`$ this is the rise of a walk of $`100\,\varepsilon_z / S`$ m straight up the fall line.

### Completing the calibration

The calibrated values are of two kinds:

- **Fitted** on the learning set: the routing step of *Local metric frame* and the router weights and grade-term constants of *Edge cost*. The over-cap grade term $`(g - \bar g)^2`$ and the below-flat term $`(g_f - g)^2`$ have a single coefficient each, per percentage point squared, because a weight and a scale of the excess enter only as their ratio $`w / s^2`$ and cannot be fitted apart.
- **Learned or derived**: every other value tagged LRN or ENG, an order statistic of real runs and lifts or a function of other values.

Every parameter vector, the published one and every candidate of the fit, is completed in dependency order: first the values that depend only on real runs and lifts and on the routing step (the flat grade, the corridor, the turn limit and the lift layout distances), then those that read other calibrated values, the route budget from the corridor and the turn limit, the escalation count from the router weights by the heuristic stopping rule of *Penalty escalation for the 300 m cap*, so no value is derived from a different version of another.

---

## Polyline geometry

**Resample and drape.** Planned and imported runs are resampled at the routing grid step, and every vertex gets $`z`$ from *Bilinear interpolation*.

**Same object.** A stored line and a line of the data are one object when their symmetric Hausdorff distance is at most $`\tau = h/2 + 3`$ m, with $`h`$ the routing grid step: resampling at $`h`$ moves no point of a line farther than $`h/2`$ from the mapped line, and the data chains the parts of one feature within 3 m (ENG). The stored and the data objects of one kind are paired one to one by the assignment that matches the most pairs at the least total distance (W Kuhn 1955), so a close parallel object never takes the identity of its neighbour.

**Steepest window.** For a draped polyline with cumulative distance $`s`$ and window length $`w`$:

```math
S_{\max}(w) = \max_{s_0} \; 100 \cdot \frac{z(s_0) - z(s_0 + w)}{w}
```

With $`z`$ linear between vertices, the drop $`z(s_0) - z(s_0 + w)`$ is piecewise linear in $`s_0`$ and bends only where $`s_0`$ or $`s_0 + w`$ meets a vertex, so the maximum is exact over the window starts $`s_0 \in \{s_i\} \cup \{s_i - w\}`$ inside $`[0, s_n - w]`$.

Both $`w = 100`$ m and $`w = 300`$ m are used: steep100 and steep300 (ENG).

**Chaikin smoothing** (W Chaikin 1974). Each edge $`P_iP_{i+1}`$ is replaced by $`Q_i = \tfrac34 P_i + \tfrac14 P_{i+1}`$ and $`R_i = \tfrac14 P_i + \tfrac34 P_{i+1}`$, with the endpoints kept. Three passes are used.

**Point in polygon.** A grid cell lies inside a polygon iff a ray from it crosses the boundary an odd number of times (crossing-number test).

---

## Sketch → slope routing

The router turns a free polyline sketch into **one** realistic descending run near it; the sketch defines a soft corridor, not waypoints the run must hit.

### State graph

- The grid is the lattice of the routing step $`h`$ restricted to the corridor: cells within $`W_c`$ of the sketch, with $`W_c = \mathop{\mathrm{clip}}(\sigma\,L_{\text{sketch}},\ \sigma L_1,\ \sigma L_{99})`$ (LRN: $`\sigma`$ is the p99 over real learning runs of a run's largest distance from the straight line between its ends per metre of its 6-point sketch, a share that is the same for short and long runs, and $`L_1`$, $`L_{99}`$ are the p1 and p99 sketch lengths of real learning runs, so the bounds are the corridors of the shortest and the longest learned runs).
- Every corridor cell lies within $`W_c`$ of the sketch, so its square of side $`h`$ lies within $`R = W_c + \sqrt 2\,h`$ of it, and $`n h^2 \le 2RL + \pi R^2`$ bounds the $`n`$ cells; with $`k`$ allowed turns per cell the state graph holds at most $`nk`$ edges. A sketch is routed when this bound is at most the **route budget** $`E_{\max}`$, the bound of the longest real learning run's sketch (LRN), so no sketch as long as a real run is refused; only a sketch longer than every learned run can be.
- States are (cell × 16 headings) plus a start state.
- Moves are the 8 king steps and 8 knight steps, which give the 16 headings; a turn of more than $`\delta_{\max}`$ per step is forbidden (LRN: $`\delta_{\max}`$ is the p99 turn between consecutive segments of one routing step along real learning runs). A heading of the lattice stands for every real heading up to half the gap to its neighbours, so a step's lattice turn $`\delta`$ counts as the smallest real turn it can represent, $`\delta - \arctan\tfrac12`$, where $`\arctan\tfrac12 \approx 26.6°`$ is the widest gap between neighbouring headings (ENG).
- The run is the least-cost path in this directed graph (W Dijkstra 1959).

### Edge cost

For a move of length $`\Delta s`$ with along-grade $`g`$, cross-slope $`c`$, distance $`d`$ to the sketch, backtracking indicator $`b`$ and heading change $`\Delta\theta`$:

```math
\text{cost} = \Delta s\left[1 + w_g P_g(g) + w_x\,P_x(c) + w_e\,e_\kappa(c) + w_d\left(\frac{d}{W_c}\right)^2 + w_b\,b\right] + w_\theta\,h\left(\frac{\Delta\theta}{22.5°}\right)^2
```

with $`w_g = 1`$ initially and grid step $`h`$. The weights $`w_x`$, $`w_e`$, $`w_d`$, $`w_b`$ and $`w_\theta`$ come from a coordinate search (factors ½ and 2, two passes) that makes the re-routed learning runs most like the real ones without routing fewer of them within their cap (LRN): it minimises the sum of three terms, each relative to its value at the start of the search, so none needs a weight of its own: the median distance between re-routed and real runs, the mean gap between their mean absolute cross-slopes $`\bar{|c|}`$, and the mean gap between their earthwork-equivalent lengths $`L_e`$ (*Earthwork*), the real run finished exactly like the re-routed one. The data thus decides what a side gradient and its earthwork cost against following the sketch: a router that crosses more side gradient than real runs do is pulled back by the second and third terms. Every candidate is evaluated as the complete parameter vector it would be published as: its turn limit, its escalation and every other learned value follow from it before its runs are routed. The routing step and the weights are fitted in turn until the step that the fitted weights choose is the step they were fitted at. The search uses 150 learning runs drawn uniformly at random, the resolution study the first 40 of them, and the fitted vector is reported on another 150 learning runs drawn the same way that no fitting decision used. The 16 move directions are not evenly spaced (each 45° octant splits into gaps of 26.6° and 18.4°, mirrored in the next octant), so $`22.5°`$ is their mean spacing.

**Grade term** around the learned class target $`t`$ and cap $`\bar g = \text{cap100}`$ (*Learned run rules*), the constants $`a_0`$, $`a_1`$, $`a_2`$, $`a_3`$, $`a_4`$ and $`a_5`$ (LRN: the same coordinate search; the over-cap coefficient $`a_4`$ and the below-flat coefficient $`a_5`$ are per squared percentage point) and the flat grade $`g_f`$ (LRN: the p5 along-grade of real learning runs):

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

$`P_g`$ is continuous at $`\bar g`$ and equals $`a_3`$ there, because $`F(\bar g) = 0`$ for $`\bar g \ge g_f`$; at $`t`$ it reaches its minimum $`F(t) = 0`$. It jumps at $`g = 0`$ by design. $`F`$ penalises grades below the flat grade that real runs rarely go below.
It is a quadratic deviation cost with an "against direction" penalty, in the anisotropic slope-cost tradition (W Tobler 1993, Alberti 2019).

**Cross-slope term**, using the learned tolerances $`c_{\text{ok}}`$ and $`c_{\max}`$ (*Learned run rules*):

```math
P_x(c) = \max\!\left(0,\ \frac{c - c_{\text{ok}}}{c_{\max} - c_{\text{ok}}}\right)^2
```

ÖNORM S 4611 and SKUS RABU limit cross-slope as well as longitudinal slope (W).

**Earthwork term.** $`e_\kappa(c)`$ is the excavation beyond the class's cut limit per metre, in metres of normally graded piste (*Earthwork*): a move costs, besides its length, the length of normal piste whose grading moves as much earth as its cut beyond the limit, times its weight $`w_e`$ (LRN, the coordinate search of *Edge cost*), which says how much a metre of that earthwork weighs against a metre of piste in the lines real runs take. It is zero wherever the class's narrowest piste keeps within the cut limit.

### Penalty escalation for the 300 m cap

An edge cost cannot see a 300 m window. If the path has steep300 > cap300, set $`w_g \leftarrow 2w_g`$ and solve again (W exterior penalty method); the factor 2 is the doubling of exponential search for an unbounded threshold, here the first doubling of the weight that meets the cap (W Bentley and Yao 1976). Doubling follows a heuristic stopping rule: it stops once $`a_3\,w_g > 1 + w_x + w_d + w_b`$, the over-cap grade term at the cap against the sum of the other per-metre coefficients, which fixes the escalation count $`n_{\text{esc}} = \min\{n : a_3\,2^n > 1 + w_x + w_d + w_b\}`$ (LRN, derived from the fitted weights). The sum bounds the length, sketch-distance and backtracking terms but not the cross-slope term, whose $`P_x(c)`$ exceeds 1 wherever $`c > c_{\max}`$, nor the earthwork term, nor the turn term, and dominance per metre does not guarantee a path within the 300 m cap, which is a property of a window and not of a metre.

If the last escalation still misses the cap, the class is refused for this sketch, and the refusal reports the smallest steep300 the escalated searches achieved next to the class's cap300; it is the best these bounded searches found, not a proof that no path within the cap exists.

Each escalated search is bounded by the path of the search before it (ENG, exact). That path $`\pi`$ joins the start to an end state in the same state graph, so its cost $`U = c_{2w_g}(\pi)`$ at the doubled weight bounds the cheapest cost $`d^* \le U`$. A least-cost search settles the states in order of their cost and fixes each state's cost and predecessor when it settles, so a search that never extends a path beyond $`U`$ settles every state of cost at most $`U`$, among them every state of the cheapest path, exactly as the unbounded search does, and returns the same path.

The first search knows no path, so it bounds itself by exponential search (ENG, exact): every edge costs at least the length of its move, since each per-metre term is at least 1 and the penalties and the turn cost are non-negative, so every path costs at least $`U_0 = \max(\lVert x_{\text{end}} - x_{\text{start}} \rVert, h)`$, the straight distance between its start and end cells and at least one step $`h`$. The search runs bounded by $`U_0`$ and doubles the bound until an end state settles (W Bentley and Yao 1976); a bound at least $`d^*`$ returns the same path as the unbounded search by the argument above. Once the bound passes the sum of all edge costs, which no path without a repeated state exceeds, the search runs unbounded, so an end it does not settle is unreachable.

### Post-processing

The path is smoothed by Chaikin ×3, resampled at the grid step $`h`$ and draped. The run must descend: its drop is positive. A generated run must also glide (*Glide*); how much and how steeply it climbs on the way refuses no line by itself, the uphill piece of the grade term only makes a climb costly, and a climb counts only through the speed it costs a skier.

### Glide

A skier on a run never comes to a stop. Along a line with horizontal steps $`\Delta s_i`$, height changes $`\Delta z_i`$ and slope lengths $`L_i = \sqrt{\Delta s_i^2 + \Delta z_i^2}`$, the energy head $`\eta = v^2 / 2g`$ of a skier of mass $`m`$ obeys the energy balance with ski–snow friction $`\mu`$ and air drag, whose friction work $`\mu\, m g \cos\theta`$ per metre of slope is $`\mu\, m g\, \Delta s_i`$ over a step:

```math
\frac{d\eta}{d\ell} = a_i - \beta\,\eta, \qquad a_i = \frac{-\Delta z_i - \mu\,\Delta s_i}{L_i}, \qquad \beta = \frac{\rho\, c_D A}{m}, \qquad \eta(\ell) = \frac{a_i}{\beta} + \Big(\eta_0 - \frac{a_i}{\beta}\Big) e^{-\beta \ell}
```

solved exactly over each step. Skiers brake to their cruising speed $`v_c`$, so the head carried onwards is capped, $`\eta \leftarrow \min(\eta, \eta_c)`$ with $`\eta_c = v_c^2 / 2g`$, and every flat or climbing stretch is entered at no more than $`v_c`$, wherever it lies. A run is entered with the head its start node carries, $`\eta_0 = \eta(u)`$: a lift top is left at rest, $`\eta(u) = 0`$, and so is a node no run reaches; at any other node $`u`$ a skier arrives on the runs that pass or end there, at every node the resort graph puts on a run (its chain nodes and the stops the graph makes of nodes beside it, *Resort graph and connectivity*), and keeps the best of them, $`\eta(u) = \max_r \eta_r(u)`$ with $`\eta_r(u)`$ the head along run $`r`$ at $`u`$, between two vertices of its line the lower of their heads, which the head of one step never falls below, itself entered with the head of its own start node, so a chain of runs is followed down the valley. The heads are those this rule gives after at most as many passes over the runs that share nodes with a run as there are such runs, as many as a chain of them that repeats no run holds, so runs elsewhere in the design never change them; a cycle of mapped runs, whose shared nodes each run samples on its own line, can gain head on every lap and settles only in the limit. Where the head of a step with $`a_i < 0`$ reaches 0, after $`\ell_0 = \beta^{-1} \ln\!\big((a_i - \beta\eta_0) / a_i\big)`$, the skier creeps and must push $`-a_i`$ per metre for the rest of the step; the **push** of the line is

```math
P = \sum_{i:\ \eta \text{ reaches } 0} -a_i\,(L_i - \ell_0), \qquad \text{the run glides} \iff P \le \varepsilon_z
```

in metres of head, the height a skier would climb to make up for it. A push within the height tolerance $`\varepsilon_z`$ (*Height tolerance*) cannot be told apart from a glide on terrain whose heights are known only to $`\varepsilon_z`$; beyond it the skier certainly poles or skates. Every generated run glides from the head of its start node (physical rule, *Run gates*). A route does not know where its line will start, so its routing holds the line to the glide rule at the most a skier can enter with, $`\eta_0 = \eta_c`$, and escalates the grade weight while it does not glide exactly as while it misses the cap (*Penalty escalation for the 300 m cap*), since the grade term holds the flat and uphill pieces; the run on its final line is held to it at its start node's head; a sketched run is never refused for its push and **needs pushing** where $`P > \varepsilon_z`$, and a real run on its mapped line, every vertex of it between its two ends within the same-object distance $`\tau`$ (*Same object*) of the mapped line it was imported with and in order along it, is skied as mapped (the import resamples the line by up to $`h/2`$ and clusters its ends onto shared nodes); once an edit changes its line it is held to the push like a sketched run.

| Symbol | Meaning | Value |
|---|---|---|
| $`\mu`$ | ski–snow friction | 0.06, the high end of 0.04–0.06 for alpine skis on winter snow from −1 to −20 °C, so a run that glides at it glides on every groomed winter piste (W Wolfsperger, Meyer and Gilgien 2021) |
| $`c_D A`$ | drag area of a skier | 0.529 m², the representative wind-tunnel drag area of the same study (W) |
| $`\rho`$ | air density | 1.0 kg/m³, the same study's representative value at ski-area altitude (W) |
| $`m`$ | skier mass | 80 kg, the same study's representative value (W) |
| $`v_c`$ | cruising speed | 44.5 km/h, the mean speed of skiers on alpine slopes (W Shealy, Ettlinger and Johnson 2005) |
| $`g`$ | gravity | 9.81 m/s² (ENG) |

**Glide deficit** (definition, no parameter). A run that glides may still ask for a push within the tolerance, so of the lines the planner chooses between, those a skier glides down rank first: a run's glide factor is $`\gamma = e^{-P/\varepsilon_z}`$ and its deficit $`1 - \gamma`$, 1 and 0 for a run that needs no push, scaled by the same height tolerance that bounds the push, so no weight is chosen. *Connecting resorts* adds the deficit, with the graded share of its run (*Earthwork*), to a system's arcs and *Automatic extension* multiplies a system's score by the factor of its runs' mean push and by their graded share.

**Energy bound** (definition, no parameter). Friction alone takes $`\mu`$ of head per metre travelled horizontally and drag and braking only take more, and a run is at least as long as the straight line between its ends, and it is entered with at most $`\eta_c`$, so $`P \ge \mu\,d - \Delta z - \eta_c`$ for ends a horizontal distance $`d`$ apart that drop $`\Delta z`$: two points with $`\Delta z + \varepsilon_z + \eta_c < \mu\,d`$ hold no run that glides, and no slopeline between them is routed.

**Validation.** The share of real learning runs, re-routed along their own lines, whose push exceeds $`\varepsilon_z`$ (MEAS, by definition only) shows how often real terrain asks a skier to push; a sharper $`\mu`$ or a lower $`v_c`$ raises it, a gentler one lets flat generated runs through.

### Automatic difficulty

The class is not an input. For each class $`\kappa`$, route $`r_\kappa`$; let $`K`$ be the set of classes whose routing meets its cap, and $`D_\kappa`$ the mean deviation of $`r_\kappa`$ from the sketch. Then:

```math
D^* = \min_{\kappa \in K} D_\kappa, \qquad \kappa^\dagger = \text{easiest } \kappa \in K \text{ with } D_\kappa = D^*
```

If $`K = \varnothing`$, no run is produced, and the refusal reports the smallest steep300 found by *Penalty escalation for the 300 m cap*.

The class whose run follows the sketch most closely wins, and only exact ties go to the easier class; there is no tolerance constant. The result is $`r_{\kappa^\dagger}`$, and its **label is the terrain classification of that run** (*Difficulty classification*), not $`\kappa^\dagger`$ itself.

Since $`D_{\kappa^\dagger} = D^* \le D_\kappa`$ for every $`\kappa \in K`$, the chosen run is never farther from the sketch than the forced-class run of the mapped label, whose accuracy is given in *Router accuracy with a forced class*.
Mapped labels often disagree with their own terrain class (MEAS: the share of real validation runs whose terrain class equals their mapped label), so agreement with the mapped label is a weak target; *Regression thresholds* fixes the bar for the share of validation sketches whose automatic difficulty lands within one class of the mapped label (MEAS).

### Router accuracy with a forced class

The validation runs of 400–2500 m with ≥ 60 m drop (CHOICE) are re-routed with their mapped class forced. Each sketch has 6 points of the real run, with the inner 4 jittered by ±40 m (CHOICE). Per class, the metrics are (MEAS):

| Metric | Definition (MEAS) |
|---|---|
| Routed share | share of the validation sketches for which the router returns a run |
| Distance to real | p50 and p90 over the routed runs of the mean distance from the routed to the real run |
| Cap compliance | share of routed runs, and of the real runs, with steep300 ≤ cap300 of the class |
| Label agreement | share of routed runs, and of the real runs, whose terrain class equals the mapped label |
| Cross-slope | median over the routed runs, and over the real runs, of each run's median cross-slope |

Real mapped lines are less cap-compliant because of mapping noise and genuinely short steep pitches, which the norms exempt; European grading is only loosely tied to slope (W *Piste*).
The bars these metrics must keep are the router row of *Regression thresholds*.

---

## Difficulty classification

A run is classified by its **steepest 300 m window** (ENG) into exactly three classes (owner rule), against boundaries learned as midpoints between neighbouring class medians $`m_\kappa`$ of steep300 (LRN):

```math
b_\kappa = \tfrac12\left(m_\kappa + m_{\kappa+1}\right), \qquad \kappa = 1, 2
```

with the classes numbered from 1 (blue) to 3 (black). The five alpinfans grades fold into these three for learning and import (owner rule): novice and easy count as blue, intermediate as red, and advanced and expert as black.

| steep300 | Class | Colour |
|---|---|---|
| $`< b_1`$ | blue | 🔵 |
| $`b_1`$ to $`b_2`$ | red | 🔴 |
| $`b_2`$ to $`\text{cap300}_{\text{black}}`$ | black | ⚫ |
| $`> \text{cap300}_{\text{black}}`$ | no piste | — |

The learned caps are $`\text{cap300}_\kappa = \min(\text{p75}_\kappa,\ b_\kappa)`$, with $`b_\kappa`$ the upper boundary of class $`\kappa`$, and black, the steepest class, has no upper boundary, so its cap is $`\text{cap300}_{\text{black}} = \text{p75}_{\text{advanced}}`$.

A run steeper over 300 m than the black cap is no piste of any class, since there is no class above black (owner rule): no sketch, extension, connection or edit ever builds one, because every built run is routed or checked within the cap of its class and the steepest cap is the black one, and a sketch that only such a line can follow is refused. A mapped real run of that steepness keeps its published difficulty; it is never classified by its terrain, and an edit of it is refused only where it makes the run steeper than it was (*Graph edits*).

The norms against which these boundaries are compared give these typical limits (W):

- ÖNORM S 4611 and DIN 32912: blue ≤ 25 %, red ≤ 40 %, for longitudinal and cross slope, with short sections exempt.
- SKUS RABU 2025 §18: blue ≤ 15° and red ≤ 25°, that is $`\tan 15° = 26.8\%`$ and $`\tan 25° = 46.6\%`$.

---

## Slope width

The width is the terrain-feasible width, bounded above by the class's widest and below by its narrowest piste; it is the one width a run is shown and built at. Traffic never widens a run beyond what the terrain allows, because demand does not make larger earthworks feasible.

**Terrain width (belt model).** Grading a piste of width $`W`$ across cross-slope $`c`$ cuts and fills each edge by

```math
H_{\text{edge}} = \frac{c}{100}\cdot\frac{W}{2}
```

The cut limit of class $`\kappa`$ is the edge cut of a piste of its full width $`W_{\max,\kappa}`$ (W FIS ICR) on its median cross-slope $`c_{\text{ok},\kappa}`$ (LRN, *Learned run rules*), $`H_{\text{th},\kappa} = c_{\text{ok},\kappa} W_{\max,\kappa} / 200`$: real pistes of the class are built at full width on the cross-slope they most commonly cross, and nowhere cut deeper than that. Limiting the edge cut to it gives

```math
W_{\text{terrain}} = \frac{200\,H_{\text{th},\kappa}}{\lvert c\rvert} = W_{\max,\kappa}\,\frac{c_{\text{ok},\kappa}}{\lvert c\rvert}
```

with $`W_{\text{terrain}} = \infty`$ for $`c = 0`$, which the bound below limits to $`W_{\max,\kappa}`$.
It is the largest width the earthworks limit permits, so it is an upper bound, never a target to be exceeded.

**Result**, at every point of the run:

```math
W = \min\!\left(\max\!\left(W_{\text{terrain}},\ W_{\min,\kappa}\right),\ W_{\max,\kappa}\right)
```

| Class | $`W_{\max,\kappa}`$ (W FIS ICR) | $`W_{\min,\kappa}`$ (W Medek) |
|---|---|---|
| blue | 35 m | 20 m |
| red | 40 m | 25 m |
| black | 35 m | 20 m |

The full widths $`W_{\max,\kappa}`$ lie within the course widths of the FIS International Competition Rules (W), about 30 m for downhill and super-G and about 40 m for slalom and giant slalom, red at the giant-slalom width; the grading norms (ÖNORM S 4611, SKUS) give no piste width and the mapped runs carry none, so no width is learned.

$`W_{\min,\kappa}`$ is the narrowest piste of the class (W Medek): where the terrain allows less, the run is still built that wide, and the deeper cut it then needs is its earthwork (*Earthwork*). The width thus adapts to the side slope between the two bounds: the full width on gentle side slopes, narrower as the side slope steepens, down to the narrowest piste.

### Earthwork

A level piste whose centreline stays on the terrain cuts its inner edge below the terrain and fills its outer edge above it by $`H_{\text{edge}} = c\,W/200`$ (W Medek, belt model). Where the terrain-feasible width falls below the class's narrowest piste, the piste is built at that narrowest width $`W = W_{\min,\kappa}`$, and its edge cut

```math
H = \frac{\lvert c\rvert\,W}{200}
```

exceeds the cut limit $`H_{\text{th},\kappa}`$ exactly where $`\lvert c\rvert > 200\,H_{\text{th},\kappa} / W_{\min,\kappa}`$. The side slope is the cross-slope $`c = S \sin\theta`$ of *Gradient, fall line, along-grade and cross-slope*.

**Excavation beyond the limit.** The cut of one half is a triangle of width $`W/2`$ and depth $`H`$; its part deeper than $`H_{\text{th}}`$ is the similar triangle scaled by $`(H - H_{\text{th}})/H`$, so the excavation beyond the limit per metre is (ENG, geometry)

```math
V = \frac{W\,(H - H_{\text{th},\kappa})^2}{4H} \quad (H > H_{\text{th},\kappa}), \qquad V = 0 \text{ otherwise}
```

A metre of normally graded piste, full width at the cut limit, cuts $`V_{\text{ok},\kappa} = H_{\text{th},\kappa} W_{\max,\kappa} / 4`$, so

```math
e_\kappa(c) = \frac{V}{V_{\text{ok},\kappa}}
```

is the excavation beyond the limit in metres of normally graded piste per metre (definition, no parameter). Over a run, $`L_e = \int e_\kappa\,ds`$ is its earthwork as an equivalent length of normal piste, integrated by the trapezoid rule over its vertices.

**Graded share** (definition, no parameter). Of the building effort of runs of total length $`L`$, normal grading is the share $`\chi = L / (L + L_e)`$, 1 where no run cuts beyond the limit; it ranks generated systems (*Lift and system*, *Connecting resorts*) and rejects none.

**Unrealistic earthwork.** Where $`e_\kappa > 1`$ the excavation beyond the limit exceeds the whole cut of a metre of normal piste: the earthwork more than doubles. A generated run may cross such ground only on stretches no longer than the short window $`w_{\text{short}} = 100`$ m of *Polyline geometry* (ENG): a stretch within it is a local pitch, which the planner already judges inside one short window; a longer one is a sidehill no piste is built across. A stretch is a maximal sequence of segments whose both ends have $`e_\kappa > 1`$, and its length is the sum of their lengths.

**Heavy earthwork** (owner rule). A built slope that is not on its mapped line and that needs unrealistic earthwork at any of its points, $`\max e_\kappa > 1`$, carries the warning **heavy earthwork** with the deepest edge cut $`\max H`$ over its points with $`e_\kappa > 1`$, the vertical side cut at the inner edge of the piste as built ($`H = \lvert c\rvert W/200`$ of *Earthwork*, the original app's excavator warning), and the length of the segments that touch such a point; an edge cut beyond the limit alone is common on real runs and warns of nothing; a sketch is never refused for its earthwork, and a real slope on its mapped line is built as mapped and never carries it; once an edit changes its line it can. Generated runs keep the warning wherever the short stretches their gate allows remain.

**Validation.** The share of real learning runs, re-routed along their own lines, that cut beyond the limit anywhere, the share that need unrealistic earthwork at any point and the share that hold an unrealistic stretch longer than $`w_{\text{short}}`$ (MEAS, by definition only), show how often real terrain asks for earthwork beyond the limit, for unrealistic earthwork and for a long stretch of it: the first is why a cut beyond the limit only ranks, the second why the warning marks few slopes, the third why the gate rejects almost no line a real run follows.

---

## Lifts: types, catenary, pylons, capacity

### Types

Real lifts map onto five lift types (ENG); railways, material ropeways and children's lifts (rope tows and moving carpets) are not imported:

| Lift type | Real lifts | Direction |
|---|---|---|
| surface_lift | drag lifts, T-bars, J-bars, platters | up only |
| chairlift | chairlifts | up only |
| gondola | gondolas (incl. funitels and 3S tricable gondolas, which circulate), mixed lifts | both ways |
| aerial_tram | cable cars (reversible aerial tramways) | both ways |
| funicular | funiculars | both ways |

Automatic extension generates chairlifts, gondolas and aerial trams only.

A **funicular** runs on a track, on or through the terrain and often in a tunnel: its line is the straight segment between its two stations at the terrain, with no pylons, no spans and no cable sag, so clearance does not apply to it. Its learned ranges, line speed, capacity and names follow from real funiculars like those of every other type (LRN).

### Per-type parameters

Pylon and cable design values, an owner rule wherever no source is cited; the line speed is no design value but the learned $`v_\tau`$ of each type (LRN, *Learned lift rules*):

| Type | Pylon height $`H_p`$ | Station height $`H_s`$ | Span $`[s_{\min}, s_{\max}]`$ | Clearance $`h_{\min}`$ | Sag factor |
|---|---|---|---|---|---|
| surface_lift | 7 m (W) | 6 m (W) | 30–100 m (owner rule) | 6 m (W) | 0.05 (owner rule) |
| chairlift | 25 m (owner rule) | 6 m (owner rule) | 50–200 m (owner rule) | 15 m (owner rule) | 0.06 (owner rule) |
| gondola | 35 m (owner rule) | 6 m (owner rule) | 75–300 m (owner rule) | 20 m (owner rule) | 0.06 (owner rule) |
| aerial_tram | 60 m (owner rule) | 10 m (owner rule) | ≥ 100 m (owner rule) | 30 m (owner rule) | 0.06 (owner rule) |

A surface lift's haul rope runs at about 6 to 7 m above its track (W Wikipedia *Schlepplift*), so its pylons hold the rope at the upper bound, its stations at the lower bound, and it keeps the lower bound wherever a pylon could stand. The owner-rule values are design values of the planner's cable model without a published source, approved by the owner on a visual review of the pylons, clearances and sag they give real lifts; the ropeway safety norm EN 12929-1 sets clearances but is not freely published, so no engineering source is claimed for them.

The minimum lift length is $`3\,s_{\min}`$ (owner rule) for placed and generated lifts; a real lift keeps its mapped stations whatever its length. The bottom station is the lower of the two stations.

### Cable: a true catenary

The common engineering shortcut is a parabola between anchors at $`\tau = x/L \in [0,1]`$ (ENG):

```math
z(\tau) = (1-\tau)\,z_0 + \tau\,z_1 - 4f\,\tau(1-\tau), \qquad f = \text{sag}\cdot L
```

The planner uses the exact catenary through both anchors $`(x_0, z_0)`$ and $`(x_1, z_1)`$, with span $`L = x_1 - x_0`$ (W *Catenary*):

```math
z(x) = z_c + a\cosh\!\left(\frac{x - x_m}{a}\right)
```

Subtracting the two anchor equations and using $`\cosh A - \cosh B = 2\sinh\frac{A+B}{2}\sinh\frac{A-B}{2}`$ gives the vertex in closed form:

```math
x_m = x_0 + \frac{L}{2} - a\,\mathop{\mathrm{asinh}}\!\left(\frac{z_1 - z_0}{2a\,\sinh\!\left(L/2a\right)}\right), \qquad z_c = z_0 - a\cosh\!\left(\frac{x_0 - x_m}{a}\right)
```

The parameter $`a`$ is solved so that the mid-span sag below the chord is the design sag $`f = \text{sag}\cdot L`$ on level and inclined spans alike. With the chord slope $`r = (z_1 - z_0)/L`$ and $`t = L/2a`$, the mean anchor height exceeds the cable at mid-span by $`a\cosh\frac{u}{a}\,(\cosh t - 1)`$ with $`\sinh\frac{u}{a} = \frac{r\,t}{\sinh t}`$, so $`t`$ is the root of

```math
\frac{\cosh t - 1}{t}\,\sqrt{1 + \left(\frac{r\,t}{\sinh t}\right)^2} = 2\,\text{sag}, \qquad a = \frac{L}{2t}, \qquad x_m = x_0 + \frac{L}{2} - a\,\mathop{\mathrm{asinh}}\!\left(\frac{r\,t}{\sinh t}\right)
```

The left side rises strictly with $`t`$ from 0, so the root is unique. Newton's method starts from the small-sag limit $`t_0 = 4\,\text{sag}/\sqrt{1 + r^2}`$, which lies within 0.5 % of the root for $`\text{sag} \le 0.06`$ and any slope, and converges quadratically. For a level span the condition is $`a(\cosh\frac{L}{2a} - 1) = \text{sag}\cdot L`$, whose small-sag limit is $`a = L/(8\,\text{sag})`$; on an inclined span that level-span value would sag below the chord by 12 % more than designed at $`r = 0.5`$ and by 41 % more at $`r = 1`$, because the vertical sag grows with $`\cosh\frac{u}{a}`$.

### Pylon placement

- **Profile:** the ground height along the straight line between the stations at every step $`h_1`$ (*Local metric frame*), as for real runs. Stations attach at the station height $`H_s`$ and pylons at the pylon height $`H_p`$ of the type (*Per-type parameters*); between two attachments the cable is the catenary of *Cable: a true catenary*.
- **Places:** a pylon may stand at every profile position and at the two places one minimum spacing $`s_{\min}`$ from the stations, the nearest a pylon may come to them (ENG).
- **Holding span:** a span between two anchors holds when its length lies in $`[s_{\min}, s_{\max}]`$ (two stations joined directly need only $`L \le s_{\max}`$), its cable keeps the line clearance $`z_{\text{cable}} - z_{\text{ground}} \ge h_{\min}`$ at every profile position and knot at least $`s_{\min}`$ from both anchors, where a pylon could stand, and it never runs below the exact terrain between its anchors.
- **Layout:** the path from station to station over holding spans with the fewest pylons, found exactly as a shortest path in span counts by a breadth-first search back from the top station (W Moore 1959), which judges a span only once it can end a layout of the fewest spans and stops when the bottom station is reached; of equal pylon counts the longest first span is taken, then the longest second, and so on. A layout therefore exists exactly when some placement over the places holds, and the attachments clear by construction, since $`H_p \ge h_{\min}`$ for every type and a station attaches at $`H_s`$ above its ground.

Between profile positions the cable stays above the ground too, judged on the exact bilinear terrain rather than on the profile samples. The line crosses the edges of the bilinear patches (the squares between neighbouring cell centres) at known positions; between neighbouring profile positions and crossings it stays inside one patch, where the terrain along it is the quadratic $`g(x)`$ through the piece's two ends and its middle. On a piece of length $`L`$ with quadratic coefficient $`\gamma`$ on the piece's own share, the gap $`f = z_{\text{cable}} - g`$ has $`f'' = \cosh\frac{x - x_m}{a}/a - 2\gamma/L^2`$, which changes sign at most where $`\cosh\frac{x - x_m}{a} = 2\gamma a / L^2`$; between those places $`f'`$ is monotone, so the smallest gap lies at a piece end or at the one root of $`f'`$ there. The verdict requires $`f \ge 0`$ at every piece end and every such root, which makes $`z_{\text{cable}} \ge z_{\text{ground}}`$ hold along the whole cable on the terrain itself.

The exemption next to every attachment, pylons as well as stations, is a modelling choice: the line clearance is required where the placer could restore it with a pylon, and closer than $`s_{\min}`$ to an attachment no pylon may stand, so a shortfall there could only reject the layout, never be repaired. Real lifts confirm the choice: requiring $`h_{\min}`$ next to pylons as well, or between profile positions as well, leaves real validation lifts without a strict layout that the exemption gives one (MEAS: the share of real validation lifts with a strict layout under each variant).

**Strictness.** Every lift has a strict layout. A placed or generated lift without one is refused, and a real lift of $`3\,s_{\min}`$ or more without one is a defect of the placer; only a real lift shorter than $`3\,s_{\min}`$, between whose stations no pylon may stand, may keep its mapped stations and a straight cable without one.

The placer is validated on every real validation lift by whether it has a strict layout and by the median pylons per km of each type (MEAS); the bar is the lifts row of *Regression thresholds*.

### Ride time and capacity

The ride time is $`T = L_{\text{incl}} / v_\tau`$, with the inclined length $`L_{\text{incl}} = \sqrt{L^2 + \Delta z^2}`$ and the learned line speed $`v_\tau`$ of the type (LRN, *Learned lift rules*).
A real lift's published capacity, and a capacity the user sets, is taken as given.
Every other capacity follows from the lift's carriers alone, never from its runs or the network: real capacities do not follow the skier flow their runs could carry, but the carrier an operator chose.
Carriers leave a station at a fixed interval $`\tau`$, so a lift carries $`n`$ persons per carrier times its carriers per hour (ENG, the ropeway capacity definition):

```math
Q = \frac{3600\,n}{\tau}
```

Here $`n`$ is the lift's published occupancy where it has one and the median occupancy $`n_{p50,\tau}`$ of its type otherwise (*Learned lift rules*); a placed or generated lift has none, so it takes $`n_{p50,\tau}`$.

**Chairlifts and gondolas** (circulating carriers): the interval is a fixed headway plus a boarding time per person,

```math
Q = \frac{3600\,n}{a_\tau + b_\tau\,n}
```

with the headway $`a_\tau > 0`$ and the time per person $`b_\tau > 0`$ of each type minimising $`\sum_\ell \lvert \ln\big(3600\,n_\ell / (a_\tau + b_\tau n_\ell)\big) - \ln Q_\ell \rvert`$ over the learning-set lifts of the type with a published capacity $`Q_\ell`$ and a published occupancy $`n_\ell`$ (LRN). Least absolute deviations in log space is the estimator consistent with the median $`\lvert \ln \rvert`$ error the capacity validation measures. $`Q`$ grows with $`n`$ and saturates at $`3600 / b_\tau`$, so an implausible mapped occupancy still gives a bounded capacity; chair passengers board side by side and gondola passengers file through one door, so $`b_\tau`$ is a time per seat for chairs and per person for gondolas.

**Aerial tram** (reversible jig-back). One cabin of $`n`$ persons departs uphill every ride plus dwell, so

```math
Q = \frac{3600\,n}{T + t_{\text{dwell}}}, \qquad T = \frac{L_{\text{incl}}}{v_{\text{aerial\_tram}}}
```

The dwell $`t_{\text{dwell}}`$ minimises the median relative error of this formula over the learning-set trams with known occupancy and capacity, in 1 s steps (LRN).
The formula is exact for a two-cabin tram, whose cabins depart from both stations at once, and $`t_{\text{dwell}}`$ is therefore an effective dwell: it absorbs the loading time, the share of single-cabin trams (W Wikipedia *Pendelbahn*), which depart uphill only once per round trip, and the difference between each tram's own speed and $`v_{\text{aerial\_tram}}`$, so it is no station time to be read off a timetable.
The cabin holds $`n`$ persons; with a published or set capacity it holds the published occupancy where there is one, and otherwise the fewest persons that carry $`Q`$ in one cycle, $`\lceil Q\,(T + t_{\text{dwell}}) / 3600 \rceil`$.

**Surface lifts and funiculars:** $`Q = Q_{p50,\tau}`$, the median published capacity of the type (LRN); their mapped occupancy is sparse and predicts the published capacity no better than the type median.

**Rounding** (owner rule). Every capacity the planner derives, of the carrier model or the type median, is rounded to the nearest multiple of 100 persons per hour, halves up, and is at least 100:

```math
\hat Q = \max\!\left(100,\ 100\,\left\lfloor \frac{Q}{100} + \frac12 \right\rfloor\right)
```

### Typical and extreme ranges

A lift value is **typical** inside p10–p90 of real lifts of its type, so 20 % of real lifts are atypical by construction, and **extreme** outside p1–p99, both over length, inclination and vertical (*Learned lift rules*; percentiles W statistical convention, values LRN).
A generated lift, of automatic extension or of *Connecting resorts*, is a chairlift or a gondola wherever one of them can serve its line, and an aerial tram only where neither can: a chairlift or gondola may serve a line whose length, inclination and vertical lie inside the type's extreme range, and an aerial tram a rising line that would carry a p99 warning as both, whose length, inclination and vertical lie inside the aerial tram's own extreme range and whose length is at most the horizon $`L_{\max} = \max_\tau L_{p99,\tau}`$ over the generatable types, beyond which every type would carry one. This type rule is the owner's; every other learned measure of the line ranks it and never rejects it. Of the types that may serve a line, the one of the highest posterior $`\pi_\tau \hat f_\tau(\ln L, v)`$ comes first (*Type posterior*); the type mix of *Build loop* and the score decide among them. A generated lift therefore lies inside the extreme range of its type and may lie outside its typical one.

### Commonness of a lift line

A learned percentile table $`q_0 \le q_1 \le \dots \le q_{100}`$ of a measure (*Learned lift rules*) defines its distribution function $`F`$ between the percentiles, linear and at the middle share of a run of equal percentiles. Beyond the extreme percentiles the tail mass is assumed to fall geometrically at the rate the data show it fall from the tail percentile to the extreme one, from 5 % to 1 %, starting from the mass the interior leaves at the extreme percentile, so the tail is continuous there and $`F`$ is monotone, also where tied percentiles give the interior another share than 99 % at $`q_{99}`$ (or 1 % at $`q_1`$); it needs no further parameter (ENG, a modelling assumption derived from the learned percentiles):

```math
1 - F(x) = \bigl(1 - F(q_{99})\bigr) \cdot 5^{-(x - q_{99}) / (q_{99} - q_{95})} \quad (x > q_{99}), \qquad F(x) = F(q_1) \cdot 5^{-(q_1 - x) / (q_5 - q_1)} \quad (x < q_1),
```

with $`F(q_{99})`$ and $`F(q_1)`$ the interior's values; where $`q_{99} = q_{100}`$, for example, the interior's run of equal percentiles leaves $`1 - F(q_{99}) = 0.5\,\%`$. In the degenerate case without a spread, $`q_{95} = q_{99}`$ (or $`q_1 = q_5`$), the decay has no length and no mass lies beyond the extreme percentile, $`1 - F(x) = 0`$ for $`x > q_{99}`$ (or $`F(x) = 0`$ for $`x < q_1`$). A tail that ranks needs a spread, $`q_{95} < q_{99}`$ for an upper and $`q_1 < q_5`$ for a lower tail; a tie there is a broken table, never a point mass. Every measure that ranks by a tail is continuous and its percentiles interpolate the values of all real lifts of the type, so equal tail and extreme percentiles can only come from a degenerate sample; a tie in a tail that never ranks, such as the lower tail of the profile sag, whose straight-ground lines give a run of zeros, is the interior's run of equal percentiles and is never evaluated as a tail.

A measure rare at both ends (length $`L`$, inclination $`i`$, vertical $`v`$) has the tail probability $`p = \min(1, 2\min(F, 1 - F))`$; a measure rare only where it is large (the terrain steepness at the top and at the bottom station, the top-station elevation, the profile sag) has $`p = 1 - F`$. The profile sag is the largest depth of the ground below the chord from the bottom station to the top, as a share of the rise, $`\max_s(\text{chord}(s) - g(s)) / \Delta z`$: a line that crawls flat and then climbs has a large sag. Two of length, inclination and vertical fix the third, so they count once, and the commonness of a line served by type $`\tau`$ is

```math
C_\tau = \min(p_L, p_i, p_v) \cdot p_{S_{\text{top}}} \cdot p_{S_{\text{bottom}}} \cdot p_{z_{\text{top}}} \cdot p_{\text{sag}}
```

Each factor is the share of real lifts of the type at least as unusual in that measure, so the product needs no weight. Its rarity is $`\rho = -\ln C_\tau \ge 0`$.

### Type posterior

Length, inclination and vertical of a line are dependent: two of them fix the third, and long lines rise more. Which type real lifts of a line's length and vertical more often are is therefore their joint frequency, not the least common of their separate tails. With $`\pi_\tau`$ the type mix (*Learned lift rules*) and $`\hat f_\tau`$ the density of the points $`X_\tau = \{x_i\}`$ of the type's $`n_\tau`$ real lifts, the posterior of type $`\tau`$ for a line $`x = (\ln L, v)`$ is

```math
P(\tau \mid x) \propto \pi_\tau \hat f_\tau(x), \qquad \hat f_\tau(x) = \frac{1}{n_\tau} \sum_{i=1}^{n_\tau} \varphi_{H_\tau}(x - x_i), \qquad H_\tau = n_\tau^{-2/(d+4)}\, \hat\Sigma_\tau, \quad d = 2,
```

a Gaussian kernel density estimate, $`\varphi_H`$ the bivariate normal density of covariance $`H`$ and $`\hat\Sigma_\tau`$ the sample covariance of $`X_\tau`$, whose bandwidth is Scott's rule (W Scott 1992, *Multivariate Density Estimation*), so no bandwidth is set by hand. The length enters by its logarithm because lift lengths spread by ratio. Only the types the type rule admits for a line compete, so an aerial tram, which serves only where neither a chairlift nor a gondola may, is never weighed against them. The station terrain, the top elevation and the sag rank a line through $`C_\tau`$ and do not choose its type.

### Line of a generated lift

Real lifts climb all the way: along the straight line from bottom to top, with $`g`$ the ground height at the profile positions of *Pylon placement*, the ground rises above the top station by

```math
o = \max_i g_i - g_{\text{top}}
```

and descends on the way up by the counter-descent

```math
c = \sum_i \max(0,\ g_i - g_{i+1})
```

A generated lift of type $`\tau`$ keeps both within the p95 of real lifts of its type, $`o \le o_{\max,\tau}`$ and $`c \le \bar c_\tau`$ (LRN, *Learned lift rules*), so its top is the high point of the line and it neither crosses a summit nor dips into a valley on the way up.
A new top whose line admits a chairlift by the type rule but whose chairlift fails the climb is moved back along the line onto the line's highest ground, $`b + t^\star (t - b)`$ with $`t^\star`$ the profile position of $`\max_i g_i`$, again on the moved line until its own highest ground is its top, so $`o = 0`$; the new top is offered there first, where a chairlift is built on the moved line, and at its own place when that system fails, while $`c \le \bar c_\tau`$ stays a gate of the moved line.
The steepness of the terrain at its stations ranks it through its commonness and never rejects it.

**Side by side.** The common stretch of two lift lines $`a`$ and $`b`$ is the part of each whose perpendicular foot falls inside the other. The lines run side by side when the common stretch is non-empty on both, and their separation is the mean distance over it,

```math
\bar d(a, b) = \frac{\int_{a^\ast} \mathop{\mathrm{dist}}(x, b)\,ds + \int_{b^\ast} \mathop{\mathrm{dist}}(y, a)\,ds}{\lvert a^\ast \rvert + \lvert b^\ast \rvert},
```

with $`a^\ast`$ and $`b^\ast`$ the two parts; the distance is linear along a straight line, so both integrals are exact. They run the same way when $`(a_1 - a_0) \cdot (b_1 - b_0) > 0`$ and the other way otherwise. No angle enters: a line at a wide angle to another has a short common stretch far from it and a large $`\bar d`$. A generated lift crosses no lift and keeps $`\bar d \ge d_{\text{par}}`$ to every lift running the same way and $`\bar d \ge d_{\text{opp}}`$ to every lift running the other way (LRN, *Learned lift rules*: each real lift's nearest such neighbour, so the statistic does not grow with the size of the domains; crossing pairs belong to the crossing rule).

**Leading somewhere.** A generated lift leads somewhere (owner rule): its top offers at least two ways on, counting the top being a node of the design, every slope starting at a node the top is walked to (*Walks*, within the longest-walk distance $`d_{\text{walk}}`$ in the directions the ground allows) and every station of another lift it is walked to, its own slope included,

```math
W(t) = [\,t \in N\,] + \#\{ r : \lVert s(r) - t \rVert \le d_{\text{walk}} \} + \#\{ x \text{ a station of a lift } q \ne \ell : \lVert x - t \rVert \le d_{\text{walk}} \} \ge 2,
```

with $`N`$ the nodes of the design and $`s(r)`$ the start of slope $`r`$; a top that holds only its own slope leads nowhere. A lift through which a later generated system reaches the network leads to that system and so leads somewhere whatever $`W(t)`$ counts, since its own slope then branches onto that system's runs. The share of real chairlift and gondola tops with $`W \ge 2`$ is a learning check (MEAS).

---

## Resort graph and connectivity

### Directed graph

The nodes are the design's nodes, then one node at every crossing of two runs; the edges are directed:

- a run $`r`$: a sub-edge between every two consecutive stops along it, downhill along the run;
- a lift $`\ell`$: bottom → top, and additionally top → bottom for gondolas, aerial trams and funiculars (ENG);
- a walk (*Walks*): in each direction its ground allows.

Two edges between the same two nodes stay two edges of a multigraph, and every edge weight is strictly positive.

### Imported runs and nodes

**Members of a resort** (definition). A resort holds every lift and run the data assigns it, plus every unassigned operating lift and confirmed downhill piste of its real network: a feature $`f`$ belongs to the resort when a chain $`f = f_0, f_1, \dots, f_k`$ of unassigned such features leads to a feature $`f_{k+1}`$ of the resort, each step with an end of one feature within $`d_{\text{merge}}`$ of the next feature's reach, a run's whole line or a lift's two stations (and an end is a run's first or last point or a lift station). This is the rule that joins real ends into one node, so a feature that continues a resort's network belongs to it, and one that meets nothing of it, however near its box, does not; only the mapped geometry decides.

Piste maps draw a downhill run downhill (W OpenStreetMap *piste:type*). An imported run keeps its mapped direction unless its mapped end lies more than $`\varepsilon_z`$ above its mapped start, in which case it is turned round; two ends within $`\varepsilon_z`$ of each other are level for the terrain (*Height tolerance*), so their height difference is no evidence against the mapper.
Ends are joined into nodes on their mapped coordinates, nearest pairs first, within the merge distance $`d_{\text{merge}}`$, the p75 gap from a real end point to the nearest end of another object (LRN); it is also the snap distance of new, moved and generated ends: an end that close to a node is that node, exactly as real ends are joined, so the design and the data join ends by one learned distance (*Graph edits*). A node holds at most one node that existed before and never both ends of one object, and its ends lie at most $`d_{\text{merge}}`$ apart pairwise, so a chain of ends each close to the next never spans more than one merge distance; stations of different lifts that close are one node, since lifts ending close together share one station. A node sits on its existing node where it has one, otherwise at the component-wise median of its lift stations where it has any, and otherwise at the component-wise median of its ends.

### Junctions

Lines that meet on the ground meet in the graph, in three separate mechanisms decided on the lines themselves:

1. **Ends that share a node** are joined by it (*Imported runs and nodes*).
2. **A node beside a run's interior.** A node within $`d_{\text{merge}}`$ of the interior of a run it is no stop of becomes a stop of that run at its nearest point there: the run splits at the node, so a skier on the run arrives at the node and leaves it only downhill along the run.
3. **Crossings.** Where two runs cross or touch between their chain nodes, both get one common node at the crossing, at the terrain height of that place, so a skier switches there both ways and every place on the ground has one height. Slopes lie on the ground, so two runs that cross always meet. A meeting at a chain node of either run is that node: the runs share it or it is a stop of the other run, and where each run holds a node of its own at the place they cross, the two nodes are merged into one, since no walk joins two nodes neither of which is a lift station (*Walks*); only a meeting at the very node both runs share makes no new node. Meetings closer along both runs than the resolution of the positions are one place (ENG).

Lift lines cross above the ground and meet nothing they pass over (ENG).

### Walks

Real maps model walks between stations and pistes as connection ways, "ways that connect ski lifts with each other", with a one-way restriction where the incline demands it, but many are unmapped, which leaves gaps that do not exist in reality (W OpenStreetMap *piste:type=connection*).
A blind merge closes those gaps, but it also makes steep gaps walkable *uphill*, which no skier can do. A walk therefore joins two places only in the directions the ground allows, under these scales:

| Symbol | Scale | Definition (LRN) |
|---|---|---|
| $`d_{\text{link}}`$ | Link distance | p95 of the distance from a real lift station to its nearest run end |
| $`d_{\text{walk}}`$ | Longest walk | p99 of the length of the operating mapped connection ways that are no feature of a validation resort; the learning resorts alone hold too few of them for a p99 |
| $`\varepsilon_z`$ | Height noise | *Height tolerance* |
| $`h_{\text{transfer}}`$ | Transfer height | p95 of the height difference of two stations of different lifts at most $`d_{\text{link}}`$ apart |

Walks exist only at lift stations (owner rule): a skier walks to leave or reach a station from the nodes around it, a node of a run or another station of the same complex, never between two nodes neither of which is a lift station, at any distance, and never to a place on a run's line that is no node of it. Runs that meet join only by sharing a node: ends within $`d_{\text{merge}}`$ of each other are one node (*Imported runs and nodes*), a node within $`d_{\text{merge}}`$ of a run is a stop of it (*Junctions*), and runs farther apart stay unconnected. The candidates are therefore every pair of a lift station and a node at most $`d_{\text{walk}}`$ apart. With $`d`$ the distance of a pair, $`\Delta z`$ the height of its end over its start, $`t_{\text{blue}}`$ the easiest class's target grade and $`\text{cap100}_{\text{black}}`$ the steepest class cap, a pair is

- **gentle** when $`100\,\lvert\Delta z\rvert \le t_{\text{blue}}\, d`$, a mean grade at most the median along-grade of the easiest runs;
- a **cliff** when $`100\,(\lvert\Delta z\rvert - \varepsilon_z) > \text{cap100}_{\text{black}}\, d`$: only the height beyond the noise counts, since two places a few metres apart differ by noise and relief within one cell, not by a cliff;
- a **transfer** when both ends are stations of lifts that no single lift joins and $`d \le d_{\text{link}}`$: a walk through one station complex.

With $`h(t)`$, $`t \in [0, 1]`$, the bilinear terrain height along the straight line from start to end, the climb on the way is $`c = \max_{0 \le t_1 \le t_2 \le 1} \big(h(t_2) - h(t_1)\big)`$. Between the edges of the bilinear patches it crosses, the line meets one patch, on which $`h`$ is a quadratic in $`t`$; so $`h`$ is monotone between its ends, the patch edges and the stationary point of each piece, and its values there give $`c`$ exactly, however short the line. A line over unknown terrain is no walk.

A direction of a pair is walkable when the two ends are one place ($`d = 0`$), or when

- the pair is a transfer and $`c \le h_{\text{transfer}}`$, like stairs and ramps of a station; or
- the pair is no transfer and no cliff, it is gentle wherever $`d > d_{\text{link}}`$, it rises $`\Delta z \le \varepsilon_z`$, and $`c \le h_{\text{transfer}}`$ where it is gentle, as on a village street, and $`c \le \varepsilon_z`$ otherwise.

Ends on either side of a ridge or a ravine therefore get no walk either way, and neither does a long walk over steeper ground, which would be skiing off piste. A walk is a *link* within $`d_{\text{link}}`$, a *long walk* beyond it, or a *transfer*.

### No climbing chain

Each walk over steeper ground may rise up to $`\varepsilon_z`$, so a chain of $`k`$ of them could climb $`k\,\varepsilon_z`$ up a slope no skier walks. A transfer and a gentle walk are *free*: each is kept as its own rule decides, since one walks through a station and the other at the grade of the easiest runs. Every other walk is *bounded*, and the walks satisfy the chain bound: every chain of walks from $`s`$ to $`t`$ that holds a bounded climbing walk has $`z_t \le z_s + \varepsilon_z`$.
Every bounded walk $`a \to b`$ that does not climb is kept, and one that rises more than $`\varepsilon_z`$ is a chain of its own that climbs too far. A bounded climbing walk with rise $`r = z_b - z_a \le \varepsilon_z`$ is kept if and only if

```math
\max_{t \in R_r^+(b)} z_t - \min_{s \in R_r^-(a)} z_s \le \varepsilon_z
```

where $`R_r^+(b)`$ is $`b`$ with every node it reaches and $`R_r^-(a)`$ is $`a`$ with every node that reaches it, both along the free walks, the walks that do not climb and the bounded candidates that climb no more than $`r`$, rises compared at the resolution of the positions. A chain of kept walks through a bounded climbing walk lies entirely among the walks its largest bounded climbing walk was tested on and passes through that walk, so it climbs at most $`\varepsilon_z`$. Each walk is decided on the candidates alone, so the result depends on no order. The extremes are dynamic programmes over the condensation of those walks, one strong component reaching all of itself.

Every distance compared with a threshold depends only on the objects it compares: the distance of two points is $`d = M \sqrt{(\Delta\lambda \cos\bar\varphi)^2 + \Delta\varphi^2}`$ with $`M = 111\,320`$ m per degree (W) and $`\bar\varphi`$ their mean latitude, a point's distance to a run is measured at the point's latitude, and a distance along a run in the run's own frame, so terrain or objects elsewhere never change a walk. A lift's horizontal length is this distance of its two stations, alike for a real lift learned from, a candidate line and a built lift.

### Core resort

Strongly connected components follow from Tarjan's algorithm (W Tarjan 1972). A design can hold several resorts, each a network of its own until it is joined to the others, so every component that holds both stations of at least one lift is a **core area**: runs only descend and a walk climbs at most $`\varepsilon_z`$, so only a lift closes a circuit a skier can repeat, and the smallest network that is a resort is one lift with its own way back (definition, no parameter):

```math
\mathcal{A} = \{\, K \text{ SCC} : \#\{\ell : \ell \subset K\} \ge 1 \,\}, \qquad \mathcal{C} = \arg\max_{K \in \mathcal{A}} \lvert K \rvert
```

For an entity $`e = (u \to v)`$ with SCC label function $`\text{scc}(\cdot)`$ and $`R`$ the nodes a directed path from a node of a core area reaches, each entity is exactly one of:

| Property | Definition |
|---|---|
| In core | $`\text{scc}(u) = \text{scc}(v) \in \mathcal{A}`$ |
| Dead end (one-way trip) | not in core and $`u \in R`$ |
| Disconnected | not in core and $`u \notin R`$ |

A dead end is reached from a core but leads back into none: a path from $`v`$ into a core area would put $`u`$ and $`v`$ into that core's SCC.
A bidirectional lift between two nodes of a core area stays in core, because its reverse edge keeps both ends in one SCC.
The properties are undefined while $`\mathcal{A}`$ is empty.

**Objects of a core area** (definition, no parameter). Every entity belongs to exactly one core area $`K \in \mathcal{A}`$ once $`\mathcal{A}`$ is not empty: an entity in core belongs to the core area $`\text{scc}(u)`$ of its ends, and a loose entity (disconnected or a dead end) to the core area nearest it in the plane,

```math
K(e) = \arg\min_{K \in \mathcal{A}} \; \min\Big(\min_{p \in V(e)} d\big(p, S(K)\big),\; \min_{q \in V(K)} d\big(q, S(e)\big)\Big) ,
```

with $`V(e)`$ the vertices and $`S(e)`$ the segments of the entity's plan line (a slope's routed line, a lift's straight line between its two stations), $`V(K)`$ and $`S(K)`$ those of every entity in core of $`K`$, and $`d(p, S)`$ the distance of a point to the nearest point of any segment of $`S`$, in the local metric frame; it is the least distance between the two sets of segments wherever no segment of one crosses one of the other, so a lift's long line counts along its whole length, not at its stations alone. The plane distance, not the network's, decides, because a disconnected entity has no path to any core area and a one-way entity a path in one direction only, so a network distance is undefined for exactly the entities to be assigned, while the plane distance is defined for each of them against every core area. Core areas are ordered by the summed plane length of their lifts, the longest first, and an exact tie of distances goes to the first in that order, so the figures of the core areas, each with its loose entities, add up to those of the whole design.

**Name of a core area** (definition, no parameter). A core area takes the name of the loaded resort that lists most of its real lifts, the first loaded on a tie, unless an earlier core area in the order already holds that name or it holds a number; otherwise, as a core area without real lifts, it takes the nearest place to its highest lift station that no earlier core area holds (*Names*), so every name is unique and holds no number.

## Automatic extension

Inside a given polygon $`A`$, the planner searches for **slopes first** and then the lifts that serve them.
One round runs on the extension grid of step $`2h`$ (*Local metric frame*).

### Run fields

1. **Sources.** Every network $`A`$ touches: each strongly connected component that holds a lift and at least one node inside $`A`$, with what earlier rounds added to it; field sources are the places of these grown networks a skier without black reaches from them (*Design patterns*): the cells of each run not in $`\mathcal{B}`$ whose start is such a place, and the cells of the nodes and lift stations that are such places. A black run's interior is no source, so every new lift starts or ends where blue and red skiers already are.
2. **Fields.** For each class $`\kappa \in \{\text{blue}, \text{red}, \text{black}\}`$, two multi-source least-cost fields with the length, grade and cross-slope terms of *Edge cost*; the earthwork term enters when each slopeline is re-routed (*Run gates*) and through the graded share that ranks its system:
   - on the **reversed** graph, $`\Phi^{\downarrow}_\kappa(\mathbf{x})`$ is the cost to ski from $`\mathbf{x}`$ *into* the network: the *new-top* pattern, where a new lift brings skiers up to $`\mathbf{x}`$;
   - on the **forward** graph, $`\Phi^{\uparrow}_\kappa(\mathbf{x})`$ is the cost to ski *from* the network down to $`\mathbf{x}`$: the *new-valley* pattern, where a new lift brings skiers back up from $`\mathbf{x}`$.

   This is Douglas's accumulated cost surface, and its predecessor pointers are the slopelines (W Douglas 1994).

### Candidate stations

With $`\Delta z`$ the drop to the network, $`\alpha`$ the aspect weight (*Aspect weights*) and realism $`\psi = \Phi_{\text{ideal}} / \Phi`$ (the cost at the learned target grade divided by the actual field cost; a positive ratio that can exceed 1 where a line runs steeper than the target, so it is capped at 1 in the typicality):

```math
\text{typicality}(\mathbf{x}) = \Delta z \cdot \alpha \cdot \min(\psi, 1) \cdot \max_{\tau \in \{\text{chairlift}, \text{gondola}\}} p_{S_{\text{top}},\tau}\, p_{z_{\text{top}},\tau}
```

The last factor ranks how common the new top is as a station (*Commonness of a lift line*): the tail probabilities of its steepness and elevation for the more common of the chairlift and the gondola. How far the station lies from the network is the length of its lift, which the system's score ranks as the room it uses (*Lift and system*), so it enters the typicality no second time, and a far station that opens a valley is ranked by what it opens per metre of its lift.

Candidates are the local maxima of typicality within the suppression radius $`r_{\text{nms}}`$ (non-maximum suppression, every peak; radius LRN: the median distance from a real lift top to the nearest distinct top, which bounds the number of peaks), inside $`A`$ and at least $`r_{\text{in}} = \min_\tau L_{1,\tau}`$ from the network, the shortest line a generated lift of any generatable type may serve by the type rule of *Typical and extreme ranges* (owner rule: a generated lift lies within the p1 to p99 length of its type), since nearer the network no generated lift reaches the station: how near the network a station stands otherwise ranks only through the length of its lift, never by a learned median.
They must also satisfy all of:

- $`\Delta z > 0`$ and $`\psi > 0`$: the slopeline descends.

How small its drop is ranks a candidate and never cuts it off: the typicality is multiplied by $`\min(1, 2F(\Delta z))`$, with $`F`$ the distribution of the vertical of real chairlifts (*Commonness of a lift line*); its realism ranks it through $`\min(\psi, 1)`$.

### Run gates

The slopeline is traced and **re-routed with the router of *Sketch → slope routing*** on its routing grid. Its ends snap onto the stations it joins (within the merge distance $`d_{\text{merge}}`$), and the run is draped, measured, labelled and gated on that one final line, so every measure it carries is of the line that is built. A run is admitted only if:

| Gate | Threshold |
|---|---|
| Drop | > 0 |
| steep300 | ≤ class cap300 |
| Glide | push $`P \le \varepsilon_z`$ (*Glide*) |
| Earthwork | no stretch of unrealistic earthwork longer than $`w_{\text{short}} = 100`$ m (*Earthwork*) |
| Inside $`A`$ | the whole run |

The first four rows are the router's own admission of a generated run of its class, applied again to the final line, since moving an end onto its station can change the drop, the steepest 300 m window, the push and the cross-slopes; the cap is the definition of the class and the black cap the owner's limit, nothing steeper is built, the glide is physics, no skier stops on a generated run, and the earthwork gate is the owner's rule that no generated run is built across a sidehill that needs unrealistic earthwork over more than a short stretch.

**Other run measures.** Its length, cross-slope and steepest climb neither reject nor rank a run beyond the push and the earthwork they cost: a system ranks by what it opens per metre of its lift (*Lift and system*).

**Strictly inside.** A line lies strictly inside $`A`$ iff it meets the boundary $`\partial A`$ nowhere and one of its vertices lies inside by the crossing-number test; a connected line that starts inside and never meets $`\partial A`$ cannot leave $`A`$. Two closed segments meet iff they cross properly, $`\mathop{\mathrm{orient}}(b_0, b_1, a_0)\cdot\mathop{\mathrm{orient}}(b_0, b_1, a_1) < 0`$ and $`\mathop{\mathrm{orient}}(a_0, a_1, b_0)\cdot\mathop{\mathrm{orient}}(a_0, a_1, b_1) < 0`$, or an endpoint of one lies on the other, with orientation 0 and inside its bounding box. The second case holds every touching end, every boundary vertex on a segment's interior (a tangency) and every collinear overlap, so a line on the boundary is never inside.

### Lift and system

1. **Type.** The lift runs from the run's network end to its fresh end. The fitting types are the types that may serve its line by the type rule of *Typical and extreme ranges*, in its order; the system takes the fitting type that ranks first by the type mix of *Build loop*.
2. **Lift constraints.** Both stations and the whole line lie inside $`A`$. It must not cross existing lifts, its new station must lie farther than the merge distance $`d_{\text{merge}}`$ (*Imported runs and nodes*) from every other station, since ends that close are one node, so a station nearer than that is the other station and no new one (definition, no parameter; a fresh end that falls on an existing node is no new station); how close real stations stand to one another, the station separation $`s_{\text{sep}}`$ (LRN: the median distance from a real lift top to the other lifts' stations), is a median and never rejects a station: a station near another serves little new terrain, which the score ranks, and it must have a strict pylon solution (*Pylon placement*).
3. **More runs.** Further runs of other classes from or to the same new station are added when distinct (mean gap > $`\delta_{\text{run}}`$, LRN: the p5 mean gap between distinct real runs starting within the walk-link distance of one lift top) and admitted by the gates, and the first one that is not black is added at a station whose runs are all black even when it is not distinct (owner rule: a blue or red way wherever one routes); from a new top also, per class, the cheapest slopeline to every node of the grown networks below it (a run to any other node never reaches the network), kept when its mean gap to every run and slopeline kept before exceeds $`\delta_{\text{run}}`$, so a new top opens more than its own run. Real domains hold the run length $`\nu_{\text{run}}`$ per length of lift (*Learned lift rules*, LRN), so a station whose lift spans the plane distance $`\ell`$ between its slopeline's ends holds about $`\nu_{\text{run}} \ell`$ of run: its own runs count as routed, its own run and the distinct runs of the other classes the gates admit, and then the further slopelines are taken one after another while the length held is below $`\nu_{\text{run}} \ell`$: first the shortest slopeline of each class the station's own runs lack, as many as bring it to the $`n_{\text{cls}}`$ classes real tops serve (*Design patterns*), then the rest shortest first, each counted only when it is distinct from the runs and slopelines taken before and passed over when it would overshoot $`\nu_{\text{run}} \ell`$ by more than the length still lacking, so the length held comes nearest $`\nu_{\text{run}} \ell`$. A further slopeline that another class also finds, on the same cells, is the same line: it counts once and is routed as each of those classes, since the gates may admit it as one class and not as another; every further run the gates admit and that is distinct from the runs kept before it is kept. A system fails on its own run, its line or its lift whatever further runs it holds, so further slopelines are offered only to a station whose own run and lift give a system.
   **Stations beside a run.** No walk joins a station to a run passing by (*Walks*), so a new station **stands on** a run of the grown design whose nearest place lies farther than $`d_{\text{merge}}`$ from it and either at most $`d_{\text{link}}`$ from it, the distance real stations lie from their runs (*Walks*), or at most $`d_{\text{walk}}`$ from it where the connecting slope between them (below) would be one piste with a run of its class (*One piste per run*). A station that stands on a run is moved onto its nearest such place, so skiers on the run board the lift or leave it onto the run, and the system is built on the moved station only (owner rule: a station near a slope snaps to it and is reachable there). A station that stays beside a run within $`d_{\text{link}}`$ that no connecting slope can join places no system.
   **Connecting slopes.** Within the longest walk $`d_{\text{walk}}`$ (*Walks*) a skier gets from a place on a run down to a station, or from a station down to a run, wherever the ground between has no cliff (a grade beyond the black cap $`\text{cap100}_{\text{black}}`$ over the distance less the noise $`\varepsilon_z`$) and climbs nowhere more than $`\varepsilon_z`$ on the way; beyond $`d_{\text{link}}`$ the walk rules walk such a pair only on gentle ground. Every such pair inside $`A`$ gets a connecting slope from the upper end down to the lower: the straight line between them, finished, draped, measured and gated as every generated run (*Run gates*), at the class its own steep300 gives, blue, red or black, the place becoming a node of its run (owner rule: no unjoined dead end beside a new station). A connecting slope that would be one piste with a run of its class, the run it joins included, is none: the station stands on that run instead, and a station or an own run that is joined only so places no system. This holds for the new stations against the runs of the grown design, for every new run against every station of the grown design and of its system, and a further run whose connecting slope fails is not proposed, while a station or an own run whose connecting slope fails places no system. In the round that plans them, a system whose new station stands beside a run of an admitted system, or the reverse, waits for the next round, which plans it on the grown design and joins them. A place within $`d_{\text{merge}}`$ of a node, of the grown design or of the system, is that node, so runs that meet at a node have one place there and one connecting slope joins it to a station, and a station whose nearest place on a new run lies within $`d_{\text{merge}}`$ of one of the run's ends is joined by the node at that end, whose own stations and runs every run from it shares, never once per run.
   **One piste per run in a system.** A system's runs, its own run, its connecting slopes and its further runs, are merged by *One piste per run* exactly as the runs of a join are, whatever their classes: easiest class first and longest first within a class, each run that braids with or lies beside a slope of the grown design or a run of the system kept before it rides that piste between its pieces, and a run of which the run gates refuse a piece is left out, in the first of the two orders that keeps the system's own run (owner rule: no runs piled up side by side, no braided or doubled slopes). The system's **own way down** is its own run's pieces with every run of the system they ride, followed from each place a piece meets another run, or, for an own run left in no piece, the runs passing both its ends; a system whose own run is left out, or whose own way down only slopes of the grown design carry, brings its lift no slope of its own and places no system.
4. **Capacity.** The lift carries the capacity of *Ride time and capacity* at the median occupancy $`n_{p50,\tau}`$ of its type; capacity never rejects or ranks a system.
   **Station sites.** A station's site is every DEM cell whose centre lies within $`d_{\text{link}}`$ of the centre of the cell the station stands in, the grade of each cell taken by central differences on the DEM grid. Its measures are the steepest grade $`g_{\max}`$ of the site, its relief $`h_{\text{rel}} = \max z - z_{\text{station}}`$, the height the site rises above the station, and its rock share $`\rho`$, the share of its cells steeper than the rock grade $`g_{\text{rock}}`$ (LRN: the steepest DEM-cell grade any real run of the learning set crosses, so rock is ground no real run crosses). Their distributions over every station of the generatable real lifts of the learning set, each lift once, per role (top or bottom), are learned (LRN). A proposed station, of Extend or Connect, whose site lies beyond the observed maximum of any measure for its role, or whose site is not wholly loaded, is not buildable (owner rule: a station stands only on ground some real station of its role stands on; the support, not a percentile); within the support the commonness of its site ranks a candidate fresh station, the one-sided upper tail of $`g_{\max}`$ times the two-sided tail of $`h_{\text{rel}}`$ (*Commonness of a lift line*), so a col or a shoulder ranks before a rock summit, while $`\rho`$ gates and ranks only a join's tops on a rocky crest (*Connecting resorts*). A station the user places is never refused for its site.
5. **Score.** What a system opens for what its lift costs (*Build loop*): the area it newly serves per length of its lift, since a lift costs with its length, times the vertical its lift gives that area, the aspect weight of its main run and the purpose weight of its lift,

```math
\text{score} = \frac{|A_{\text{new}}|}{\ell_{\text{lift}}} \cdot \Delta z_{\text{lift}} \cdot \alpha \cdot \beta_{P} \cdot \gamma \cdot \chi
```

Here $`|A_{\text{new}}|`$ is the area of the skiable planning cells (*Build loop*) in the strip of one of its runs, within $`r_{\text{serve}}`$ (*Learned lift rules*, LRN) of the run and nearest to a vertex of it that is not one of its ends, and within $`r_{\text{serve}}`$ of no run of the grown design, $`\ell_{\text{lift}}`$ the plane length and $`\Delta z_{\text{lift}}`$ the rise of its lift, and $`\alpha`$ the aspect weight of the bearing its main run faces (*Aspect weights*), which weights the terrain it opens by how often real runs face that way. $`\beta_P`$ is the purpose weight (*Design patterns*) of the purposes $`P`$ its lift holds on the grown networks with its runs added: the classes of its runs from its top that lead back to its bottom, directly or over the grown networks, decide repeat; a run from its top, or its top itself, that leads on skis to a lift's bottom decides connect; the ground at its stations decides summit and valley. A new station within $`d_{\text{merge}}`$ of a run of the grown design is a stop of that run, as the resort graph makes it (*Resort graph and connectivity*): a skier at it skis on down the run, and the run's skiers above it reach it, so a lift whose station splits a run holds the purposes that run gives it. $`\gamma = e^{-\bar P / \varepsilon_z}`$ is the glide factor (*Glide*) of the mean push $`\bar P`$ of its runs, 1 where a skier glides down every one, so of two systems that open alike the one whose runs need no pushing comes first. $`\chi = L / (L + L_e)`$ is the graded share (*Earthwork*) of its runs together, 1 where none cuts beyond the limit, so of two systems that open alike the one built by normal grading comes first. The strip leaves out the half discs beyond a run's ends, which a short system in fresh terrain would otherwise count as served, so a short run serves no more per metre than a long one, as on real domains, whose runs overlap at their ends. The score is the efficiency of a lift, a ratio of two measures of the system times a third, weighted by two learned shares in $`[0, 1]`$ and by no tail probability: the commonness of the stations ranks the candidates (*Candidate stations*) and that of the line the type it is built as (*Typical and extreme ranges*), not the order in which the room is spent, since a product of tail probabilities spans orders of magnitude between lines that are each common enough and would spend the room on the commonest lines wherever they stand.

### Build loop

- Each round plans its systems on the networks the earlier rounds grew and admits its best one: the next round plans on the networks it grows, so every system is planned on every earlier admission, its lift held off theirs (*Line of a generated lift*) and its stations joined to their runs (*Lift and system*), and a system that fails the SCC gate waits for the next round, which plans it anew. A system only an aerial tram may serve ranks after every system a chairlift or a gondola may serve, so a tram stands only where the grown networks offer no other system, the type rule of *Typical and extreme ranges* applied to the order of admission.
- Generated type counts follow the learned type mix $`\pi_\tau`$ (*Learned lift rules*, LRN), as a rank and never as a cap. Of $`n`$ lifts each of type $`\tau`$ with probability $`\pi_\tau`$, the count $`X_\tau`$ of type $`\tau`$ is binomial. With $`c_\tau`$ lifts of type $`\tau`$ among the generated ones and $`n`$ the count including the next, the mix with the next lift of type $`\tau`$ is as common as the share of mixes holding at least as many of the type, rare only where large (as the one-sided tails of *Commonness of a lift line*):

```math
M_\tau = \min\bigl(1,\ 2\,P(X_\tau \ge c_\tau + 1)\bigr), \qquad X_\tau \sim \mathrm{Bin}(n, \pi_\tau)
```

  so a type at most at its share has $`M_\tau = 1`$ and every further lift of a type above its share lowers it, without a bound. The fitting types of a line rank by $`\pi_\tau \hat f_\tau \cdot M_\tau`$, the type posterior of *Typical and extreme ranges* times the commonness of the mix with it, so a type further above its learned share ranks lower and no type is ever refused for the mix. A system's score carries no factor of the mix: it would rank the short lines a chairlift serves above the longer lines of an over-represented gondola. Joining lifts of *Connecting resorts* count toward the mix of their own tool.
- Every admitted system must pass the **SCC gate** (below). A system whose own way down and lift pass it but not all of its further runs keeps its own way down and, in order, each further run the gate admits together with those kept, and is ranked again on what it then serves, as a further run whose line fails is left out (*Lift and system*).
- The **SCC gate**: both ends of each of its runs and lifts lie in one strongly connected component that holds a network $`A`$ touched, and every network of the design, a strongly connected component that holds a whole lift before the extension starts, keeps a component of its own: all its nodes lie in one strongly connected component of the grown design, and no strongly connected component of the grown design holds nodes of two networks; and the top of every generated lift is reached from a network $`A`$ touched by a skier without black (*Design patterns*, owner rule: no connection between lifts is black only). The sources of *Run fields* make a blue or red way the way a new lift is reached wherever one is buildable, and a black hill, a lift whose bottom only a black run reaches and whose top such a skier reaches, stays. A new run or lift can replace a walk connection as well as add one, so the condition is required of every node of every network, not of one node standing for it: automatic extension never splits a network, so every skier connection inside a network survives, and never joins two networks, whether they would meet at a shared station, at crossing runs or by a walk connection; joining them is *Connecting resorts*.
- Systems are ranked by the score of the type they are built as: the fitting types of a system are those the type rule admits and that have a strict pylon solution on its line, and each takes the fitting type that ranks first under the current mix, its lift, pylons and capacity are built for that type and it is scored for it, and the highest such score is picked, among the systems whose top leads somewhere on the proposals admitted before it (*Leading somewhere*) first and only then among the others, since the finished extension keeps a lift whose top leads nowhere only where a later system reaches the network through it. Of systems of exactly equal score the first in a fixed order is picked.
- Each round re-plans on the grown networks, so lifts chain. The skiable cells of a round are those its run fields of the admitted classes reach from the grown networks in either direction, as in the definition of $`r_{\text{serve}}`$. The extension holds as many lifts as real domains hold on the terrain it is to serve: its **room** is $`n_{\text{lift}} |S_0|`$ (*Learned lift rules*, LRN), with $`|S_0|`$ the area of the round's skiable cells within $`r_{\text{serve}}`$ of no run of the design before the extension, and a round admits a system only while one more generated lift brings their count nearer the room than it is without it, $`N_{\text{gen}} + \tfrac{1}{2} < n_{\text{lift}} |S_0|`$. No learned measure rejects a system: within the room the round's best-scored system that newly serves a skiable cell is admitted, every lift with all its runs, its further runs held to the length real domains hold per length of lift (*Lift and system*). The rounds stop when the room is filled or a round admits no system, so how many lifts the extension holds follows from the terrain, and a lasso moved by a planning cell holds about as many; a system that newly serves no cell is never admitted, and stacking systems where runs already serve stops by construction.
- **Leading somewhere.** The finished extension keeps only lifts that lead somewhere (*Line of a generated lift*): every lift whose top has fewer than two ways on in the finished design, and through whose system no later system reaches the network, is removed with the runs that start at its top, while a station another system uses stays; every proposal that then lacks a station it uses or no longer passes the SCC gate on the proposals kept before it goes too, the dependencies of the rest are found anew, and the test is repeated until none fails. It is judged on the finished extension and not at admission, because a top that holds only its own slope leads somewhere once a later system starts at it. At the fixed point every top leads somewhere and every dependency is found on the proposals kept; the mix only ranks, so no lift is rebuilt or removed for it.
- A system built on an earlier one passes the gates only together with it. A system depends on the earlier systems whose stations it uses, together with the systems these depend on, and on nothing else when on these alone every one of its runs and lifts has both ends in one strongly connected component that holds a network $`A`$ touched. Otherwise it reaches the network through other earlier systems: starting from all of them, groups of them are left out, latest first and each together with the systems that depend on it, whenever the system still reaches the network without the group; a group it cannot do without is halved and its later half tried first, down to single systems, so every system it depends on is needed beside the others. Dependence is reference or connectivity only; how close another system's run passes never makes one.

### Connecting resorts

Connecting is its own tool on a lasso $`A`$: if $`A`$ touches $`m \ge 2`$ networks (at least one node of each inside the polygon $`A`$), it joins all of them into one network a skier crosses both ways by skiing, walking and riding lifts up, never riding a lift down, except by the two-way lifts of the last resort below; only networks that hold a whole lift take part, not a station left only by riding down.
A join is a set of **systems**, each a lift up from a bottom station to a top station together with its own run from that top straight back down to that bottom, and of **runs skied alone**: a system offers an arc up by its lift, which brings its own run along, and an arc down by its run alone, without its lift. Every lift of a join has its own run, and a run alone carries a skier one way without a lift.

- **Stations** are the networks' nodes inside $`A`$, each node its own station even where several lie in one planning cell, the cells of a square lattice over $`A`$ of spacing $`s_{\text{sep}}/\sqrt{2}`$, so every point of $`A`$ lies within half the station separation of a station (*Lift and system*), or of spacing $`s_{\text{sep}}`$ where that lattice holds more pairs of cells within the longest lift line $`L_{\max}`$ than the pair budget $`P_{\max}`$ (owner rule: the station pairs one connect plans within its hard time limit, above those of every lasso of the must-join pairs of *Validation*), and the peaks of the terrain in $`A`$, the cells highest within the suppression radius $`r_{\text{nms}}`$ (*Candidate stations*), where a top climbs from every side and slopes leave in every direction; lattice cells and peaks that hold a node are that node; a lattice cell or peak a lift may end at in a role stands on a buildable site for that role (*Station sites*). A station is a start or an end of the chain for the network its node belongs to; a station holding nodes of both networks is a start, so every chain rides at least one system.
- **A system edge** joins two stations within the longest lift line of any generatable type whose run down could glide: with $`\Delta z`$ their height difference and $`\ell`$ their horizontal distance, a run between them is at least $`\ell`$ long, friction takes $`\mu`$ of head per horizontal metre and drag only more, and it is entered with at most $`\eta_c`$, so it glides (*Glide*) only where $`\Delta z + \varepsilon_z + \eta_c \ge \mu\,\ell`$, a physical bound that holds for every run. Whether its run is a candidate never depends on its lift: the edge offers its lift arc only where a lift of some generatable type may serve the line by the type rule of *Typical and extreme ranges*, on a line that climbs as real lifts do (*Line of a generated lift*), all measured exactly as for the lift that is then built, at the stations' own positions (a network's own node where the station is one); every other edge offers its run arc alone. A liftable edge's rarity is $`\rho = -\ln C_\tau`$ (*Commonness of a lift line*) of its type of the highest posterior (*Type posterior*).
- **The systems in view:** the systems leaving a top station within each of the eight compass sectors form a group ranked from the lowest bottom up, and those reaching a bottom station within each sector a group ranked from the highest top down; in every group the systems a chairlift or a gondola may serve come first and those only an aerial tram may serve after them, so a line beyond the chairlift and gondola extremes comes into view only when no chain exists without it. Of the systems a search still holds (those that have not left the graph and that its branch does not exclude), it sees at depth $`d`$ the first $`d + 1`$ of every group, so at depth 0 runs end as low and lifts reach as high as the terrain allows. A system that leaves the graph, loses its lift arc or whose lift a branch excludes brings the next one of each of its groups into view while its own run arc stays in view, so a shorter line stands in for an extreme one whose run or lift fails or conflicts. Groups are ranked once, ties in a fixed order.
- **The join** is the cheaper of two unions: the cheapest directed path from a station of the first network to a station of the second, then the cheapest path back with the lifts of the first path free, and the same with the path back searched first (W Dijkstra 1959), on the arcs of the systems in view at the least depth at which both paths exist; a deeper view holds every system of a shallower one, so that depth is found by bisection between depth 0 and the depth at which every system held is in view, and a weaker system serves only where the stronger ones leave no join. A lift arc costs $`1 + (\rho / \rho_{\max} + \delta) / (2(2n + 1)^2)`$ with $`n`$ the number of stations, $`\rho`$ its rarity, $`\rho_{\max}`$ the largest rarity of all systems and $`\delta = 1 - \gamma\chi`$ the deficit of its system's run, from its glide factor $`\gamma`$ (*Glide*) and its graded share $`\chi`$ (*Earthwork*), and its largest value, 1, until that run is routed, and a run arc costs $`(1 + \delta)/(2(2n + 1)^2) + \beta/(2n + 1)`$ with $`\beta = 1`$ while its run is black or not routed yet and $`\beta = 0`$ once it is routed blue or red; a join counts $`\beta/(2n + 1)`$ once for every run it skis across on either path, its lift built or not, and a lift ridden free on the second path costs only $`(1 + \delta)/(2(2n + 1)^2)`$. The two paths hold at most $`2n`$ arcs, so the terms $`\beta/(2n + 1)`$ of a join sum to less than one lift and all its other extra terms to at most $`2n/(2n + 1)^2`$, less than one of them: the fewest lifts come first, then the fewest black runs across (owner rule: a skier crosses a join on blue and red, black only as a further slope), and between those the most common lifts, the runs a skier glides down on normally graded ground and the fewest runs. A run not routed yet ranks as the worst a routed run can be, black included, so between equally many lifts the search prefers the runs it knows to the runs it would have to route, and the near-equal joins of a plateau are not tried one after another as each routed run turns out worse than the unknown ones; a deficit or a $`\beta`$ learned once a run is routed only lowers a cost, so every bound of the search restarts from cost 0 and is raised again on its next evaluation. A join so gains every slope that saves a lift. The run arcs of the edges no lift may serve come last: they join only where the edges a lift may serve leave no join at any depth, and such a join ranks after every other.
- **Each system's run** is the cheapest slopeline of an admitted class from its top to its bottom (*Run fields*), re-routed and admitted by *Run gates*: first as the easiest of blue and red whose slopeline keeps within that class's 300 m cap on the planning terrain, else the hardest of them that has a slopeline there, whose looser cap its run keeps with the least grading, and as black only where neither has one, then as the others in the order blue, red, black; the system keeps the first run that passes, so a run is black only where neither blue nor red passes. The slopelines from one top to the bottoms of its systems in view come from one least-cost search bounded by a cost that starts at the plane distance to the farthest bottom, which no slopeline can undercut, and doubles until every bottom is reached or a doubling reaches no new cell while half the bound is at least the costliest step of the class, which proves every cell left unreached unreachable. Each lift is the joining lift of the types that may serve its line, the one of the highest posterior first (*Typical and extreme ranges*): the one the type mix of *Build loop* admits, counting the join's earlier lifts, else the first of them, with a strict pylon solution, inside $`A`$ and in conflict with no lift. Each lift of a join carries the capacity of *Ride time and capacity* at the median occupancy $`n_{p50,\tau}`$ of its type.
- Each join's lifts are checked before any of its runs is routed: a lift whose line leaves $`A`$, conflicts with a lift of the design or has no strict pylon solution of a type its line admits loses its lift arc and keeps its run arc. Then each search builds the runs of the cheapest join, its lifts' own runs and its runs skied alone in one step, together with those of one alternative join per system it uses, each alternative avoiding every system of the step not yet built, so a step holds what the search would try next if they failed.
- A system fails **on its own** when no admitted class gives it a run, or its run with its ends on the stations fails *Run gates*; it leaves the graph. Its lift fails on its own when its line leaves $`A`$, conflicts with a lift of the design or has no strict pylon solution; it loses its lift arc. A lift whose line conflicts with a lift of an earlier join loses its lift arc for this join only. Either way the next systems of its groups come into view; a system coming into view may make a chain cheaper or shallower than a bound the search holds, so every bound of the search restarts from depth 0 and cost 0 and is raised again on its next evaluation.
- **One run per line.** The slopelines from one top share their search, so the run of one system or a run skied alone is often the start of a longer run from the same top. A run of a built join that a longer run of the join from the same start follows within the run gap $`\delta_{\text{run}}`$ (*Lift and system*) on average, and passes at its end within the merge distance $`d_{\text{merge}}`$, is that longer run: it is left out of the join, and its end, within $`d_{\text{merge}}`$ of the longer run's interior, becomes a stop of it (*Walks*), so its way down remains. Runs are compared longest first, each against the longer runs kept, so a left-out run's way down never depends on another left-out run.
- **No braids.** Two runs routed down one fall line from different places braid: they cross at every bend, as no two real runs do, since real runs that meet merge into one. A run of a built join braids with a line, a longer run of the join or a run of the design, that it properly crosses at least twice (a definition: a line crossed a second time is crossed again) beyond $`d_{\text{merge}}`$ from its start, each crossing lying farther down both lines. The braid spans from its first crossing to its last, widened to the stretch around them on which the two runs are one piste (*One piste per run*), a run's approach to its own junction included. The run then meets the other line at a node of it near the foot of the braid's first contact, a stop of the other line (*Walks*), and leaves it at a node near the foot of its last contact down to its own end, a node of the design or of the join within $`d_{\text{merge}}`$ of such a point being that node; the piece above is left out where the other line passes the run's start within $`d_{\text{merge}}`$ above the first crossing, and the piece below where it passes the run's end within $`d_{\text{merge}}`$ below the last, since the other line carries the skier there. A piece is the run's own line to the point where it leaves it, then the **crossing** to the node: the router's line for the run's class along the straight sketch between the two (*Sketch → slope routing*), or the straight line where they lie closer than one routing step, which the routing grid cannot resolve. A piece above leaves the run's line at its point nearest the node within the short window around the first contact, never beyond the last, and a piece below at its point nearest the node within the short window below the last contact, so it never parts above where the two belts really part. Every piece is held to *Run gates* on its own line, a piece below entered with the head a skier carries down the other line from rest at its start to the node (*Glide*), and must be no piste with the other line; where it is not, the node steps along the other line one $`d_{\text{merge}}`$ at a time out to the short window from the foot, nearest first, both ways for a piece above and only downstream for a piece below, and the first that holds is the piece. Where no node holds the piece below, or it is shorter than the short window, a piece no piste is, it is left out and the skier continues on the other line; where no node holds another piece, the run is refused. Runs are taken longest first, each against the lines kept before it, and every piece is examined again, so no kept run braids with any line before it.
- **One piste per run** (owner rule). Two pistes whose belts overlap are one piste to a skier: the belt of a run is its centreline widened by half its width $`W`$ (*Width*) each side, and two belts overlap where the centrelines lie closer than the sum of the two half-widths, the distance taken from every vertex of each line to the nearest point of the other line's segments, so the overlap of two lines is exact at their vertices whatever their spacing, and an overlap ends where that distance less the two half-widths crosses zero between the vertices of the run and the feet on it of the other line's vertices, so no vertex spacing cuts it short. Overlaps of two runs parted for less than the short window of 100 m are one braid, its length the sum of the overlaps from the first contact to the last, unless the parting goes around a hill: ground between the two branches, crossed between the points at the same share along both and sampled at the terrain's cell size, rising more than the height tolerance $`\varepsilon_z`$ above both. A run of a built join and a run of the join kept before it or a run of the design lie side by side where they braid, both lines running down, over more than the short window anywhere along them, measured along either line: a short run inside a longer one's belt braids with it for less than the short window along its own line but for longer along the other's, and a braid along the other line is the run's own from the foot on the run of its first contact to the foot of its last, a junction at a run end included and whatever their classes, since within one belt two runs are one piste; runs that fan out from one top or split near their ends part within the short window and are two, so a split is two routes only where the branches part for longer than the short window or around a hill. Such a run is one piste with the other one on that stretch: it ends where its belt first meets the other belt, at a stop of the other run (*Walks*), and starts again where they part, a branch of the other run down to its own end, so the shared piste exists once and one piste splits into branches near its end instead of two pistes running down side by side; the piece above is left out where the stretch starts at the run's start and the piece below where it ends at the run's end, since the other run carries the skier there. Every piece is built, crossed and held as in *No braids*; where the branch to the run's end does not pass or is shorter than the short window, a piece no piste is, the run ends where it meets the other one and the skier continues on it, and where another piece does not pass the run is refused. Runs are taken easiest class first and longest first within a class, so a piste two classes share keeps the easier class, and every piece is examined again. A refused run is left out whole, as if never examined, so no later run rides it, and never kept braiding or beside the other run (owner rule, strict: no braided or doubled slope stays). Where runs are left out, the runs are merged once more with the left-out runs first within their class, so a left-out run claims the shared piste and the run that refused it rides it instead; the first of the two orders that holds is taken. An order holds where the join still joins its networks, every lift keeps its own way down, and the networks are crossed both ways at no harder a class than before the merge, since riding a harder piste between a run's pieces never makes the way across harder (owner rule: black only as a further slope, never as the only way across). A join that holds in neither order is no join, and the systems whose runs the first order leaves out leave the search of that pair of networks, so it goes on to the next chain; a system whose own run both orders leave out places no system (*One piste per run in a system*).
- **Shared stations.** A built join's new lift station that is a transfer to a station of another lift, of the join or of the design, both ways by the walk rules (within $`d_{\text{link}}`$ and climbing at most the station-transfer height $`h_{\text{transfer}}`$, *Walks*), the nearest first, moves onto that station, and the join is built again on the moved stations, its lifts laid out and its runs gated anew; it keeps them only when every system still builds and the networks are joined (owner rule: lifts ending close together share one station).
- Two systems of one chain whose lift lines conflict with each other fail only **as a pair**: they exclude the chains that ride both lifts, not either system, and an excluded system keeps its run arc, so its run still serves a chain that does not ride its lift. The search keeps a set of branches, each the systems it excludes, and takes the chain of the least depth and then the least cost over all of them; a chain that holds an excluded pair replaces its branch by two, one without each of the two systems (W Lawler 1972), each starting at depth 0 since its exclusion may bring weaker systems into view. The chain built is thus the cheapest one that holds no excluded pair, and either system of a pair still serves in a chain without the other.
- A branch leaves the search only when no chain is left even with every system it holds in view; systems only leave the graph and exclusions only grow, so such a branch never has a chain again. Every search step removes a system or excludes a pair held by the chain before it, so the search ends.
- **The search budget.** A connect has a hard time limit, and each verifying round routes its runs in one or two batches, the most promising classes first and the other classes of the runs that failed second, one batch after the other. The search therefore routes at most $`B_{\max}`$ batches (owner rule: the budget the time limit implies, within which the joins of the must-join pairs of *Validation* are found on every one of their lassos); a verifying round that could pass the budget is not started, and from then on no search for a chain of systems runs again, for this pair or any other. A pair for which the search found no join within the budget is a pair no chain of systems joins, and the two-way lifts of the last resort join it. Where rock walls leave no run between the networks, the search so ends after a bounded number of rounds instead of routing every station pair across the walls.
- **Stations where the runs part** (owner rule: every new top moves down to where its runs split and every new bottom up to where its runs meet, so no lift climbs above the point the join needs). After one piste per run, the new stations of the join move, tops first, then bottoms, each the same way whatever the lasso. The **paths** of a station are every way along the join's runs oriented away from it, down from a top and up from a bottom: each run that leaves the top (or reaches the bottom), continued through every run that goes on from its far end and branching into every run that leaves its line within $`d_{\text{merge}}`$ on the way. A station with fewer than two paths has nothing to split. Otherwise the first path is the **trunk**, and the **split point** is the arc $`s`$ along it, from the station on, of the trunk's last vertex before its belt first parts from another path's belt (*One piste per run*: centrelines farther apart than the sum of the two built half-widths, the half-width of the other path taken at its vertex nearest), the least such arc over the other paths, so the paths run as one piste up to $`s`$ and the trunk parts from one of them beyond it. The split point never passes what the stretch above it must keep: the first point along the trunk within $`d_{\text{merge}}`$ of an end of a run of the join outside the paths, of the far end of a path's run that no run of the join continues, or of a station of another lift of the join caps $`s`$. A split point within $`d_{\text{merge}}`$ of the station is the station itself, which then already sits where its runs part. Otherwise the station moves to the trunk's point at $`s`$, or, where that move fails, to the points $`s - d_{\text{merge}}`$, $`s - 2 d_{\text{merge}}`$ and on back along the trunk, the first that holds, while the arc exceeds $`d_{\text{merge}}`$. A top tries each such point of the trunk and then, where its lifts' lines climb over ground higher than it just before it, the point their lines move it back to on that crest, each line's highest ground as for a chairlift top just past a crest (*Line of a generated lift*), when that point lies within $`d_{\text{merge}}`$ of the trunk's point and so is the same node: a split point just past the rim of a saddle stands on the rim, where real lift tops stand, never a merge step up the crest. At the new point a run of the paths wholly above it goes, since that stretch belongs to no lift, a run from above that goes on below it passes it within the sum of the two half-widths there and is cut at it, gated anew on its nodes (*Run gates*), and every run below it stays; every lift at the station is laid out again as the joining lift of its new line (a strict pylon solution inside $`A`$ in conflict with no lift of the design, and never an aerial tram where a chairlift or gondola stood). A move holds when every run from above that goes on below passes the point so and its cut passes its gates, every lift keeps its layout and its own run, the networks still join, and no two runs of the join, nor one of them and a slope of the design, become one piste (*One piste per run*); where no point back to the station holds, the station stays above the point where its runs part, which ranks its join below every join of equally many lifts and crossing without such a station (*The join built*). A station that is also another lift's station of the other role, a mid-station, or that a run of the join reaches at a top or leaves at a bottom stays where it is: it is already the junction where the runs from above meet the runs below, and moving it down for its top would put the other lift's bottom below the point where its arriving runs meet, as moving it up for its bottom would put the other lift's top above the point where its runs part.
- **The join built** (owner rules: a join a skier crosses only on black ranks below every join crossed on red or blue, black then serving as a further slope only; a longer join that joins the same networks brings nothing, and developments affecting the landscape are avoided as much as possible, W Alpine Convention Tourism Protocol Art. 14(2)). The first chain that builds whole opens a set of candidates: each chain built is excluded as a combination of lifts, and the search goes on building every further chain of no more lifts whose runs are all routed already, and, while every candidate needs black to cross, every further chain of no more lifts that skis no run across routed black, its runs routed first; it stops at the first chain that holds more lifts or would need a run routed without that prospect. Of the candidates the join is the one of the fewest lifts, then of the easiest crossing, the least class $`c`$ in the order blue, red, black at which the two networks lie in one strongly connected component over the lifts ridden up, the walks and the slopes of class at most $`c`$, then of the fewest stations left above the point where their runs part (*Stations where the runs part*), then of the fewest new tops on a rocky crest, a site (*Station sites*) whose rock share is above 0 and that rises nowhere above the top beyond the height tolerance ($`h_{\text{rel}} \le \varepsilon_z`$), so its ground falls away on every side (owner rule: such a top ranks below one that is not, never refused), then of the least built length $`\sum_{\text{lifts}} \ell + \sum_{\text{runs}} L`$ of horizontal lift and run lengths; of equal rank the one found first.
- **Further runs from the new tops** (owner rule: the fewest lifts, and runs as varied as the terrain offers, blue or red wherever possible). Once the networks are one, every new top station of a join opens, besides the join's own runs, the blue and red runs the terrain offers in every other direction. The slopelines from one top all come from one least-cost search, so they leave it along a few branches only, and one to a node far below follows the fall line the design's pistes already take; a further run therefore leaves along each way off the top and ends where it first meets the design. For each of the classes blue and red two kinds of slopeline are taken: one per king step of the class's skiing graph off the top, continued by the class's least-cost field (*Run fields*) down to the nearest place within $`d_{\text{merge}}`$ of a node or of a run not leaving the top, of the design and of the joins this join builds on; and the top's least-cost slopeline to every such place below it or to the runs leaving the top, cut at the first place where it meets one of them after leaving them. A run ending there is a stop of the run it meets (*Walks*). The heading of a line is the direction from its start to its point the short window $`L_w`$ of 100 m down it, or to its end; two lines leaving one point at the angle $`a`$ lie $`2 s \sin(a/2)`$ apart $`s`$ down them, so belts of half-widths $`h`$ and $`h'`$ at the top part within the short window where $`2 \sin(a/2) > (h + h') / L_w`$, and only then do the two leave the top on genuinely different ways (*One piste per run*). Per class and kind the slopelines are taken the farthest heading from the top's runs and from those taken before first, each with its class's narrowest half-width, $`W/2`$ at a level cross-slope (*Width*), and one that does not part from all of them is not routed; the rest are routed in one step, their ends snapped onto the top and onto the node they end at, held to *Run gates*, and kept only when blue or red. Their final lines are taken again the farthest heading first, and one is kept when it parts from each run of the top kept so far by the heading rule with the built half-widths, lies beyond the run gap $`\delta_{\text{run}}`$ (*Lift and system*) from each on average, and neither braids with nor lies beside any run of the design or of the joins (*No braids*, *One piste per run*); a run that does is left out whole, never cut into pieces, and a run kept counts for the next. No lift is added for them, so the joins and their lifts stay as built.

The networks are joined pair by pair, the largest pair first, until one remains. When the networks left after a join cannot all be joined and lifts of that join conflicted with systems their searches tried, that join is searched again for its cheapest chain that does not hold all of those lifts, and every join after it anew; when no such chain is left, or no lift of that join was in the way, the next pair is joined first at that step, and when no pair is left the step before it is searched again in the same way. Each repeat excludes the chain it replaces, so the search ends. A join whose lifts stand in the way of the rest is therefore replaced while its pair has another chain without all of them; joins are not varied for any other reason, such as their stations or the type mix.

**Two-way lifts, the last resort** (owner rule: a lasso that touches two or more networks always joins them). When no sequence of joins so searched ends with one network, within the search budget, the same search over join orders, with its backtracking, runs again, and a pair that no chain of systems joins may now be joined by **two-way lifts**, lifts of the generatable types that run both ways (gondola and aerial tram), which skiers ride down as well as up and which have no run of their own; a join the rest cannot follow is taken back as any other. Their chain is the cheapest undirected path between a station of each group (W Dijkstra 1959), at the lift-arc cost of the join with $`\delta = 0`$, since a two-way lift has no run of its own, so a path of at most $`n - 1`$ arcs takes the fewest lifts first and then the most common ones, over the system edges and the station pairs within reach whose run could not glide, which only such a lift may serve and which are measured only once the last resort is reached; each of its lifts is of a two-way type its line admits by the type rule, the one of the highest posterior first, inside $`A`$, in conflict with no lift of an earlier join and with a strict pylon solution, and one that fails so leaves the graph. Two lifts of one chain in conflict with each other leave it only in turn: every chain holds at most one of them, so the search branches, each branch without one of them, and takes the cheapest branch first; each branch leaves out one more system, so the search ends. Such a join makes the groups one strongly connected component only with the rides down. No join exists only when not even two-way lifts link the groups inside $`A`$.

---

## Graph edits

All derived quantities (route, class, width, capacity, pylons, core membership) are functions of the geometry alone, so every edit determines them anew. A real slope's mapped difficulty (its alpinfans grade folded into the three classes, novice and easy as blue, intermediate as red, advanced and expert as black; only confirmed downhill pistes of these grades are imported) and a real lift's published capacity and occupancy are taken as given instead, and so is a difficulty or capacity the user sets. A published or set capacity or occupancy holds until an edit changes the lift's geometry or type. An edit makes a line of steep300 $`s`$ steeper when its new steep300 $`s'`$ satisfies $`(s' - s) \cdot 300\ \text{m} / 100 > \varepsilon_z`$: its steepest 300 m window drops by more than the height tolerance $`\varepsilon_z`$ (*Height tolerance*) beyond what it dropped, since two measures of one stretch of terrain differ by less. A mapped or set class $`\kappa`$ holds through every edit of the slope's line while the edited line keeps $`s' \le \text{cap300}_\kappa`$ or is not made steeper, and beyond both the slope takes its class from the terrain (owner rule): an edit thus changes a class only where the terrain of the new line demands it, and a mapped grade whose real line already exceeds its class's cap holds while the edit makes the line no steeper. An edit is refused where it leaves a line beyond the black cap that it made steeper or newly built, so a mapped run beyond the black cap stays as it is under an edit that makes it no steeper (owner rule). A slope without a set difficulty takes its class from the terrain.

**Node move.** A node is an endpoint cluster, and every endpoint in it moves with it:

- each lift ending there is rebuilt by *Lifts: types, catenary, pylons, capacity*;
- each run through it, ending there or passing it, is re-routed by *Sketch → slope routing*, with its previous line resampled to the 6 points of the sketches the router is fitted and its corridor learned on (*Validation*), so the fitted weights and the learned corridor hold for it, and only the moved end replaced. It is routed as the slope's class (*Graph edits*), and as the next steeper class only where that class has no admitted route, so an edit never trades the class for a line that merely follows the previous one more closely.

Nothing else moves: a run or a lift a walk joins to the node keeps its place, since a walk is no part of either (*Walks*). A moved run is therefore exactly as realistic as a drawn one. A run for which no descending route to the new position exists keeps its previous geometry exactly and detaches: its end stays at its old position as a node of its own, ready to be reconnected, for example by a lift. Nothing is interpolated.

**Snapping.** A node moved to within the merge distance $`d_{\text{merge}}`$ of another node is placed exactly on it and merged with it, so the moved objects connect there. Otherwise, moved to within $`d_{\text{merge}}`$ of the centreline of a path it is not on, the nearest such path is split there by an insert (*Chain operations*), and the moved node is placed on the node that insert yields and merged with it. A placed lift station lands the same way: on a node within $`d_{\text{merge}}`$, else on the node the insert into the nearest path within it yields. On every change of the design, every lift station and every slope end lands so on each path whose centreline passes within $`d_{\text{merge}}`$ of it, nearest first, not on the nearest alone (an imported run end stays where it is only where landing would make its run need more push than before by more than $`\varepsilon_z`$, *Glide*, a rise the terrain heights cannot tell from none; no walk joins it to the path then, so the two stay apart), and two slopes that cross share a node there until no crossing is left (a node at one crossing sets the other slope's vertex on it, which can make a touch beside it), so landing a design once more changes nothing and a saved design loads exactly as it was saved.

**The final line.** Wherever an end of a routed run is placed onto a node after routing (a sketch end snapped to a node, a moved node, a merged node), the run is admitted only if its final line passes the router's own admission: drop > 0 and steep300 ≤ cap300 of the class it was routed as, on known terrain. A sketch whose two ends snap to the same node is infeasible, since a run joins two distinct nodes.

**Chain operations.** A path is a chain $`[n_0, \dots, n_N]`$, and every operation keeps the invariant that each segment joins two distinct existing nodes and the chain stays connected:

- **Merge:** the merged nodes become one node at the component-wise median of their positions, and every segment incident to them becomes incident to it; infeasible above a span of the walk distance $`d_{\text{walk}}`$, the longest real walk between two places (LRN reuse); zero-length segments collapse. Every incident segment whose end moves is re-routed exactly as in a node move, and the merge is infeasible when one of them has no descending route to the merged node; a segment whose ends stay keeps its line.
- **Delete:** an interior node fuses its two segments; a clean endpoint of a multi-segment path trims that end; lift stations, shared junctions and sole segments are infeasible.
- **Cut:** removes the segment joining two adjacent nodes, splitting the path into before and after chains.
- **Insert:** projects a point onto the centreline and splits there by a new node; where the projection lies within the merge distance $`d_{\text{merge}}`$ along the centreline of a chain node, it yields that node and the path stays as it is, since a node that close is that node.

---

## Route planning

For a difficulty cap $`\kappa_{\max}`$, slopes harder than the cap are **removed from the graph before searching**, so "shortest, max red" is a true optimum over blue and red slopes, not a filtered result; walks and lifts are never removed.
Each criterion is a lexicographic order of whole-number costs per edge, most important first:

| Criterion | Costs, most important first |
|---|---|
| Fewest lifts | lift rides, a ride down counted as one; rides down; distance skied and walked |
| Shortest slope | rides down; distance skied and walked; total drop $`\sum_e \lvert\Delta z_e\rvert`$ over its slopes |

Distances and drops are counted in whole units of the resolution of the positions (ENG). Riding a lift down comes first in the shortest-slope order, so a route never shortens its way by riding a gondola down where some route skis instead.
Each order is solved exactly with shortest-path searches (W Dijkstra 1959). With costs $`c_1, \dots, c_K`$ and $`n`$ nodes, the $`k`$-th search minimises $`c_k(e)\,n + 1`$ over the edges left; a least path has fewer than $`n`$ edges, so $`D_k(v) = \lfloor \mathrm{dist}_k(v) / n \rfloor`$ is the least total of $`c_k`$ from the start, and exactly the edges with $`D_k(u) + c_k(e) = D_k(v)`$ lie on some least path, so the next cost is minimised over them alone; the fewest edges decide last. Every weight is strictly positive and every total a whole number.
A route never leaves a slope to rejoin it farther down: where two slopes cross or touch, such a detour can save a few metres, and a skier stays on the slope. A route leaves a slope by its last edge on it before an edge off it, and breaks the rule where a later edge of that slope starts at or below the end of that edge. The rule is part of the search, so each route is the least one of its order among the routes that keep it, a shortest path with resource states (W Irnich and Desaulniers 2005): where the least route breaks the rule, the edge it left that slope by is remembered, and the search runs again over pairs of a node and what a route remembers, the remembered edge just ridden and, per slope left by a remembered edge, the highest point it was left at, from which on no edge of that slope may follow. States are taken in increasing order of their costs, and a state is dropped where one taken before at its node remembers no more, since every way on from it is open to the earlier one at no greater cost; the search repeats until the least route breaks the rule by no edge, which ends, as each repetition remembers a new edge. The remembered edges hold for every cap and order of one query, since the rule does not depend on them. Replacing the detour by the slope's own stretch afterwards would not do, since another route that keeps the rule can then be shorter.
A route needs two different nodes; a route from a node to itself is refused. Where no cap has a route, the components name the cause: the two nodes lie in networks that no chain of edges joins either way, only the way back exists, as for an end that lies uphill where no lift goes, or they share a network in which no chain of edges leads from either node to the other.

---

## Names

Every generated slope and lift is named after a real point of the map near it, followed by the neutral noun of its kind, with a place no other generated name holds and never with a number (owner rule); no word of a real lift or run name is ever read into a place.

### Segments

A name is read in Unicode canonical composition (NFC) without its invisible format characters (category Cf, such as the zero-width space), which no reader sees.
A name splits into station segments at a spaced hyphen, en dash or em dash, and a segment that lists places separated by commas splits into one segment per place; a trailing Arabic or Roman number of a segment is its ordinal and no part of it.

### Places

A **real point** is a named terrain point of the map within the terrain window of a resort of the design: a peak, saddle, col, ridge, valley, hut, lake or locality, at its mapped position (a mapped line or outline at its vertex nearest the mean of its vertices), with its name as written; it is a place as it stands, whatever words it holds.
The real points are the only places of a generated slope or lift; every segment of a resort's name, ordinal removed, is a place at the resort's point that names a core area but never a slope or lift.

### Choice and uniqueness

A lift is named from its top station and a slope from its start and its end; the real points are ordered by plain distance from the nearest anchor, nearest first, the chord between the two points on the sphere whose degree of arc is derived from the frame's metres per degree (W equirectangular), and a place holding a digit names nothing.
Each place gives one candidate, the place followed by the neutral noun of the object's kind, the one pattern of a generated name (owner rule): Lift for a lift of any type, which keeps its name through a type change, and Run for a slope, whose name holds no difficulty ("Furgler Lift", "Furgler Run").
The **place parts** of a name are its segments once a trailing type noun and the ordinals are dropped, in lower case; "Plötza Lift" and "Plötza Run" both have the place part plötza.
The name is the first candidate whose place parts are free: none equals a place part of a real name of the design, and none contains or is contained in a place part of any other generated or user-set name; real names share parts among themselves (Furglersee, Furglerblick) and so block only their own part, while two generated names never share one ("Plötza" beside "Plötzaboden").
When every place is taken, the rule gives the object no name.
Unnamed lifts, then unnamed slopes, are named in id order, each against the names the design holds so far.

---

## Validation

### Protocol

- **Validation set:** continuing in the same order as the learning set, the first 20 areas in AT/CH/FR/IT/DE with 15–120 km of piste, ≥ 8 lifts and a bounding box in 4.7–16.9° E and 42.9–48.4° N, sharing no feature id with the learning set or an earlier validation area (CHOICE).
- **Isolation:** no learned or fitted value is fitted on the validation set (*Edge cost*). Every regression threshold below is MEAS on the validation set.
- **Router:** the sketch protocol of *Router accuracy with a forced class*.
- **Capacity:** with the published capacity of every validation lift treated as unpublished, every real lift with a published capacity $`Q`$, counted once however many resorts hold it, is compared with the planner's capacity $`\hat Q`$ by the median $`\lvert \ln(\hat Q / Q) \rvert`$, the shares with $`\lvert \hat Q / Q - 1 \rvert \le 0.25`$ and $`\le 0.5`$, and the bias $`\exp(\mathop{\mathrm{median}} \ln(\hat Q / Q)) - 1`$, over all lifts and per type, beside the baseline $`\hat Q = Q_{p50,\tau}`$ of the same lifts (MEAS).
- **Pylons:** every real validation lift (*Pylon placement*).
- **Half rebuild:** each lift and run is placed at its length-weighted centroid, so its side does not depend on how densely it is mapped. The features on one side of the median lift centroid along the long axis of the lift centroids are kept, and the bounding box of the hidden features is $`A`$. A feature is identified by its kind, base id and geometry, and the kept half holds exactly the kept features and none of the hidden ones. An attempt is an *opportunity* when, before the extension runs, a kept strongly connected component that holds both stations of a lift has a node inside $`A`$ and the hidden half holds a real chairlift, gondola or aerial tram. This is a screen and no feasibility proof: the first condition is necessary, since the extension grows only a network the lasso touches, while the second only shows that real terrain in $`A`$ carries a real system, not that a strict, typical system with its own descent fits inside $`A`$ under the learned rules, so a non-opportunity attempt is not judged infeasible and an opportunity attempt may rightly propose nothing. An attempt that proposes nothing is *empty*: it is counted apart and judged by no gate, since every gate holds vacuously for an empty proposal. The metrics are:
  - *recall*: the share of hidden serious lift tops matched one to one to distinct generated tops within 400 m, by the assignment that matches the most pairs at the least total distance (W Kuhn 1955);
  - *coverage*: the share of hidden run length within 150 m of a generated run, with every run cut into pieces of at most the routing grid step that count with their own length;
  - *precision*: the share of generated run length within 150 m of a hidden run, measured the same way;
  - *usefulness*: the share of opportunity attempts that propose at least one system.
- **Names:** every real lift and run of the validation areas whose map name yields a place is named by the rule from every other place, the places of its own mapped feature left out; the *score* is the share whose chosen place is a place of its real name, beside the *baseline*, the mean chance that a uniformly random place no farther from its anchor than the nearest right place is right, and the same score of one-segment lift names anchored at the bottom station instead of the top. The *precision* of the extraction is the share of real places in a random sample of 300 extracted places of the validation areas and the resort names, labelled by inspection. The *distance* is the distribution of the distance from each new object of the half rebuilds and the connect cases to the place that names it (MEAS).

### Half-rebuild results

| Metric | Definition (MEAS) |
|---|---|
| Attempts | number of half-rebuild attempts, with the opportunity and the empty ones counted apart |
| Usefulness | share of opportunity attempts that propose at least one system |
| SCC gate | number of non-empty attempts whose proposal passes the SCC gate, out of all non-empty attempts |
| Systems per resort | median number of admitted systems per attempt |
| Recall @ 400 m | median recall over the attempts |
| Coverage @ 150 m | median coverage over the attempts |
| Precision @ 150 m | median precision over the attempts |
| Generated mix | the count and share of generated chairlifts, gondolas and aerial trams over all attempts, against the learned mix $`\pi_\tau`$ |

Medians are taken over the validation resorts, empty attempts included.

**Interpretation.** One real layout is one plausible answer among many, so exact reproduction is not the goal.
What matters is:

1. The connectivity gate is never violated.
2. Every generated lift has a strict pylon solution, values inside the extreme range of its type and the carrier capacity of its type.
3. Generated runs fall where real runs exist (precision).
4. Where the inputs pass the opportunity screen, it usually proposes something (usefulness); since the screen proves no feasibility, the bar is a share below one.

**Failure modes:** hidden halves that lie low produce little, since their small drops rank their candidate stations low; on steep flanks a run that cannot keep within the 300 m cap of its class is rejected by the steep300 gate.

**Connecting resorts.** Each must-join pair names one top station in each of two resorts: Piz Val Grondabahn in Ischgl and Champatsch I in Scuol, Gampbergbahn in Ski Arlberg and Alblittkopfbahn in Kappl, and Furglerblick in See and Pezidbahn in Serfaus Fiss Ladis. The network is that of both whole resorts, the lasso is the axis-aligned box around the two named top stations padded by 0.02°, 0.01° and 0.02° respectively (CHOICE), and the connect on that lasso adds every element it proposes. The pair is *joined* when afterwards both top stations lie in one strongly connected component of the graph without downhill lift rides, so a skier gets from either top to the other by skiing, walking and riding up alone. Each pair is also connected on 6 lassos (CHOICE) whose four sides each shift by a uniform share of up to a tenth of its padding (CHOICE), drawn from the seeds 0 to 5, since a lasso a user draws lies anywhere around the stations. The metric is the share of joined pairs over every lasso.

### Regression thresholds

These thresholds are the minimum bar every re-learning and model change must keep:

| Model | Threshold |
|---|---|
| Learning | every learned table and every learned or derived calibration value, regenerated from the learning set under the published fitted values, within ±5 % of the published value (class boundaries within ±1 point), every text equal; the fitted values themselves are reproduced by repeating the deterministic fit, not by this regeneration |
| Router | ≥ 99 % routed; median distance to the real run ≤ 30 m; 100 % of returned runs within their class cap300; automatic difficulty within one class of the mapped label ≥ 85 % |
| Lifts | every real validation lift of $`3\,s_{\min}`$ or more strictly feasible; clearance and span per type; catenary mid-span sag below the chord equal to $`f = \text{sag}\cdot L`$ on level and inclined spans; the reversible-tram capacity formula |
| Connectivity | SCC gate cases; no walk ever rises beyond its rule and no chain of walks over steeper ground climbs more than $`\varepsilon_z`$ |
| Automatic extension | usefulness ≥ 0.85: at least 85 % of the opportunity half-rebuild attempts propose a system, empty attempts counted apart; SCC gate in every non-empty attempt, never violated; every generated element strictly inside $`A`$; every generated lift strict, inside the extreme range of its type and at the carrier capacity of its type, with capacity never a gate; generated type mix within the room $`m_\tau(n) = \min\{k : P(X_\tau \le k) \ge 0.99\}`$ of the learned shares (*Build loop*) over the generated lifts whose line both a chairlift and a gondola may serve, the only lines the mix chooses a type for, measured and reported and never a bar, as the mix ranks and never rejects |
| Capacity | with every published capacity hidden: median $`\lvert \ln(\hat Q / Q) \rvert \le 0.16`$, at least 65 % within ±25 % and 88 % within ±50 %, $`\lvert\text{bias}\rvert \le 8`$ %; per type median $`\lvert \ln \rvert`$ ≤ 0.13 for chairlifts and ≤ 0.14 for gondolas; surface lifts take their type's learned median, so they are bounded only by the type-median baseline below; aerial trams and funiculars reported, not gated, since their validation lifts are too few for a median to be stable; every gated median at most that of the type-median baseline of the same run, the type median rounded as every derived capacity is |
| Names | every generated object of the half rebuilds and the connect cases is named after a real point followed by the noun of its kind, and holds no digit and no place part that equals a real name's or contains or lies inside another generated name's |
| Connecting resorts | for each of the three must-join pairs of the validation of connecting resorts, the connect lasso around its two top stations and each of its jittered lassos joins them into one network a skier crosses both ways without riding a lift down, every time, and at the red cap, the two top stations in one strongly connected component over the lifts ridden up, the walks and the slopes of class blue or red; no two runs it proposes lie side by side as one piste, and no run it proposes lies so beside a run of the design (*One piste per run*), 0 such pairs |

---

## Protocol register

These values fix only the experiment, which data the planning values are learned and validated on and how validation measures them; no planning value is listed here, and every planning value is learned (LRN), derived (ENG, W) or measured (MEAS) as tagged where it is defined, and each protocol value is stated where it is used. The one exception is the terrain resolution, which fixes how finely the terrain is sampled rather than what is planned (*Local metric frame*).

| Area | Protocol values (CHOICE) |
|---|---|
| Terrain resolution | two samples per DEM post spacing: the step floor $`h_0`$ and the step ceiling $`h_1`$ between which the routing step is chosen, the resample of real runs and lift profiles at $`h_1`$ and the difference step $`h_1 / 2`$ (*Local metric frame*) |
| Learning and validation protocol | the learning set (*Learning from real resorts*); the validation set, the half split and the match radii of the half rebuilds and the connect lassos (*Validation*); the router validation runs and their sketches (*Router accuracy with a forced class*); the coordinate search, its run samples and the resolution study (*Edge cost*) |

---

## References

**Norms and grading**

- Medek, M., *Ski Resort Designer*: belt model, side slope, edge cut and fill, minimum and maximum belt widths per difficulty: https://github.com/MichaelMedek/ski-resort-designer
- FIS, *International Competition Rules, Book IV, Joint Regulations for Alpine Skiing* (2022), rules 702.3, 802.2, 902.1 and 1002.1, course widths: https://assets.fis-ski.com/f/252177/7e44d6152b/icr_nov2022_1.pdf
- SKUS RABU 2025 (Richtlinien Schneesportanlagen) §14, §18, §20–24: https://www.skus.ch/de/recht-2.html
- ÖNORM S 4611 classification excerpt, Tirol Pistengütesiegel report: https://www.tirol.gv.at/fileadmin/themen/sport/berg-und-ski/downloads_berg_und_ski/guetesiegel/Pistenguetesiegel_Bericht.pdf
- DIN 32912 / ÖNORM S 4610: https://de.wikipedia.org/wiki/Skipiste
- Alpine Convention, Tourism Protocol (2005), Art. 12 and 14: *Official Journal of the European Union* L 337, 43–48: https://www.alpconv.org/fileadmin/user_upload/Convention/EN/Protocol_Tourism_EN.pdf
- *Piste*: https://en.wikipedia.org/wiki/Piste

**Ropeways and lifts**

- Wikipedia: *Schlepplift* https://de.wikipedia.org/wiki/Schlepplift, *Sesselbahn* https://de.wikipedia.org/wiki/Sesselbahn, *Pendelbahn* https://de.wikipedia.org/wiki/Pendelbahn
- EN 12929-1:2015+A1:2022 (title and scope only; not freely published, so none of its clearances is used)
- OpenStreetMap, *piste:type=connection*: https://wiki.openstreetmap.org/wiki/Tag:piste:type%3Dconnection
- OpenStreetMap, *Piste Maps* (piste:type, direction of downhill ways): https://wiki.openstreetmap.org/wiki/Piste_Maps

**Terrain**

- EuroGeographics, *EuroDEM*: https://eurogeographics.org/maps-for-europe/

**Skiing physics**

- Wolfsperger, F., Meyer, F., Gilgien, M. (2021). The snow-friction of freestyle skis and snowboards predicted from snow physical quantities. *Frontiers in Mechanical Engineering* 7:728722. doi:10.3389/fmech.2021.728722
- Shealy, J. E., Ettlinger, C. F., Johnson, R. J. (2005). How fast do winter sports participants travel on alpine slopes? *Journal of ASTM International* 2(7). doi:10.1520/JAI12092

**Mathematics**

- Catenary: https://en.wikipedia.org/wiki/Catenary
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. doi:10.1007/BF01386390
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. doi:10.1137/0201010
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly* 2(1–2), 83–97. doi:10.1002/nav.3800020109
- Bentley, J. L., Yao, A. C. (1976). An almost optimal algorithm for unbounded searching. *Information Processing Letters* 5(3), 82–87. doi:10.1016/0020-0190(76)90071-5
- Lawler, E. L. (1972). A procedure for computing the K best solutions to discrete optimization problems and its application to the shortest path problem. *Management Science* 18(7), 401–405. doi:10.1287/mnsc.18.7.401
- Irnich, S., Desaulniers, G. (2005). Shortest path problems with resource constraints. In *Column Generation*, Springer, 33–65. doi:10.1007/0-387-25486-2_2
- Penalty method: https://en.wikipedia.org/wiki/Penalty_method
- Chaikin, G. M. (1974). An algorithm for high-speed curve generation. doi:10.1016/0146-664X(74)90028-8
- Douglas, D. H. (1994). Least-cost path in GIS using an accumulated cost surface and slopelines. *Cartographica* 31(3). doi:10.3138/D327-0323-2JUT-016M
- Tobler, W. (1993). *Three presentations on geographical analysis and modeling*, NCGIA Technical Report 93-1; Tobler's hiking function: https://en.wikipedia.org/wiki/Tobler%27s_hiking_function
- Alberti, G. (2019). *movecost*. doi:10.1016/j.softx.2019.100331
- Zevenbergen, L. W. & Thorne, C. R. (1987). Quantitative analysis of land surface topography. doi:10.1002/esp.3290120107
- Horn, B. K. P. (1981). Hill shading and the reflectance map. doi:10.1109/PROC.1981.11918
- Mitterwallner, V., Steinbauer, M., Mathes, G., Walentowitz, A. (2024). Global reduction of snow cover in ski areas under climate change. *PLOS ONE* 19(3). doi:10.1371/journal.pone.0299735
- Scott, D. W. (1992). *Multivariate Density Estimation: Theory, Practice, and Visualization*. Wiley, New York.
