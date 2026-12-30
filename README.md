# Ski Resort Designer v2

Plan your dream ski resort on real Alpine terrain, then ski it as a guest, all in your browser.

![Ischgl extended into the Fimbatal by 🪄 Extend](documentation/images/extend-fimbatal.jpg)

*🗺️ **Plan:** Ischgl extended over the Fimbatal by 🪄 Extend, every new lift with its own slopes back down.*

![Skiing down to the Seebenalp lakes in Flumserberg](documentation/images/ski-hero.jpg)

*🏂 **Ski:** a guest on the Seebenpiste in Flumserberg, above the Seebenalp lakes and the Seeben chairlift.*

**Open the app:** **https://michaelmedek.github.io/ski-resort-designer-v2/**; no install, no account.

## 🗺️ The planner

Load any number of real Alpine resorts onto a 3D terrain map and build on them: the planner routes every slope, measures its difficulty and width from the terrain, and lays out every lift's pylons, cable and capacity.

- 🔍 **Load real resorts:** search a resort and choose it; its lifts, slopes and terrain load. Click an edge of the loaded terrain to load more.
- ⛷️ **Sketch a slope:** click points along the line you want to ski and double-click the last; the planner routes a realistic run near your clicks.
- 🎿 💺 🚡 🚟 🚠 **Place a lift:** choose a type and click its two stations.
- 🤝 **Connect resorts** or 🪄 **extend one:** click a lasso around the terrain and browse the proposals one at a time with ◀ ▶, then ✅ Accept or 🗑️ Discard each; every proposed lift has its own slope back down.
- 🔗 **Edit everything:** drag nodes, merge and cut them, and set names, difficulties, capacities, a chair's seats, a surface lift's persons per bar and whether a lift rides down with ✏️ Edit.
- 🧭 **Plan routes** between two nodes by the hardest difficulty you want to ski, and ↩️ undo any step.
- 💾 **Save** your design as a file; the browser also keeps it across reloads, and nothing is stored online.

Each example below is one lasso on real resorts, every proposal accepted.

| | |
|---|---|
| ![Flumserberg extended onto the Spitzmeilen plateau](documentation/images/extend-flumserberg.jpg) | ![Ischgl and Scuol joined](documentation/images/connect-ischgl-scuol.jpg) |
| **🪄 Flumserberg** extended over the Spitzmeilen plateau. | **🤝 Ischgl and Scuol** joined by gondolas with their own runs. |
| ![Ski Arlberg and Kappl joined](documentation/images/connect-arlberg-kappl.jpg) | ![See and Serfaus Fiss Ladis joined](documentation/images/connect-see-serfaus.jpg) |
| **🤝 Ski Arlberg and Kappl** joined over the Rossfallscharte saddle. | **🤝 See and Serfaus Fiss Ladis** joined below the Furgler. |
| ![The Zugspitze and Ehrwald joined](documentation/images/connect-zugspitze-ehrwald.jpg) | |
| **🤝 The Zugspitze and Ehrwald**, where rock walls leave no slope, joined by lifts skiers also ride down. | |

Every other join is by blue and red slopes skiers cross both ways.

## 🏂 The ski simulator

Click **🏂 Ski** and a node, and the map turns into a snow scene of your design: groomed pistes with edge poles and signposts at every fork whose choice matters, every lift with its stations, towers and moving chairs, cabins and T-bars, and the forests, rocks and lakes of the real landscape.
Ski anywhere on the loaded terrain, board any lift near its station, ride it up or down, and fly over the map to look at your resort from above.

| Control | Keyboard | Touch screen |
|---|---|---|
| Turn left or right | **A** **D** or **←** **→** | **◀** **▶** |
| Push off, or hold to tuck | **W** or **↑** | **▲** |
| Brake to a stop | **S** or **↓** | **▼** |
| Board a lift near its station | **1** to **9** | its button |
| Look around and zoom | drag and wheel | drag and pinch |
| Fly and land | the **space bar** twice, or the **Fly** switch | the **Fly** switch in the 🏂 Ski card |
| Simulation speed, ×0 pausing | **−** and **+** | the speed slider |

| | |
|---|---|
| ![Riding the Seeben chairlift](documentation/images/ski-chairlift.jpg) | ![Flying over the Seebenalp](documentation/images/ski-flying.jpg) |
| **💺 Riding a chairlift**, the panel counting down to the top station. | **🦅 Flying** over the forest and the chairlift's line, holding the skis. |
| ![Boarding at the Seeben bottom station](documentation/images/ski-boarding.jpg) | ![Skiing the Fimbatal extension](documentation/images/ski-fimbatal.jpg) |
| **🔢 Boarding by choice:** every lift to board nearby, closest first. | **⛷️ Skiing your own design:** the Fimbatal extension from the top of a new lift. |

The [User Guide](documentation/DETAILS_UI.md) explains every screen, tool and control, and [Algorithms](documentation/ALGORITHM.md) the mathematics behind them.

## Data

- **Lifts and slopes:** [alpinfans](https://explorer.alpinfans.com) only, republished per ski area as the Hugging Face dataset [`MichaelMedek/alpinfans_ski_areas`](https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas) with each area's [OpenStreetMap](https://www.openstreetmap.org/copyright) place names, which name generated slopes and lifts, and its forests and lakes, which only 🏂 Ski draws, all from the [Geofabrik](https://download.geofabrik.de) extracts. A funicular, such as the Pitztal Glacier's Gletscherexpress, is imported as an aerial tram, a known limitation; a piste alpinfans maps twice loads once, as the longer piste.
- **Terrain:** [EuroDEM](https://www.mapsforeurope.org/datasets/euro-dem) © EuroGeographics, hosted as [`MichaelMedek/alps_eurodem`](https://huggingface.co/datasets/MichaelMedek/alps_eurodem), the only terrain source.
- **Base map:** [OpenTopoMap](https://opentopomap.org/about) (CC-BY-SA) tiles, draped over the loaded terrain only.

**Attribution:** alpinfans builds on [OpenSkiMap](https://openskimap.org), built from OpenStreetMap contributors, and the place names and landscape come from OpenStreetMap directly; all under the [ODbL](https://opendatacommons.org/licenses/odbl/).

Version 2 keeps the workflow and engineering rules of [ski-resort-designer](https://github.com/MichaelMedek/ski-resort-designer) (*Alpin Architect*).

## For developers

The app is static files with no build step: MapLibre GL and deck.gl draw the map and the ski scene, and the Python planner `skicore` (numpy + scipy) runs in the browser through Pyodide in a Web Worker.
Read [CLAUDE.md](CLAUDE.md) before contributing.

```text
src/skicore/    planner package (same code in CPython and in the browser)
docs/           static app, served by GitHub Pages from main /docs
documentation/  user guide and algorithm theory
scripts/        laptop-only data build, learning and backtest tools
tests/          pytest + node --test + Playwright
rules.json      learned and theory-derived parameters
```

Every command runs from the repo root.

**1. Install once.** Python with uv, Node with Chrome for Playwright, the lint hook, and the data the app and tests read: the dataset snapshot in `data/hf` and the cached EuroDEM, one large file.

```bash
uv sync --extra dev --extra data && source .venv/bin/activate
(cd tests/web && npm ci && npx playwright install chrome) && pre-commit install
python -c "from huggingface_hub import snapshot_download; snapshot_download('MichaelMedek/alpinfans_ski_areas', repo_type='dataset', local_dir='data/hf')"
python -c "from skicore.terrain_file import ensure_cached; ensure_cached()"
```

**2. Run the app.** The preview serves `docs/` in Chrome on the local data build until you close the window; it runs the vendored wheel, so vendor the planner after a change to `src/skicore/` or `rules.json`.

```bash
python scripts/vendor_runtime.py         # runtime, skicore wheel and rules.json into docs
npm run preview                          # the app on the local data build
```

**3. Run the tests.** GitHub runs pre-commit, the JS unit tests and pytest; Playwright runs on the laptop, where a GPU renders the map.

```bash
pre-commit run --all-files               # the single lint gate
pytest                                   # the suite without the slow cases
pytest -m slow                           # backtest regression and real-resort network cases
(cd tests/web && npm test)               # web unit tests
(cd tests/web && npm run e2e)            # Playwright on local fixtures; LIVE=1 adds the live-network smoke test
(cd tests/web && node screenshots.mjs)   # retakes the documentation images, the ski views too
```

**4. Build and upload the data by hand, when needed.** The build prints the `curl` command of every OpenStreetMap extract missing from `data/src/osm`.

```bash
python scripts/build_data.py             # alpinfans PMTiles + OSM extracts → data/hf
python scripts/build_data.py --upload    # publish data/hf to Hugging Face (needs `hf auth login`)
(cd scripts && python learn.py)          # learn rules.json
(cd scripts && python backtest.py)       # held-out validation and regression thresholds
(cd scripts && python make_fixtures.py)  # the committed test fixtures
python scripts/vendor_runtime.py         # vendor again
```

## License

[MIT](LICENSE) for the code; data keeps its own licences (ODbL for lift, slope and place data, EuroDEM terms for terrain, CC-BY-SA for OpenTopoMap).
