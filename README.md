# Ski Resort Designer v2

Design your dream ski resort on real Alpine terrain, right in your browser.
Pick a real resort, sketch a slope with a few clicks, drop in a lift, or let the planner extend the resort into new terrain for you.

![Ischgl extended into the Fimbatal by 🪄 Extend](documentation/images/extend-fimbatal.jpg)

*Ischgl/Samnaun – Silvretta Arena extended by 🪄 Extend over the whole Fimbatal, from the Gampenalp to the Fuorcla Tasna: 14 lifts (10 chairlifts, 4 gondolas) and 36 slopes.*

## Open the app

No install, no account: open **https://michaelmedek.github.io/ski-resort-designer-v2/** in a desktop browser (Chrome, Edge, Firefox or Safari).

## What it can do

Each example is one lasso drawn in the app on real resorts and real terrain; the planner proposes the lifts and slopes, and accepting them gives the design shown.

| | |
|---|---|
| ![Flumserberg extended onto the Spitzmeilen plateau](documentation/images/extend-flumserberg.jpg) | ![Ischgl and Scuol joined](documentation/images/connect-ischgl-scuol.jpg) |
| **🪄 Flumserberg onto the Spitzmeilen plateau:** from the Leist and the Maschgenkamm, 9 lifts (5 chairlifts, 4 gondolas) and 20 slopes. | **🤝 Ischgl to Scuol:** Ischgl/Samnaun – Silvretta Arena and Scuol Motta Naluns joined by 4 gondolas and 4 slopes, skiable both ways. |
| ![Ski Arlberg and Kappl joined](documentation/images/connect-arlberg-kappl.jpg) | ![See and Serfaus Fiss Ladis joined](documentation/images/connect-see-serfaus.jpg) |
| **🤝 Ski Arlberg to Kappl:** joined by 2 chairlifts, 1 gondola and 3 slopes, skiable both ways. | **🤝 See to Serfaus Fiss Ladis:** joined by 2 gondolas and 7 slopes, skiable both ways. |
| ![The Zugspitze and Ehrwald joined](documentation/images/connect-zugspitze-ehrwald.jpg) | |
| **🤝 Zugspitze to Ehrwald:** rock walls leave no slope from the Zugspitzplatt down to Ehrwald, so 🤝 Connect joins them by 2 gondolas and 1 aerial tram that skiers ride down as well as up, with no slope. | |

## What you can do

| | |
|---|---|
| 🏔️ **Start from a real resort** | Search any resort in the Alps and load as many as you like. Exactly the lifts and slopes alpinfans assigns to each resort load onto a 3D terrain map; click an edge of the terrain to load the next stretch beyond it. |
| 📊 **See each resort's figures** | The resort summary shows one connected resort at a time, picked from a list of every connected resort and its unconnected share, with its slopes, lifts and the unconnected objects nearest it. |
| ⛷️ **Sketch a slope** | Click two or more points along the line you like. The planner routes a realistic run near your sketch, then works out its difficulty and width from the terrain. You set a different difficulty afterwards with ✏️ Edit if you like. |
| 🚡 **Build a lift** | Choose a lift type and click the two stations. Pylons, the hanging cable (a straight track for a funicular) and the capacity are computed for you. |
| 🤝 **Connect resorts** | Draw a lasso over two or more resorts. The planner proposes as few lifts as it finds inside the lasso, each with its own slope back down, plus the slopes that save a lift, joining them so you ski between them both ways; only where no such lift fits, a gondola or aerial tram you also ride down joins them. |
| 🪄 **Extend the resort** | Draw a lasso around new terrain. The planner proposes slopes and the lifts that serve them, strictly inside your lasso; every lift leads somewhere, every station stands where real stations stand and reaches the slopes beside it, and every proposal keeps the resort fully connected. |
| 🔗 **Edit everything** | Drag a station and every lift and slope attached to it follows and re-routes. Merge or delete nodes, cut a connection or add a node on a slope. Undo anything. |
| 🧭 **Plan a route** | Pick two nodes and see the route between them with the fewest lifts or the shortest skiing, for each difficulty level. |
| 💾 **Keep your work** | Save your design as a file on your computer and load it again any time; nothing is stored online and there is no autosave. |

## Get started in one minute

1. Type a resort name, for example *Ischgl*, into 🔍 and press **Enter**.
2. Click **⛷️ Slope**, then click two or more points along the line you want. Double-click the last point.
3. Click **💺 Chairlift**, click near the bottom of your new slope, then near its top.
4. Click any slope or lift to see its statistics, profile and warnings in the right panel.

## Documentation

| Document | For | Contents |
|---|---|---|
| [User Guide](documentation/DETAILS_UI.md) | Everyone | Every screen, button and workflow, with screenshots |
| [Algorithms](documentation/ALGORITHM.md) | The curious, contributors | The mathematics: terrain, slope routing, difficulty, lifts and pylons, connectivity, capacity, auto-extension, and how it was validated |

## Where the data comes from

- **Lifts and slopes:** [alpinfans](https://explorer.alpinfans.com) is the one and only source. Its lift and slope geometry, names and lift attributes (type, capacity, occupancy) are extracted per ski area and republished on Hugging Face as [`MichaelMedek/alpinfans_ski_areas`](https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas) under the ODbL licence of the original data, rebuilt by hand whenever the owner refreshes the data. No other lift or slope source is used.
- **Place names:** the named peaks, saddles, cols, ridges, valleys, huts, lakes and localities of [OpenStreetMap](https://www.openstreetmap.org/copyright), extracted at build time from the [Geofabrik](https://download.geofabrik.de) extracts of the Alpine countries and their neighbouring regions, ship in the same dataset next to each area's slopes and lifts: every area file holds its place layer, each named point within the area's bounding box plus 0.05° with its kind and its EuroDEM elevation, so the dataset is the alpinfans data plus the extracted OSM place names; generated slopes and lifts are named after them, and the app never asks any other service.
- **Terrain:** [EuroDEM](https://www.mapsforeurope.org/datasets/euro-dem) © EuroGeographics (about 60 m resolution), cropped to the Alps and hosted on Hugging Face as [`MichaelMedek/alps_eurodem`](https://huggingface.co/datasets/MichaelMedek/alps_eurodem). It is the one and only terrain source.
- **Base map:** [OpenTopoMap](https://opentopomap.org/about) (CC-BY-SA) tiles, draped over the loaded terrain only.

**Attribution:** the alpinfans data is built from [OpenSkiMap](https://openskimap.org), which in turn is built from [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, and the place layer comes from OpenStreetMap directly; both are licensed under the [ODbL](https://opendatacommons.org/licenses/odbl/).

## Predecessor

[ski-resort-designer](https://github.com/MichaelMedek/ski-resort-designer) (*Alpin Architect*) is the original Streamlit and desktop app; version 2 keeps its workflow and engineering rules and adds a static 3D map, real resorts, sketch-to-slope routing with automatic difficulty, lift capacity and automatic resort extension.

---

## For developers

The app is plain static files with no build step: MapLibre GL and deck.gl draw the map, and the Python planner `skicore` (numpy + scipy) runs in the browser through Pyodide in a Web Worker.

```text
src/skicore/    planner package (same code in CPython and in the browser)
docs/           static app, served by GitHub Pages from main /docs
documentation/  user guide and algorithm theory
scripts/        laptop-only data build, learning and backtest tools
tests/          pytest + node --test + Playwright
rules.json      learned and theory-derived parameters
```

Set up, test and run locally with uv (Python 3.14, the version the vendored Pyodide ships, and Node 26); every push and pull request runs pre-commit, the JS unit tests and pytest in the test workflow on GitHub, where pytest runs sharded in CI; Playwright runs on the laptop, where a GPU renders the map:

```bash
uv sync --extra dev --extra data && source .venv/bin/activate   # the locked dependencies of uv.lock, as the test workflow installs them
(cd tests/web && npm ci) && pre-commit install
pre-commit run --all-files               # the single lint gate: ruff (all rules), strict mypy, eslint, strict tsc --checkJs, prettier, file checks
pytest                                   # planner, contracts, the worker protocol and the three must-join connections, on every core; needs the cached DEM and data/hf, and names their download if missing
pytest -m slow                           # the backtest regression, every learning and validation domain loading, and the named real-resort network cases
cd tests/web && npx playwright install chrome
npm test                                 # web modules, the TIFF-LZW decoder against geotiff.js, and the route-pool scheduling
npm run e2e                              # Playwright with real mouse input; HF, DEM and tiles served from local files
LIVE=1 npm run e2e                       # plus the live-network smoke test against Hugging Face
npm run preview                          # opens the app in Chrome with the local data build before it is published
node screenshots.mjs                     # retakes the images of the README and the user guide from the local data build
cd ../.. && python3 -m http.server 8000 --directory docs  # the static app as GitHub Pages serves it
```

Rebuild the data on your own machine (nothing runs on a schedule). The place layer reads the 18 Geofabrik extracts the build lists, 7.3 GB, from `data/src/osm`; a build that misses one stops and prints the `curl` command of every extract and its polygon, for example `curl -L -o data/src/osm/austria-latest.osm.pbf https://download.geofabrik.de/europe/austria-latest.osm.pbf` and `curl -L -o data/src/osm/austria.poly https://download.geofabrik.de/europe/austria.poly`.

```bash
python scripts/build_data.py             # alpinfans PMTiles + OSM extracts → data/hf, with the quality figures
python scripts/build_data.py --upload    # publish data/hf to the Hugging Face dataset (needs `hf auth login`)
cd scripts && python learn.py  # learn rules.json from the learning resorts
python backtest.py                       # held-out validation report and regression thresholds
python make_fixtures.py                  # the small committed test fixtures
cd .. && python scripts/vendor_runtime.py  # pinned runtime and skicore wheel into docs/vendor, rules.json into docs
```

Read [CLAUDE.md](CLAUDE.md) before contributing.

## License

[MIT](LICENSE) for the code. Data keeps its own licences (ODbL for the lift and slope data, EuroDEM terms for terrain, CC-BY-SA for OpenTopoMap).
