# Ski Resort Designer v2

Design your dream ski resort on real Alpine terrain, right in your browser: load real resorts, sketch slopes, place lifts, and let the planner join resorts or extend them into new terrain.

![Ischgl extended into the Fimbatal by 🪄 Extend](documentation/images/extend-fimbatal.jpg)

*Ischgl extended over the Fimbatal by 🪄 Extend, each lift with its own slope back down.*

**Open the app:** **https://michaelmedek.github.io/ski-resort-designer-v2/** in a desktop browser, with no install and no account.

## What it can do

Each example is one lasso drawn in the app on real resorts and terrain, with every proposal accepted.

| | |
|---|---|
| ![Flumserberg extended onto the Spitzmeilen plateau](documentation/images/extend-flumserberg.jpg) | ![Ischgl and Scuol joined](documentation/images/connect-ischgl-scuol.jpg) |
| **🪄 Flumserberg** extended over the Spitzmeilen plateau. | **🤝 Ischgl and Scuol** joined by gondolas with their own runs. |
| ![Ski Arlberg and Kappl joined](documentation/images/connect-arlberg-kappl.jpg) | ![See and Serfaus Fiss Ladis joined](documentation/images/connect-see-serfaus.jpg) |
| **🤝 Ski Arlberg and Kappl** joined over the Rossfallscharte saddle. | **🤝 See and Serfaus Fiss Ladis** joined below the Furgler. |
| ![The Zugspitze and Ehrwald joined](documentation/images/connect-zugspitze-ehrwald.jpg) | |
| **🤝 The Zugspitze and Ehrwald**, where rock walls leave no slope, joined by lifts skiers also ride down. | |

Every other connection joins by blue and red slopes that skiers cross both ways.

- 🏔️ **Start from real resorts:** load as many Alpine resorts as you like onto a 3D terrain map, and click an edge of the terrain to load more.
- ⛷️ **Sketch a slope:** the planner routes a realistic run near your clicks and works out its difficulty and width from the terrain.
- 🚡 **Build a lift:** pick a type and click two stations; pylons, cable and capacity are computed.
- 🤝 **Connect resorts** and 🪄 **extend a resort** inside a lasso, every lift with its own slope back down.
- 🔗 **Edit everything**, 🧭 **plan routes** by difficulty, 🏂 **ski** your design as a guest, and 💾 **save** it as a file; the browser keeps your current design across reloads, and nothing is stored online.

The [User Guide](documentation/DETAILS_UI.md) explains every screen and tool, and [Algorithms](documentation/ALGORITHM.md) the mathematics behind them.

## Data

- **Lifts and slopes:** [alpinfans](https://explorer.alpinfans.com) only, republished per ski area as the Hugging Face dataset [`MichaelMedek/alpinfans_ski_areas`](https://huggingface.co/datasets/MichaelMedek/alpinfans_ski_areas) with each area's [OpenStreetMap](https://www.openstreetmap.org/copyright) place names, which name generated slopes and lifts, and its landscape, both extracted from the [Geofabrik](https://download.geofabrik.de) extracts; 🏂 Ski draws its forests and lakes, the trees clear of every lift's lane, while the map leaves forests, lakes and roads to its base map. A funicular, such as the Pitztal Glacier's Gletscherexpress, is imported as an aerial tram, a known limitation. A piste alpinfans maps twice, lying along its whole length within the merge distance of a longer piste, is imported once, as the longer piste; the dataset keeps every feature as alpinfans lists it.
- **Terrain:** [EuroDEM](https://www.mapsforeurope.org/datasets/euro-dem) © EuroGeographics, hosted as [`MichaelMedek/alps_eurodem`](https://huggingface.co/datasets/MichaelMedek/alps_eurodem), the only terrain source.
- **Base map:** [OpenTopoMap](https://opentopomap.org/about) (CC-BY-SA) tiles, draped over the loaded terrain only.

**Attribution:** the alpinfans data is built from [OpenSkiMap](https://openskimap.org), which is built from OpenStreetMap contributors, and the place layer and the landscape come from OpenStreetMap directly; all are licensed under the [ODbL](https://opendatacommons.org/licenses/odbl/).

The predecessor is [ski-resort-designer](https://github.com/MichaelMedek/ski-resort-designer) (*Alpin Architect*), whose workflow and engineering rules version 2 keeps.

## For developers

The app is static files with no build step: MapLibre GL and deck.gl draw the map, and the Python planner `skicore` (numpy + scipy) runs in the browser through Pyodide in a Web Worker.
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

**1. Install once.** Python with uv, the Node toolchain with Chrome for Playwright, the lint hook, and the two data files the app and the tests read: the dataset snapshot in `data/hf` and the cached EuroDEM, one large file.

```bash
uv sync --extra dev --extra data && source .venv/bin/activate
(cd tests/web && npm ci && npx playwright install chrome) && pre-commit install
python -c "from huggingface_hub import snapshot_download; snapshot_download('MichaelMedek/alpinfans_ski_areas', repo_type='dataset', local_dir='data/hf')"
python -c "from skicore.terrain_file import ensure_cached; ensure_cached()"
```

**2. Run the app.** The preview serves `docs/` and opens Chrome on the local data build; close the window to stop it. The app runs the vendored wheel, so vendor the planner first after a change to `src/skicore/` or `rules.json`.

```bash
python scripts/vendor_runtime.py         # runtime, skicore wheel and rules.json into docs
npm run preview                          # the app on the local data build
```

**3. Run the tests.** The GitHub test workflow runs pre-commit, the JS unit tests and pytest; Playwright runs on the laptop, where a GPU renders the map.

```bash
pre-commit run --all-files               # the single lint gate
pytest                                   # the suite without the slow cases
pytest -m slow                           # backtest regression and real-resort network cases
(cd tests/web && npm test)               # web unit tests
(cd tests/web && npm run e2e)            # Playwright on local fixtures; LIVE=1 adds the live-network smoke test
(cd tests/web && node screenshots.mjs)   # retakes the documentation images
```

**4. Build and upload the data, when needed.** Data is rebuilt by hand on your own machine; the build prints the `curl` command of every OpenStreetMap extract missing from `data/src/osm`.

```bash
python scripts/build_data.py             # alpinfans PMTiles + OSM extracts → data/hf
python scripts/build_data.py --upload    # publish data/hf to Hugging Face (needs `hf auth login`)
(cd scripts && python learn.py)          # learn rules.json
(cd scripts && python backtest.py)       # held-out validation and regression thresholds
(cd scripts && python make_fixtures.py)  # the committed test fixtures
python scripts/vendor_runtime.py         # runtime, skicore wheel and rules.json into docs
```

## License

[MIT](LICENSE) for the code; data keeps its own licences (ODbL for lift, slope and place data, EuroDEM terms for terrain, CC-BY-SA for OpenTopoMap).
