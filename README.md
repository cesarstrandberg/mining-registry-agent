# mining-registry-agent

Finding small-scale gold mines in the Amazon from satellite embeddings, and checking them
against the official mining registries to see which ones have no permit.

The project has two parts:

1. **A mine classifier** trained on [Earth Index](https://www.earthgenome.org/) satellite
   embeddings (Sentinel-2, one 384-number vector per ~320 × 320 m cell), improved through
   rounds of blind hand review and active learning.
2. **A registry agent**: a Claude Code subagent that finds a country's official
   mining-concession registry, works out how its fields map to a common schema, and fetches
   it with plain Python tools. So far it covers Peru and Colombia.

Study area: Madre de Dios, Peru, one of the worst-hit regions for illegal gold mining.

## Key findings

| | |
|---|---|
| Mines seen from space that lie **outside** any registered concession | **86 %** |
| Precision when the model is trained directly on registry polygons | **15 %** |
| Precision of new finds, round 1 of hand review | **60 %** |
| Precision after 4 review rounds (active learning, hand labels weighted ×30) | **76 %** (95 % CI 61–86 %) |
| Control cells the model rejected that turned out to be mines | **0 of 30** |
| New mine cells the model found that Earth Index search missed | **975** (~740 real, 620 outside the registry) |

What this means:

- **The registry shows where mining is allowed, not where it happens.** That makes it a
  poor training label but a useful reference: a mine outside every concession is most
  likely illegal.
- **Labels are the hard part.** The model agreed with Earth Index's own hits 92–93 % of
  the time, but that only shows agreement. Blind hand review on cells Earth Index missed
  gave the honest number, and how strictly "mine" was defined moved it more than any change
  to the model did.
- **A simple model won.** Logistic regression beat random forest and k-NN with this few
  labels (`08_compare_models.py`).

## How it works

```
 Government registry ──► 01 fetch ──┐
                                     ├─► 02 compare ──► 03 train ──► 04 map
 Earth Index embeddings + labels ────┘                     │
                                                           ▼
                        05 sample ──► 06 review page ──► 07 evaluate + retrain ──┐
                            ▲                                                    │
                            └────────────────── next round ─────────────────────┘
```

| Step | Script | What it does |
|---|---|---|
| 1 | `01_fetch_registry.py` | Downloads Peru's concession registry (INGEMMET) for the study area |
| 2 | `02_compare_registry.py` | Joins registry, Earth Index search hits and embeddings per cell |
| 3 | `03_train_model.py` | Baseline logistic regression; random vs. geographic split vs. registry labels |
| 4 | `04_make_map.py` | Interactive map with toggleable layers (`map.html`) |
| 5 | `05_select_sample.py` | Blind sample for review; `--uncertain` for active learning |
| 6 | `06_build_review_page.py` | Image gallery for labelling cells by hand (`review_round<N>.html`) |
| 7 | `07_evaluate_review.py` | Precision with confidence interval, then retrains on the new labels |
| 8 | `08_compare_models.py` | Cross-validated comparison of model types and label weights |

Shared model code lives in `mining_model.py`.

### The registry agent

`.claude/agents/registry-finder.md` defines the agent. The LLM makes the judgement calls:
which registry is the official one, which layer to use, and how statuses like
`TITULADO` or `Solicitud en evaluación` translate to `granted` / `pending` / `expired` /
`other`. `registry_tools.py` does the mechanical work (`inspect`, `fetch`, `merge`,
`validate`), so thousands of rows never pass through the model. That keeps runs cheap and
the data exact.

Every country is converted to the same schema (`source_id`, `status`, `raw_status`,
`mineral`, `area_ha`, `date`, `country`, `source_url`). Holder names are never stored.

| Country | Source | Result |
|---|---|---|
| Peru | INGEMMET Catastro Minero | 1,983 concessions, hand-written reference example |
| Colombia | Agencia Nacional de Minería | 4,962 polygons (1,653 titles, 3,309 applications) |
| Brazil | ANM | Mapping drafted, but the server blocks requests from outside Brazil |

Each country folder in `registries/` has a `REPORT.md` with the status translation,
caveats and how far to trust the data, plus a map (`python registry_map.py COL`).

## Running it

Requires Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The maps (`map.html`, `registries/*/map.html`) and review pages open directly in a
browser.

Steps 1, 4 and 6 and the registry tools run as-is. Steps 2, 3, 5, 7 and 8 need the Earth
Index embedding tiles for the area (`data/19LCF.parquet`, `data/19LDF.parquet`, ~650 MB),
which are not in the repo. Put them in `data/` and run `python 02_compare_registry.py`
to build `data/embeddings.npy`.

To run the agent on a new country, open the project in
[Claude Code](https://claude.com/claude-code) and ask it to use the `registry-finder`
agent on, for example, Ecuador.

## Limitations

- One study area and one satellite season. The geographic split in step 3 is the best
  estimate of how the model does elsewhere, but it has not been tested in another country.
- The hand-review cells are not a random sample of the map, so the 76 % applies to the
  model's new finds, not to every cell.
- Review imagery (Esri World Imagery) can be from a different year than the Sentinel-2
  data the model sees.
- Pending applications and "granted" titles say nothing about whether mining is
  actually happening there.

## Context

Exploratory work ahead of the Lund AI Society fellowship with
[Earth Genome](https://www.earthgenome.org/), where a team will build classifiers on top of
Earth Index and use LLM agents to collect government registries as training and reference
data.
