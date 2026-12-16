# Federated platform (real server/client split)

The older `demo_app.py` is a **single-process simulation** (companies upload raw CSVs to the server).
`fedplatform/` is the real design: **raw data never leaves the company**.

```
Company site (private)                     Coordinator (fedplatform.server)
 raw sensor windows, local scaler,   <--   GET /v1/model   (cohort's current global weights)
 local threshold                     -->   POST /v1/update  (weight DELTA + sample count only)
 trains on benign data only                FedAvg when min_clients updates arrive -> next round
```

## Your three questions

**1. How is the base model trained?** It isn't trained centrally. The server creates a seeded random
autoencoder per cohort (round 0) and hands it to every company that logs in. Companies train it on their own
*normal* data (anomaly detection = learn "normal", flag high reconstruction error), upload deltas, and the
server averages them. The "base model" becomes good *through* the federation rounds. Measured: an untrained
model is already a crude detector (AUC ~0.93) because of local standardisation, so don't oversell training gains.
Optional warm start (not implemented): pretrain on public/synthetic normal data before round 0.

**2. Different domains (cold chain vs factory)?** Their sensors mean different things, so averaging weights
across domains is meaningless. Design: **cohorts**. Companies are registered into a cohort = a feature
schema (`cold_chain`, `manufacturing`, `iot_nbaiot`, add more in `domains.py`). Each cohort has its own global
model. Each company turns its raw sensor stream into the cohort's fixed window-statistics vector
(mean/std/min/max/slope/mad per channel). Per-company **local scaler** handles different units/calibration, and
the **threshold is local** (percentile of the company's own normal errors). A `universal` cohort (anonymous
channel slots) exists so we can *measure* the cost of forcing mixed domains into one model.

**3. Companies of different sizes / late joiners?** FedAvg is sample-weighted (server caps one company's
weight), updates are norm-clipped, and a new company simply downloads the current cohort model.

## Run it

**Coordinator (you):**
```powershell
$env:FED_ADMIN_TOKEN="choose-a-secret"; python -m fedplatform.server      # http://127.0.0.1:8100  (dashboard at /)
```
Register each company and give it its API key (shown once; only a hash is stored):
```powershell
curl -X POST http://127.0.0.1:8100/admin/register -H "X-Admin-Token: choose-a-secret" -H "content-type: application/json" -d '{"company":"AcmeCold","cohort":"cold_chain"}'
```

**Company (on the company's own machine):**
```powershell
python -m fedplatform.company_app        # open http://127.0.0.1:8200
```
1. Connect: coordinator URL + API key. The page shows the cohort and the channels it expects.
2. Load data: choose the raw CSV (one row per sample, one column per sensor). The app suggests which of your
   columns matches each channel (e.g. `RH %` -> `humidity`); fix any wrong guess. Optionally pick a time column
   and a 0/1 anomaly label column (used only for local evaluation). Rows are cut into 60-sample windows and
   summarised into the cohort's features; windows with >20% missing values are dropped, small gaps interpolated.
   Cohorts that take pre-computed vectors (e.g. `iot_nbaiot`) skip mapping and match columns by name or position.
3. Train: "Run one round" downloads the global model, scores it on your held-out data, trains locally, and
   uploads only the delta. When enough companies in the cohort have submitted, the coordinator aggregates;
   run the next round afterwards. "Evaluate current global model" scores the latest model with no upload.

Try it without real data: `python scripts/make_sample_csv.py cold_chain 1 a.csv` writes a SYNTHETIC raw CSV with
vendor-style column names (`Temp (C)`, `RH %`, ...). Headless alternative: `python -m fedplatform.client --help`.

Tests: `python -m pytest tests/test_platform.py tests/test_company_app.py tests/test_platform_fixes.py -q` (21 tests: adapter round-trip, mapping suggestions, bad-input errors, two-company app flow, no CSV content on the coordinator, auth, FedAvg arithmetic, stale/duplicate/NaN/shape
rejection, clipping, cohort isolation, restart persistence, no raw data on server).

**UI.** Both pages use the live demo's design system (`demo_ui/styles.css`, `ui.js`, bundled fonts and logo), served at
`/demo-ui`, plus `fedplatform/ui/` at `/platform-ui`. The coordinator dashboard shows per-cohort KPIs, which companies
have submitted this round, training-loss and update-size charts and the round history. The company page walks through
connect → map data → train, with charts of the global model's AUC / recall / false-alarm rate on the company's own data,
local loss and update norm, and a live "ready to train / waiting for others" badge (`GET /api/federation`).
Experiment: `python scripts/run_platform_experiment.py` -> `docs/PLATFORM_RESULTS.md`.

## Results (SYNTHETIC data, 3 seeds; see PLATFORM_RESULTS.md for the table)

- Cohort FedAvg ≈ local-only (within noise) when each company has ample data. Same conclusion as the N-BaIoT study.
- Forcing both domains into one model costs ~0.005 AUC on cold chain and ~0.012 on factories vs cohort models.
- Late joiner with 100 benign windows: global model with **zero** local training 0.960 ± 0.008 vs local-only
  0.945 ± 0.008 (3 seeds only). This is where federation helps most.

## Limits (be upfront in the presentation)

- Data is synthetic; no real cold-chain/factory telemetry was used. Numbers show mechanics, not real accuracy.
- No secure aggregation, no formal differential privacy. Optional client-side clip+noise exists without epsilon accounting.
  The server sees each company's individual update; deltas can leak information.
- The adapter handles one-row-per-sample CSVs with a column per sensor. Other layouts (long format, JSON, MQTT streams, unit conversion) are not handled; the mapping suggestions are heuristics and must be checked. Windows are fixed non-overlapping 60-row blocks.
- The company app has no login of its own (binds to 127.0.0.1 only) and keeps data in memory; it is a single-user local tool. Rounds are triggered manually; there is no automatic scheduling.
- One model per domain; no cross-domain knowledge transfer. Personalised heads / clustered FL are future work.
- Auth is a static API key over plain HTTP in dev; use TLS in any real deployment. Single server process, no HA.
- Not evaluated: poisoning by a malicious company (only norm clipping).

## One-laptop showcase

```powershell
python scripts/local_showcase.py --warm 3     # 1 coordinator + 5 company apps (3 cold chain, 2 factories), real HTTP
```
Open the printed URLs (coordinator dashboard at :8100, companies at :8201-:8205). Each company page is already
connected with its own synthetic CSV loaded; press **Run one round** in every company of a cohort (cold chain
needs all 3, factories both) and watch the dashboard round counter advance. Data: `showcase_data/` (git-ignored).

## Are the models really trained? (`python scripts/verify_training.py`, synthetic data)

Measured through the real server for 3 cold-chain companies, 12 rounds x 3 local epochs, lr 1e-3:
- Error on each company's held-out **normal** windows fell from ~1.00 (untrained) to ~0.43-0.47 and was still falling.
- Control: same budget on column-shuffled data (structure destroyed) only reached 0.81; real data reached 0.46.
  So the model learns real structure, not just noise-fitting.
- Anomalous windows' error fell too (14.6 -> 9.6), which is why AUC improved only 0.944 -> 0.960:
  the model generalises partly to the synthetic anomalies, and an untrained model is already a decent detector here
  because of per-company standardisation.
- Not converged at 12 rounds with lr 1e-3. lr 3e-3 x 5 epochs reached normal error 0.35, AUC 0.966 (company app default).
- Caveat: synthetic anomalies are our own design; this proves the training works, not real-world detection quality.
