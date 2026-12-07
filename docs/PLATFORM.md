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

```powershell
$env:FED_ADMIN_TOKEN="choose-a-secret"; python -m fedplatform.server      # http://127.0.0.1:8100  (dashboard at /)
# admin registers a company -> gets its API key:
curl -X POST http://127.0.0.1:8100/admin/register -H "X-Admin-Token: choose-a-secret" -H "content-type: application/json" -d '{"company":"AcmeCold","cohort":"cold_chain"}'
# company runs this on ITS machine with ITS csv (feature columns in cohort order + optional label):
python -m fedplatform.client --server http://127.0.0.1:8100 --key <api_key> --csv mydata.csv --rounds 5
```

Tests: `python -m pytest tests/test_platform.py -q` (8 tests: auth, FedAvg arithmetic, stale/duplicate/NaN/shape
rejection, clipping, cohort isolation, restart persistence, no raw data on server).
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
- Companies must produce the cohort's schema themselves (adapter code on their side is not provided).
- One model per domain; no cross-domain knowledge transfer. Personalised heads / clustered FL are future work.
- Auth is a static API key over plain HTTP in dev; use TLS in any real deployment. Single server process, no HA.
- Not evaluated: poisoning by a malicious company (only norm clipping).
