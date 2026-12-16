# Federated learning platform (host + companies, multi-domain)

```
 Company machine (private)                                    Host (us)
 ─────────────────────────                                    ─────────
 raw files ─► local featurizer ─► local scaler                 base model per domain (pre-trained on host-owned data)
                                     │                         │
 1 sign in  ───────────────────────────────────────────────►  password check, bearer token
 2 download ◄───────────────────────────────────────────────  current global model of the company's domain (round 0 = base)
 3 train on own NORMAL data, evaluate on own held-out data
 4 upload   ───────────────────────────────────────────────►  validate, clip, store in memory
            weight delta + row count + summary scores          when min_clients of the domain have uploaded:
                                                               FedAvg (row-weighted, capped) ─► next round
```

Never sent to the host: raw files, features, labels, the scaler, the alert threshold, individual scores.
Sent: the weight delta, the training row count, and (for the dashboards) AUC / PR-AUC / recall / FPR of the
global model and of the locally trained model on the company's own held-out data.

## Pieces

| File | Role |
|---|---|
| `fedplatform/registry.py` | domains, datasets, which entities the platform and each company own |
| `fedplatform/datasets/*.py` | per-domain download + featurizer (runs on the company's machine for company data) |
| `fedplatform/server.py` | host API + host dashboard (`/`) |
| `fedplatform/company_app.py` | company portal, binds to 127.0.0.1 |
| `fedplatform/client.py` | company-side engine (local data, training, evaluation) + headless client |
| `fedplatform/model.py` | autoencoder, local training, FedProx term, (de)serialisation |
| `scripts/setup_data.py` | download and partition the real datasets |
| `scripts/audit_leakage.py` | leakage checks → `docs/LEAKAGE_AUDIT.md` |
| `scripts/train_base_models.py` | pre-train base models + honest evaluation → `docs/BASE_MODELS.md` |
| `scripts/run_demo.py` | one-laptop demo: host + all company portals |

## Host dashboard (http://127.0.0.1:8100)

- **Overview**: KPIs (companies, domains, rounds, updates, rows trained at companies, pending updates), a card per
  domain (round, base model or random init, members, progress of the current round, latest global AUC, flags),
  global-model AUC by round for every domain, participation per domain, company table, live activity feed.
- **Domain page**: current-round submissions, "aggregate now", min-companies setting, and charts of
  model quality by round (global model as received vs after local training), global-model AUC per company,
  update norm per company with the clipping limit, cosine agreement of each update with the aggregate,
  FedAvg contribution weights, local training loss, global step size and distance from the base model,
  layer-wise step, participation heatmap, pairwise update-similarity matrix, round history with flags
  (clipped, norm > 3× median, opposing the consensus), model download per round, the base model's card with its
  training curve and overfitting check, and the offline evaluation of the base model.
- **Company page**: one company's updates over time, AUC before/after, norm, agreement, weight, reset password, disable.
- **Companies**: register a company into a domain (credentials shown once; only a salted PBKDF2 hash is stored).
- **Activity log**: logins, downloads, uploads, aggregations, configuration changes.

## Company portal (http://127.0.0.1:82xx)

1. Sign in with the company id and password the host issued.
2. Download the domain's current global model (round 0 = the host's pre-trained base model); see its model card.
3. Prepare local data: the company's raw files are featurized on its own machine.
4. Train locally (epochs, learning rate, optional FedProx μ, optional client-side clipping + Gaussian noise) with a
   live loss curve; compare the received model and the locally trained model on the company's held-out data
   (AUC, PR-AUC, recall and false-alarm rate at the company's own threshold, ROC curve, score distribution).
5. Upload the weight delta; the page shows exactly what is and is not sent. When all companies of the domain have
   uploaded (or the host lowers "min companies per round"), the host aggregates and a new round is available.

## Look and feel

The host console and the company portal use the live demo's design system: its fonts, logo and palette are served
from `demo_ui/` at `/demo-ui`, `fedplatform/static/theme.js` styles every Chart.js chart like the demo's charts
(palette, monospace ticks, dashed grid, draw-in, hollow end marker with a pulse), and both pages show the demo's
animated FedAvg topology (a domain's companies -> host -> global model on the host's domain page; this machine ->
host -> global model in the portal). The live federation network, toasts, count-ups and confetti are recoloured to
the same palette.

## Validation gate (host side)

Companies train on normal data only, so plain FedAvg can slowly teach the shared model to reconstruct anomalies
too: the training loss keeps improving while detection gets worse. Before publishing a round, the host scores the
FedAvg result on the platform's own labelled validation set (`data/platform/<domain>/prepared.npz`, no company
data) with the same scaler and calibrated score a company uses (`fedplatform/gate.py`). It publishes the candidate
only if its AUC is at least the best AUC published so far minus a tolerance (default 0.005). Comparing with the
best, rather than the previous round, stops small losses from adding up. A rejected candidate is saved as
`<domain>_roundNNNN_rejected.npz` for audit; the round number still advances, with the previous weights, so
companies can keep submitting. The gate can be switched off, and the tolerance changed, per domain on the
host's domain page.

Local-round settings (epochs, learning rate, FedProx μ) are tuned per domain by `scripts/tune_local.py`: each
candidate setting runs 5 simulated FedAvg rounds and is ranked by the platform validation AUC (company test sets
are never used to choose). The winner is shipped in the model card as `recommended_local`; the portal pre-fills
it and the client uses it.

Simulated over 10 rounds with the tuned settings (`scripts/simulate_federation.py`, details in
`docs/FEDERATION_GATE.md`), judged on the companies' held-out tests, which neither tuning nor the gate sees:

| Domain | local setting | mean company test AUC: base | 10 rounds, no gate | 10 rounds, gate | gate decisions |
|---|---|---|---|---|---|
| Cold chain | 1 epoch, lr 1e-3, FedProx μ 1 | 0.916 | 0.922 | **0.922** | 10 of 10 published |
| Pumps | 3 epochs, lr 3e-4 | 0.911 | 0.910 | 0.910 | 10 of 10 published |
| ECG | 1 epoch, lr 1e-4 | 0.792 | 0.785 | **0.792** | 10 of 10 rejected |
| IoT | 3 epochs, lr 1e-3 (not tuned: saturated) | 0.999 | 0.999 | 0.999 | 8 published, 2 rejected |

Before tuning (3 epochs, no FedProx), cold chain fell to 0.900 without the gate. The FedProx pull towards the
shared model is what lets federation help there. ECG still loses with every setting tried (12 settings, and a
shared platform scaler): the AAMI "normal" class includes bundle-branch-block beats, which several company patients
have in large numbers, so training on them teaches the model to reconstruct wide-QRS beats that resemble the
ectopic beats it should flag. The gate keeps the ECG base model; federation there would need a different
approach (for example per-company personalisation), not just gentler local training.

## Run it on one laptop

```powershell
python scripts/setup_data.py
python scripts/train_base_models.py
python scripts/run_demo.py --reset          # prints the host password and every company's URL + password
```

## Run it on several machines

Host machine:
```powershell
$env:FED_HOST="0.0.0.0"; $env:FED_ADMIN_PASSWORD="choose-one"; python -m fedplatform.server
```
Register companies on the host's Companies page. Copy one company's folder (`data/companies/<id>/`) to that
company's machine (in a real deployment the company already has its own data there), then:
```powershell
python -m fedplatform.company_app --company-dir <folder> --port 8200
```
and sign in with `http://<host-ip>:8100`. Use TLS (a reverse proxy) for anything beyond a lab network.

## Security scope

Password login + bearer tokens (in memory: restart = sign in again), update validation (round, shape, finite
values), norm clipping, per-company weight cap, outlier flags, account disable. **Not provided**: secure
aggregation, formal differential privacy (the optional client-side noise has no ε accounting), defence against
coordinated poisoning. The host sees each company's individual update, and updates can leak information.
