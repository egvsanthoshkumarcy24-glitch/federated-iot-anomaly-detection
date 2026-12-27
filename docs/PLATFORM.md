# Federated learning platform (host + companies, multi-domain)

Technical reference. For an overview of what the platform can do, see [FEATURES.md](FEATURES.md).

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
| `fedplatform/autotune.py` | picks a company's training settings from its own normal data |
| `scripts/run_role.py` | one role per terminal (`python run.py admin`, `python run.py company <id>`) |
| `fedplatform/secure.py`, `fedplatform/privacy.py` | secure aggregation; differential privacy with its budget |
| `scripts/evaluate_personalisation.py` | shared model against personalised ones → `docs/PERSONALISATION.md` |
| `scripts/attack_test.py` | one malicious company against the host's defences → `docs/ATTACKS.md` |
| `scripts/evaluate_privacy.py` | detection quality against the privacy budget → `docs/PRIVACY.md` |
| `scripts/evaluate_autotune.py` | checks the automatic settings against real test labels |
| `scripts/setup_data.py` | download and partition the real datasets |
| `scripts/audit_leakage.py` | leakage checks → `docs/LEAKAGE_AUDIT.md` |
| `scripts/train_base_models.py` | pre-train base models + honest evaluation → `docs/BASE_MODELS.md` |
| `scripts/run_demo.py` | one-laptop demo: host + all company portals |

## Accounts and roles

Everybody signs in at the host's address; the account decides what opens.

| Account | Opens | Can see |
|---|---|---|
| `admin` | host console | companies, rounds, update metadata; never company data |
| a company id | that company's own portal | only its own data and results |

A company is sent to its portal with a one-time code (valid once, for 60 seconds) that only the portal's own account can
use. The portal can also be opened directly. It refuses other companies' accounts and answers nothing without a
signed-in browser session. The console has no links into company portals. `admin` is a reserved id.

## Autopilot and automatic settings

In the portal, *Run this round for me* does a whole round, and *Join every new round* keeps doing so until switched off.
Autopilot stops with a message if the account is disabled, the session ends or a step keeps failing.

Settings are chosen on the company's machine. The recommended setting and up to five variants are each trained briefly,
then scored on telling held-back normal rows from copies with injected faults. Real test labels are never read. A
variant replaces the recommendation only if it scores at least 0.003 AUC better. The choice is made once per data batch.
No variant lowers the FedProx μ: on cold chain that looked better at every site alone, but the merged model was rejected. If
the last merged round was rejected by the gate, the platform's recommended setting is used until there is new data.

One local round from the base model, seed 0 (test AUC; `scripts/evaluate_autotune.py`):

| Company | received | default setting | automatic | best candidate |
|---|---|---|---|---|
| BioVault North | 0.840 | 0.840 | 0.840 | 0.840 |
| PharmaCold East | 0.947 | 0.955 | 0.955 | 0.955 |
| LabFreeze West | 0.962 | 0.959 | 0.959 | 0.961 |
| AquaFlow Plant 1 | 0.978 | 0.978 | 0.978 | 0.979 |
| AquaFlow Plant 2 | 0.961 | 0.960 | 0.960 | 0.961 |
| HydroTech | 0.794 | 0.793 | 0.793 | 0.795 |
| SmartHome Co | 0.998 | 1.000 | 1.000 | 1.000 |
| SecureCam Inc | 0.999 | 1.000 | 1.000 | 1.000 |
| HomeGuard | 0.999 | 1.000 | 1.000 | 1.000 |
| St. Mary's | 0.615 | 0.615 | **0.621** | 0.621 |
| CityHeart | 0.832 | **0.826** | 0.810 | 0.831 |
| Riverside | 0.930 | 0.937 | **0.942** | 0.942 |
| DeltaPump (synthetic) | 0.794 | 0.888 | **0.955** | 0.955 |
| TurbineWorks (synthetic) | 0.822 | 0.936 | **0.952** | 0.952 |
| Lakeside (synthetic) | 0.892 | 0.983 | **0.989** | 0.989 |
| Northgate (synthetic) | 0.909 | 0.986 | **0.991** | 0.991 |

Read with care: one seed, and the synthetic sites' real faults resemble the injected ones, so their gains are optimistic.
On real data it helped two companies, hurt one (CityHeart), kept the default for six, and changed nothing measurable for the
three IoT companies. The hospitals were measured here with the whole model shared. A better local model also does
not guarantee a better merged one; the validation gate still decides that.

## Secure aggregation

A domain setting, off by default. The host then learns the sum of the updates, the total row count and the average AUC, and
nothing about a single company. Each pair of companies derives a shared mask from an X25519 key exchange; one adds it, the other
subtracts it, so all masks cancel in the sum (`fedplatform/secure.py`).

1. A company that finished training joins the round. When enough have joined (at least 3), the group is fixed.
2. Every portal masks its update for exactly this group and sends it. This happens by itself.
3. If a company goes offline in between, press *Restart round without missing companies*; the others join again with new masks.

Limits: it protects against a curious host, not one that breaks the protocol. A host could hand out false keys (compare the
fingerprints in the portal), and all other companies together could work out the remaining one. The sum itself is not noise-free.
Because single updates are invisible, the size limit and the retry without one company cannot work; the validation gate still
checks the merged model. Private keys are stored unencrypted in the company folder (`secure_key.bin`).

## Differential privacy with a measured budget

Each company decides for itself, in the *Privacy protection* card of its portal: a strength (epsilon) and how many rounds the
budget should last. Training then uses DP-SGD (`fedplatform/privacy.py`), and everything spent is recorded in `privacy.json` in the
company folder. The budget is charged before training and never resets; when it is used up, protected training and autopilot stop.
Loss and scores are not sent, and settings are not tuned on the data, because both would leak outside the budget.

The guarantee is per training row, not per patient or machine: many heartbeats of one patient are protected less than one. Not
covered: the row count (hidden from the host only with secure aggregation), and updates sent while protection was off, which the
portal counts. Cost in quality: `docs/PRIVACY.md`. Secure aggregation hides *who* sent what, differential privacy limits what
the *result* reveals; they can be used together.

## Defences against bad updates

Each round the host (1) shrinks any update larger than 3 times the round's median size (from three companies on), (2) merges and
checks the result with the validation gate, and (3) if that fails, retries without one company at a time and publishes the best
merge that passes. The company left out is named in the round's record and the activity log; this is a reason to look, not proof
of an attack. All three are domain settings. What they stop, and what they do not: `docs/ATTACKS.md`.

## Personalised models

A domain can keep part of the model at each company. The host tells companies which layers are private (`personal` in the
domain settings, on for Healthcare only). Those layers are trained locally, saved in the company's own `models/personal.npz`
after each upload, and left out of the update; the host refuses an update that contains them. The gate then checks the shared
encoder together with the base model's decoder. The portal shows the company's own model next to the shared model alone.
Results: `docs/PERSONALISATION.md`.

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

1. Sign in with the company id and password the host issued (a short guide opens on the first visit).
2. Download the domain's current global model (round 0 = the host's pre-trained base model); see its model card.
3. Prepare local data: the company's raw files are featurized on its own machine.
4. Train locally, with automatic settings or, under *Advanced*, your own (epochs, learning rate, optional FedProx μ),
   with a live loss curve; compare the received model and the locally trained model on the company's held-out data
   (AUC, PR-AUC, recall and false-alarm rate at the company's own threshold, ROC curve, score distribution).
5. Upload the weight delta; the page shows exactly what is and is not sent. When all companies of the domain have
   uploaded (or the host lowers "min companies per round"), the host aggregates and a new round is available.

## Look and feel

The host console and the company portal use the live demo's design system: its fonts, logo and palette are served
from `demo_ui/` at `/demo-ui`, `fedplatform/static/theme.js` styles every Chart.js chart like the demo's charts
(palette, monospace ticks, dashed grid, draw-in, hollow end marker with a pulse), and both pages show the demo's
animated FedAvg topology (a domain's companies -> host -> global model on the host's domain page; this machine ->
host -> global model in the portal). The live federation network on the overview uses the same cards and lines.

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
ectopic beats it should flag. With the whole model shared, the gate keeps the ECG base model. This is why
Healthcare now keeps the decoder at each company (see *Personalised models*); the table above was measured before that.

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
values), norm clipping, size limit, per-company weight cap, outlier flags, retry without one company, account disable. Optional:
secure aggregation and differential privacy (sections above). With both off, which is the default, the host sees each company's
individual update, and updates can leak information. **Not provided**: defence against several attackers working together or a
host that breaks the protocol, a check of the claimed row counts, and transport encryption (put HTTPS in front of the host
outside a demo).
