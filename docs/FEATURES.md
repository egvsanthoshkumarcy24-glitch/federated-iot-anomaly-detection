# Features

Everything the platform on the `main` branch can do, what each feature is for, and where it stops. How to start it is in the
[README](../README.md); a guided tour through every page is in [DEMO_FLOW.md](DEMO_FLOW.md); the technical details are in [PLATFORM.md](PLATFORM.md).

**The idea in three sentences.** Several companies want a better fault detector but cannot share their data. A host gives each of
them the same starting model, they train it on their own machines and send back only the change in the model's weights. The host
averages the changes, checks the result and publishes it as the next round.

| Area | Features |
|---|---|
| [Getting started](#1-getting-started) | one-command start, dataset check and download, one role per terminal, demo companies |
| [Accounts and dashboards](#2-accounts-and-dashboards) | one sign-in page, host console, company portal, first-visit guide |
| [Taking part in a round](#3-taking-part-in-a-round) | four steps, autopilot, automatic settings, before/after comparison |
| [Merging the updates](#4-merging-the-updates) | FedAvg, FedProx, validation gate, personalised models |
| [Defences](#5-defences-against-bad-updates) | update checks, size limit, retry without one company, attack test |
| [Privacy](#6-privacy) | data stays local, secure aggregation, differential privacy with a budget |
| [Data and base models](#7-data-and-base-models) | four real datasets, leakage audit, pre-trained models |
| [Other tools](#8-other-tools) | live demo with CSV upload, MCP server, experiment scripts |

## 1. Getting started

| Feature | What it does | How |
|---|---|---|
| Quick start | shows which datasets are available, offers to download missing ones, starts everything | `python run.py` |
| Dataset status | the status only, nothing is started | `python run.py --check` |
| Download | fetches missing datasets without asking (several GB), then starts | `python run.py --download` |
| One role per terminal | host and companies as separate programs, like in real use | `python run.py admin`, `python run.py company st-marys` |
| Setup check | finds missing packages, data, models or busy ports and names the fix | `python check_setup.py` |
| Synthetic companies | fictional sites with generated data, so more companies can join a demo; marked *synthetic* everywhere | created by `start_demo.py` |
| Hands-free demo | keeps running rounds by itself; chosen companies can stay under your control | `python scripts/run_demo.py --live --manual st-marys` |

A domain without data is skipped, so the demo works with a single dataset. `python run.py admin --lan` is meant for a second
laptop, but has not been tested on two machines yet.

## 2. Accounts and dashboards

**One sign-in page, two dashboards.** Everybody signs in at the host's address, and the account decides what opens.

| Account | Opens | Sees |
|---|---|---|
| `admin` | host console | companies, rounds and update details, never company data |
| a company id | that company's own portal | only its own data and results |

- A company reaches its portal with a one-time code that is valid once, for 60 seconds. The portal refuses other companies'
  accounts.
- Passwords are stored only as salted hashes. The host can reset a password or disable an account.

**Host console.** Overview of all domains with a live picture of the federation; a page per domain with model quality by round,
contribution of each company, update size and agreement between companies; a page per company; company registration; an activity
log; download of every round's model. Each domain has its own settings: updates needed per round, validation gate, size limit,
personalised models and secure aggregation.

**Company portal.** Runs on the company's machine. Shows the current round, the company's own results, exactly what is and is not
sent, and a log of its uploads.

**First-visit guide.** A short tour points at the parts that matter and offers to run the first round. It can be reopened at any
time.

## 3. Taking part in a round

A round has four steps: get the model, prepare the local data, train, send the update.

- **Autopilot.** *Run this round for me* does all four steps with one click. *Join every new round* keeps taking part until it is
  switched off. It stops with a message if something keeps failing.
- **Automatic settings.** The portal picks the number of epochs, learning rate and FedProx strength, so nobody has to know what
  they mean. It tries up to six settings on the company's own normal data and tests each on copies with artificial faults. Real
  test labels are never used. It never weakens the pull towards the shared model, and after a rejected round it goes back to the
  platform's recommendation. Manual settings are still there under *Advanced*.
- **Before and after.** The portal compares the received model with the locally trained one on the company's held-out data: AUC,
  recall, false alarms, ROC curve and score distribution.

*Limit:* in our test the automatic settings improved two of the twelve real companies, hurt one and changed nothing noticeable for the
other nine ([numbers](PLATFORM.md#autopilot-and-automatic-settings)). Their main benefit is that nobody has to choose.

## 4. Merging the updates

- **FedAvg** averages the updates, weighted by the number of training rows. The weight is capped, so a very large company cannot
  decide everything.
- **FedProx** optionally holds local training close to the shared model. Cold chain uses it.
- **Validation gate.** Before a round is published, the host scores the merged model on its own labelled data. If the score falls
  more than 0.005 below the best so far, companies keep the previous model. The rejected one is saved for inspection.
  → [FEDERATION_GATE.md](FEDERATION_GATE.md)
- **Personalised models.** Part of the model can stay at each company while the rest is shared. This is on for healthcare, where
  every fully shared round had been rejected: mean test AUC rises from 0.792 to 0.812 and every round is published.
  → [PERSONALISATION.md](PERSONALISATION.md)

*Limit:* on healthcare, training alone is still slightly better (0.817), and one of the three hospitals gets slightly worse with
the personalised model.

## 5. Defences against bad updates

1. **Checks on arrival.** Wrong round, wrong shape or invalid numbers are refused, and very large updates are cut to a limit.
2. **Size limit.** With three or more companies, an update larger than three times the round's median is shrunk.
3. **Validation gate**, as above.
4. **Retry without one company.** If the merge fails the gate, the host tries again leaving out one company at a time. It
   publishes the best merge that passes and records who was left out.

We tested this with one company attacking in every round, in six ways and in all four domains:

| Domain | no attack | worst attack, no defences | worst attack, all defences |
|---|---|---|---|
| Cold chain | 0.919 | 0.588 | 0.915 |
| Pumps | 0.911 | 0.833 | 0.905 |
| IoT security | 0.999 | 0.980 | 0.999 |
| Healthcare | 0.811 | 0.715 | 0.806 |

Mean test AUC of the honest companies, one seed. → [ATTACKS.md](ATTACKS.md)

*Limit:* several attackers working together and hidden triggers were not tested. Being left out is a reason to look, not proof:
in one healthcare test an honest company was left out. Claimed row counts cannot be checked.

## 6. Privacy

**Always on.** Raw files, features, labels, scaling values, alert thresholds and individual scores never leave the company. By
default the host does receive each company's weight update, its row count and summary scores, and updates can leak information. The two
options below address that.

| | Secure aggregation | Differential privacy |
|---|---|---|
| Question it answers | *who* sent what? | what does the *result* reveal about one row? |
| Switched on by | the host, per domain | each company, in its portal |
| How it works | updates are masked; the masks cancel out only in the sum | training limits each row's influence and adds noise |
| What the host sees | only the totals of the group | a noisy update |
| Needs | at least three companies in a round | a budget: strength and number of rounds |
| Cost | the size limit and the retry cannot work, as single updates are invisible | on healthcare most of the training gain is lost; none on pumps |

- Both can be used together.
- If a company goes offline during a secure round, the host restarts the round without it.
- The privacy budget is charged before training, survives restarts and never resets. When it is used up, protected training stops.

*Limit:* secure aggregation protects against a curious host, not one that breaks the protocol. The privacy guarantee is per
training row, not per patient or machine. There is no built-in HTTPS, so put a reverse proxy in front outside a demo.
→ [PRIVACY.md](PRIVACY.md)

## 7. Data and base models

| Domain | Real dataset | Faults to find |
|---|---|---|
| Cold chain | ultra-low-temperature freezers, Danish National Biobank | simulated faults put into real held-out hours |
| Industrial pumps | SKAB test bench | faults induced by the experimenters |
| IoT security | N-BaIoT network traffic | real botnet attacks |
| Healthcare | MIT-BIH heart recordings | abnormal beats marked by cardiologists |

- **Company names are fictional, the data is real.** No freezer, test run, device or patient belongs to two owners.
- **Base models.** Every domain starts from a model trained on data the host owns, so a new company has a usable detector before
  its first round. → [BASE_MODELS.md](BASE_MODELS.md)
- **Leakage audit.** A script checks that training and test data are separated and that no labels hide among the inputs. All
  checks pass. → [LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md), [DATASETS.md](DATASETS.md)

All models learn from normal data only and flag what they cannot reconstruct, so companies need no labelled faults for training.

## 8. Other tools

- **Live demo** (port 8000): upload up to three CSV files and watch a complete federated training run in the browser. It runs in
  one process, so it explains the method but is not private. → [LIVE_DEMO_README.md](../LIVE_DEMO_README.md)
- **MCP server:** lets an AI assistant such as Claude Desktop score IoT traffic and explain the result, including the model's
  known blind spots. → [mcp_server/README.md](../mcp_server/README.md)
- **Research notebooks:** four notebooks comparing central and federated training on IoT traffic. Results are in the
  [README](../README.md#research-study-federated-anomaly-detection-on-iot-traffic).
- **Experiment scripts:** the numbers in this document can be measured again.

| Script | Question |
|---|---|
| `scripts/simulate_federation.py` | does federation help, with and without the gate? |
| `scripts/evaluate_personalisation.py` | which layers should stay at the company? |
| `scripts/attack_test.py` | how much damage can one malicious company do? |
| `scripts/evaluate_privacy.py` | what does a privacy budget cost? |
| `scripts/evaluate_autotune.py` | do the automatic settings choose well? |
| `scripts/audit_leakage.py` | is any test data leaking into training? |
| `scripts/train_base_models.py` | how good are the base models? |

## Known limits

- Everything has been run on one computer. Two machines, slow networks and long operation are untested.
- There are only three real companies per domain, and most results come from one to three seeds.
- The host keeps sign-in sessions in memory, so everybody signs in again after a restart.
- Federation itself brings small gains here: the base models are already good. The clearest gain is on healthcare, with
  personalised models.
