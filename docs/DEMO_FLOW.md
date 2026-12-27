# Demo flow: explore the platform step by step

Follow this once with the platform open next to it. Every step says what to click, what you will see and which feature is behind
it. It takes about 25 minutes. For a short presentation, use the [10-minute version](#10-minute-version-for-an-audience).

**Looking for one page or feature?** Go to [What is on each page](#what-is-on-each-page) or
[Where to find each feature](#where-to-find-each-feature).

## Five words you need

| Word | Meaning |
|---|---|
| **Host** | the platform owner. Collects updates and publishes the shared model, but never sees company data |
| **Company** | trains the model on its own machine, in its own *portal* |
| **Update** | the change in the model's weights after training. This is what a company sends |
| **Round** | companies train, the host averages their updates, checks the result and publishes the next model |
| **AUC** | how well a model separates faults from normal data: 0.5 is guessing, 1.0 is perfect |

A company's **test AUC** comes from its own data. The host's **validation AUC** comes from data the host owns. They measure
different things, so do not compare them with each other.

## Before you start

```bash
python run.py --fresh
```

`--fresh` starts the federation at round 0 and creates **new passwords**. The start takes a few minutes, because one warm-up round is
run in every domain so that the charts are not empty. Wait for `DEMO READY`. The passwords are in the terminal and in
`data/demo_credentials.json`.

Use **one browser tab per account**. You can be signed in as the host and as several companies at once.

---

## Part 1: the host's view

### Step 1. Sign in

**Do:** open http://127.0.0.1:8100 and sign in as `admin`.

![Sign-in page](images/demo/01-sign-in.jpg)

**What it shows:** everybody uses this page, and the account decides what opens. `admin` opens the host console; a company id opens
that company's portal. A short guide starts on your first visit. You can replay it with *Guide* in the menu.

**Feature:** separate roles.

### Step 2. The overview

![Host overview](images/demo/03-overview.jpg)

**Look at:**
- **Live federation network:** companies on the left, the host in the middle, the shared models on the right. Dots move along
  the lines when something happens: orange is an update, blue a model download, green a published model, red a rejected one.
- **Domain cards** (scroll down): round number, number of companies, validation AUC and the last check for each domain.
- **Latest local training:** what each company gained, from *received* to *after local training*.

**What to notice:** four separate federations run side by side. A hospital never shares a model with a pump company.

**Feature:** several domains, live monitoring.

### Step 3. A domain page

**Do:** click **Healthcare** in the menu and go through the tabs.

| Tab | Question it answers |
|---|---|
| Overview | who has sent an update in this round, and how good is the model? |
| Rounds & updates | what did each company contribute, and do the companies agree? |
| Validation gate | which models were published or rejected, and why? |
| Companies | who takes part? |
| Base model | what did everybody start from, and how was it trained? |
| Activity | what happened, in order? |

**Feature:** analytics per round, pre-trained base model.

### Step 4. Settings of a domain

**Do:** click **⚙ Settings**, set *min companies per round* to **2** and save. Two companies are now enough to finish a round.

![Domain settings](images/demo/05-settings.jpg)

| Setting | What it does |
|---|---|
| min companies per round | the round is merged when this many updates are in |
| validation gate | publish a model only if it passes the check |
| max validation AUC drop | how much worse than the best model is still accepted |
| after a rejection | try again, leaving out one company at a time |
| size limit | shrink updates much larger than the others in the round |
| secure aggregation | the host sees only the sum of all updates |
| personalised models | each company keeps part of the model for itself |
| update norm clip | fixed upper limit for the size of an update (shown only) |

You will use several of these below.

---

## Part 2: a company's view

### Step 5. Open a company portal

**Do:** in a **new tab**, open http://127.0.0.1:8100 and sign in as `st-marys`.

![Company portal](images/demo/06-portal.jpg)

**What it shows:** the address changes to another port. This is a different program, which would run on the company's own
machine. There is no link back to the host console and no sign of other companies' results.

**Feature:** company portal, data stays local.

### Step 6. Do one round by hand

The highlighted step is always the next one. Finished steps fold away; click a heading to open one again. Steps 2 to 4 already show a
tick from the warm-up round. After you download the new model, training and sending become open again.

1. **Get the domain model:** click *Download current global model*. The card describes the model. *Shared with others: the encoder
   only* means this hospital keeps the other half, the decoder, for itself.
2. **Prepare your local data:** already done by the warm-up round. Open the step to look at it. You see how many normal rows are used for training, and how many
   rows are held back for testing.
3. **Train on your machine:** click *Train with automatic settings*.
4. **Send the update:** read *what is sent* and *never sent*, then click *Upload weight update*. Because step 4 folds away, the
   confirmation appears as a message in the corner.

![Training results](images/demo/07-train.jpg)

**How to read step 3:**
- **Chosen for your site:** open *See the 5 settings compared*. Each one was tried on normal data with artificial faults added. The
  real test labels were not used.
- **The four tiles:** quality after training, with the change from the received model. In our run AUC rose by 0.02 to 0.05.
- **Recall at threshold:** the share of real faults that would raise an alarm. **False alarm rate:** the share of normal rows
  that would raise one.
- **The three rows of the table:** received model with the hospital's own part, shared model alone, and the model after training.

**Features:** local training, automatic settings, personalised models, honest before/after comparison.

### Step 7. Watch it arrive at the host

**Do:** go back to the `admin` tab, Healthcare, *Overview*.

![One of two updates received](images/demo/04-domain.jpg)

**What it shows:** St. Mary's is marked *sent*, and the round stands at 1 of 2. The host knows the row count, the size of the
update and the summary scores, but no data. *Aggregate now* would merge without waiting for the second company. Leave it for now.

### Step 8. Let autopilot do it

**Do:** in a third tab, sign in as `cityheart` and click **Run this round for me**.

![Autopilot at work](images/demo/08-autopilot.jpg)

**What it shows:** the same four steps, without any further clicks. This was the second update, so the round is merged. The host tab
shows round 2 as *published*, and St. Mary's portal says a new model is available. In our run the validation AUC rose from 0.901
to 0.909.

*Join every new round* does the same again and again until you switch it off.

**Feature:** autopilot, automatic merging.

---

## Part 3: safety and privacy

Keep the tabs of `st-marys` and `cityheart` open. "Run a round" below means: click **Run this round for me** in both.

### Step 9. See the validation gate reject a model

**Do:** as `admin`, open Healthcare, *Settings*, switch **personalised models off** and save. Run a round. Then open the
**Validation gate** tab.

![A rejected round](images/demo/09-gate.jpg)

**What it shows:** the merged model scored about 0.88, below the *acceptance floor* of about 0.90. It was rejected, and the
companies keep the previous model. The orange line is what the companies produced, the green line is what was published.

**Why it happens:** the hospitals' normal heartbeats differ too much for one fully shared model.

**Do:** switch **personalised models on** again, save, and run another round. It is published. This pair of rounds shows both why
the gate exists and why personalised models help.

**Features:** validation gate, personalised models. The first training after a rejection uses the platform's recommended settings
instead of the company's own choice; you can read this in step 3 of the portal.

### Step 10. Hide single updates from the host

**Do:** in *Settings*, set *min companies per round* to **3**, switch **secure aggregation on** and save. Sign in as `riverside`
in a fourth tab. Run the round in all three hospitals.

![Secure aggregation in the portal](images/demo/10-secure.jpg)

**What it shows:**
- **Portal**, step 4: the update is masked, and the host can read only the total. *Group and key fingerprints* lets companies
  check by phone that nobody swapped the keys.
- **Host**, *Rounds & updates*: the newest round says *masked* for every company, and the similarity table is *hidden by secure
  aggregation*. The round was still merged and checked.

**The price:** the host can no longer inspect single updates, so the size limit and the retry without one company do not work.

**Do:** switch secure aggregation off and set the minimum back to 2.

**Feature:** secure aggregation.

### Step 11. Limit what an update can reveal

**Do:** as `st-marys`, go to *Privacy protection*. Choose *Balanced (ε 4)*, plan for **2** rounds and click *Turn on*. Then run a round.

![Privacy budget](images/demo/11-privacy.jpg)

**What it shows:** the bar is the privacy budget. A smaller ε means stronger protection. The first round uses the largest part of
a small budget, because the data's scaling has to be protected once as well. After the second round, protected training stops.
At the host, St. Mary's company page marks this update as *private* and shows no scores for it.

**Good to know:** noise can make the merged model worse, so the gate may reject this round. We saw both outcomes.

**Careful:** the budget is saved in the company's folder and never resets, not even with `--fresh`. That is intended. Click *Turn off*
to take part without protection again.

**Feature:** differential privacy with a measured budget.

### Step 12. Defences against a bad company

There is no button for attacking the platform, so show the measured results in [ATTACKS.md](ATTACKS.md). One malicious company can
pull cold chain from AUC 0.919 to 0.588. With all defences on, the loss was at most 0.006 in every case tested.

The defences are the settings from step 4: *validation gate*, *after a rejection* and *size limit*. If the retry leaves a company
out, the gate tab says *published without 1 update*.

---

## Part 4: the rest

### Step 13. Manage companies

**Do:** as `admin`, open **Companies** and register one. Its password is shown only once. The new company has no data on this
machine, so it can sign in but has no portal to open yet.

Then click an existing company. You see all its updates, and you can reset its password or disable the account.

### Step 14. The live demo

**Do:** open http://127.0.0.1:8000. Upload `company_A.csv`, `company_B.csv` and `company_C.csv` from `data/live_demo_samples/`,
then click *Start FedAvg training*. It takes a few seconds.

**What it shows:** the same method on files you upload yourself, with F1 score, precision and recall per company. Everything runs in one
program here, so this page explains the method but keeps nothing private. The federation on port 8100 is the real structure.

### Step 15. Ask an AI assistant (optional)

The MCP server lets an AI assistant that supports MCP score IoT traffic and explain the result. Setup: [mcp_server/README.md](../mcp_server/README.md).

---

## What is on each page

### Host console

| Page | Part | What it tells you |
|---|---|---|
| Overview | number tiles | companies, rounds, updates and trained rows in total |
| | Live federation network | who is sending or receiving right now |
| | domain cards | state of each domain; click to open it |
| | Latest local training | each company's gain from its latest training |
| | Published model quality | validation AUC of each domain, by round |
| | Company-reported quality | AUC on the companies' own data, by round |
| Domain: Overview | FedAvg topology | who has sent an update, and which model is current |
| | Round in progress | which companies are still missing |
| | Global model AUC per company | whether the shared model suits everybody |
| Domain: Rounds & updates | Update norm | how large each update is; outliers stand out |
| | Agreement with the aggregate | 1 = same direction as the others, below 0 = against them |
| | Contribution weight | each company's share in the average |
| | Local training loss | how well the model fits each company's normal data |
| | Global model movement | how far the model has moved from the start |
| | Layer-wise step | which parts of the model changed; with personalised models, the decoder stays at 0 |
| | Participation heatmap | who took part when, and with what AUC |
| | Pairwise update similarity | which companies learn alike |
| | Round history | all details, and a download of every model |
| Domain: Validation gate | chart and decisions | every published or rejected model, with the reason |
| Domain: Base model | model card, training curves | how the starting model was built |
| | Offline check | an earlier experiment with a fully shared model, not live data |
| Company page | charts and table | one company's updates over time |
| Companies | form and list | register companies and see their status |
| Activity log | list | sign-ins, updates, merges, rejections and setting changes |

### Company portal

| Part | What it tells you |
|---|---|
| Green banner | what never leaves this machine |
| Autopilot | run one round, or join every round |
| Privacy protection | strength, planned rounds and used budget |
| This round | the four steps and which one is next |
| 1 Get the domain model | which model you hold and what it was trained on |
| 2 Prepare your local data | rows for training and testing, types of faults |
| 3 Train on your machine | chosen settings, before/after, loss, ROC curve, score distribution |
| 4 Send the update | what is sent, what is not, secure aggregation status |
| Federation link | your place in the current round |
| My rounds | quality of each model you received, and your weight in the merge |
| Upload log | everything you have sent |

## Where to find each feature

| Feature | Where | Step |
|---|---|---|
| Separate roles | sign-in page | 1, 5 |
| First-visit guide | *Guide* in both dashboards | 1 |
| Several domains | host overview | 2 |
| Pre-trained base model | domain, *Base model* | 3 |
| Automatic settings | portal, step 3 | 6 |
| Averaging with capped weights (FedAvg) | *Contribution weight per round* | 3 |
| FedProx | portal, step 3, *Advanced* (cold chain uses it) | – |
| Autopilot | top of the portal | 8 |
| Validation gate | domain, *Validation gate* | 9 |
| Personalised models | domain settings; portal, steps 1 and 3 | 6, 9 |
| Secure aggregation | domain settings; portal, step 4 | 10 |
| Differential privacy | portal, *Privacy protection* | 11 |
| Size limit, retry without one company | domain settings | 4, 12 |
| Synthetic companies | companies marked *synthetic* | 2 |
| Live demo with CSV upload | port 8000 | 14 |

What each feature can and cannot do: [FEATURES.md](FEATURES.md).

## 10-minute version for an audience

Separate terminals show best that host and companies are different programs. Only one demo can run at a time, so stop the first one
with Ctrl-C.

```bash
python run.py admin              # terminal 1; two updates complete a round
python run.py company st-marys   # terminal 2
python run.py company cityheart  # terminal 3
```

| Minute | Show | Say |
|---|---|---|
| 0–1 | the three terminals | "One host and two hospitals. Each hospital's data stays in its own program." |
| 1–3 | host overview, Healthcare | "The host sees who takes part and how good the model is, but no patient data." |
| 3–6 | St. Mary's, one round by hand | "The settings are picked automatically. This list shows exactly what is sent." |
| 6–7 | CityHeart, autopilot | "The same with one click. The second update completes the round." |
| 7–9 | step 9: personalised models off, then on | "The host rejects a worse model. Personalised models fix the cause." |
| 9–10 | [ATTACKS.md](ATTACKS.md), [PRIVACY.md](PRIVACY.md) | "We measured what one attacker can do, and what privacy costs." |

This keeps the rounds of an earlier demo. For a clean start, run `python run.py --fresh` beforehand and stop it when it is ready.

**Questions you may get:**
- *Is the data real?* Yes, four public datasets. The company names are invented. Cold chain faults are simulated in real
  recordings, and companies marked *synthetic* use generated data.
- *Is sharing better than training alone?* Only slightly at best here. On healthcare, training alone still scores a little higher (0.817
  against 0.812). There are only three real companies per domain.
- *Can the host learn something from an update?* In principle yes. That is what secure aggregation and the privacy budget are for.

## If something goes wrong

| Problem | Solution |
|---|---|
| "The portal is not running" | start it with `python run.py company <id>`, then sign in again |
| Port already in use | another demo is still running; stop it with Ctrl-C |
| A round does not finish | *Round in progress* on the domain page shows who is missing. Lower the minimum, or click *Aggregate now* |
| A secure round waits for a company that is offline | click *Restart round without missing companies* |
| "Privacy budget used up" | click *Turn off* in *Privacy protection* |
| Signed out after a restart | normal, sign in again |
| Password does not work | `--fresh` creates new ones; see `data/demo_credentials.json` |
