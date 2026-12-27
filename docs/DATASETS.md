# Domains, datasets and leakage controls

Every domain uses a **real, public** dataset and has its own base model. All companies in a domain share
one feature schema and therefore receive the same base model; companies in different domains never share a model.
The partition (who owns which data) is in [`fedplatform/registry.py`](../fedplatform/registry.py).
Company names are fictional; the data assigned to them is real.

| Domain | Dataset | Entity | Platform (base model) | Companies | Download |
|---|---|---|---|---|---|
| `cold_chain` | ULT freezers, Danish National Biobank (Scientific Data 2023, CC BY 4.0) | freezer (Revco UxF70086V, -80 °C) | 4 freezers without service faults | BioVault North, PharmaCold East, LabFreeze West (2 freezers each) | ~1 GB (10 freezers read out of the 9.8 GB figshare zip with HTTP range requests) |
| `industrial_pumps` | SKAB, Skoltech Anomaly Benchmark (GPL-3.0) | experiment run | 5 runs covering the 3 operating regimes (normal parts only) | AquaFlow Plant 1, AquaFlow Plant 2, HydroTech Systems | 3 MB |
| `iot_security` | N-BaIoT, UCI 442 (CC BY 4.0) | IoT device | 3 devices | SmartHome Co, SecureCam Inc, HomeGuard (2 devices each) | ~1.8 GB zip |
| `healthcare_ecg` | MIT-BIH Arrhythmia, PhysioNet (ODC-By) | patient (record) | 22 DS1 patients (de Chazal inter-patient protocol) | St. Mary's Cardiology, CityHeart Clinic, Riverside Hospital (DS2 patients) | 77 MB |

## What a row is and what "anomaly" means

| Domain | Row | Features | Anomaly label |
|---|---|---|---|
| cold chain | 1 hour of 1-minute readings | 9 refrigeration-cycle temperatures + mains voltage × (mean, std, min, max, slope, mean abs diff) + compressor-1/2 duty cycle + door-open fraction = 63 | **simulated**: 4% of the real held-out hours get an injected, physically motivated fault (door left open, refrigerant leak, compressor failure, condenser fouling, stuck probe, power disturbance). Hours within 45 days of a service visit are not used. A second, noisier check uses real service-report dates (the 14 days before a visit). |
| pumps | 20 s of 1 Hz readings, minus the run's first-minute baseline | 8 sensors × 6 statistics = 48 | majority of the window's rows labelled anomalous by the SKAB experimenters |
| IoT | one traffic-statistics vector | the dataset's 115 features | row comes from a botnet attack capture (BASHLITE / Mirai) |
| ECG | one heartbeat | 78 band-passed MLII samples around the R peak + 4 RR-interval features = 82 | cardiologist annotation in AAMI class S, V or F |

All models are trained on **normal rows only** (anomaly detection by reconstruction error), so attack/fault
types are never seen in training, and label skew between companies cannot leak into the model.

## Leakage controls (checked by `scripts/audit_leakage.py` → [LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md))

1. **Entity-disjoint owners.** No freezer, run, device or patient belongs to two owners. The platform's base data
   and every company's data are physically separate folders (`data/platform/…`, `data/companies/…`).
2. **Train before test.**
   - cold chain: training/validation hours end before 2021-01-01, test hours start 2021-01-08 (one-week gap).
     The base freezers also use only pre-2021 data, so no model ever trains on the test period.
   - IoT: benign traffic split in contiguous blocks in recorded order (60% train | gap | 10% val | gap | 26% test),
     never randomly — neighbouring rows are damped-window statistics and nearly identical.
   - pumps: a run is entirely train, validation or test (split per experiment group, in recorded order).
   - ECG: test patients are different people from training patients, inside every hospital and versus the base.
3. **No window straddles a split**; overlapping (stride-5) windows are only used inside training runs.
4. **Scaler and threshold fitted on the owner's own training/validation normals only**, never on test data,
   and never shared with the host.
5. **Duplicates removed.** N-BaIoT's BASHLITE tcp/udp captures hold ~20 distinct rows per 20,000: exact
   duplicate rows are removed inside the test set, and any test row identical to a training row is dropped.
   The audit also checks for exact overlap between the platform's base training rows and every company's test rows.
6. **No label-like features** (no state/event/fault/attack columns among the features).

## Honest caveats

- **Cold-chain test faults are simulated**, so its AUC says how well those patterns are found, not how well real failures
  are. On the real service-report dates (day resolution, true onset unknown) the results are much weaker for two of the three
  companies, about 0.35 to 0.7 AUC; see BASE_MODELS.md.
- **SKAB is one physical testbed.** The three "pump companies" are partitions of its experiment runs, not
  separate plants. An untrained autoencoder over locally standardised windows already scores >0.95 AUC on the
  valve1 runs, so this domain shows the platform mechanics more than the value of learning.
- **ECG uses annotated R-peak positions** to cut beats (standard for this benchmark); a deployment would use a QRS detector.
  With the whole model shared, federated rounds do not beat the base model on these hospitals (mean AUC 0.792); keeping the
  decoder at each hospital does (0.812, see PERSONALISATION.md).
- Results are from a single base-model seed; the company comparisons use 3 seeds for local training.

## Reproduce

```powershell
python scripts/setup_data.py            # download + partition + featurize (all domains)
python scripts/audit_leakage.py         # writes docs/LEAKAGE_AUDIT.md, exits 1 on any failure
python scripts/train_base_models.py     # writes models/base/*.npz|json and docs/BASE_MODELS.md
```
