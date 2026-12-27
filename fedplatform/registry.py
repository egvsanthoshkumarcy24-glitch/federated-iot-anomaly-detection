"""Domains of the federation, the REAL public dataset behind each one, and who owns which data.

Every domain has
  * a BASE partition: data the platform (host) owns and uses to pre-train the domain's base model;
  * several COMPANY partitions: data that stays on that company's machine and is only ever used there.

Leakage rules enforced by `fedplatform.datasets.audit` (see docs/DATASETS.md):
  1. Entity-disjoint: no freezer / pump run / IoT device / patient appears in two partitions.
  2. Time-ordered inside a company: training windows come strictly before test windows (where time exists).
  3. Windows never straddle a split boundary; scalers and thresholds are fitted on training normals only.
  4. Labels are never features, and the label definition does not read the feature columns.
  5. Exact-duplicate feature rows are removed from test if they also occur in train (N-BaIoT has many).

Company names are fictional. The data assigned to them is real.
"""
from __future__ import annotations

DOMAINS: dict[str, dict] = {
    "cold_chain": {
        "title": "Cold chain / biobank freezers",
        "summary": "Ultra-low-temperature (-80 C) freezers. Detect developing faults (refrigerant leaks, compressor failures, "
                   "electrical faults) from 1-minute refrigeration-cycle temperatures.",
        "dataset": "ULT freezer dataset, Danish National Biobank (Huang et al., Scientific Data 10:888, 2023), CC BY 4.0",
        "dataset_url": "https://doi.org/10.6084/m9.figshare.c.6805332.v1",
        "entity": "freezer",
        "window": "1 hour of 1-minute readings",
        "anomaly_definition": "TEST labels: 4% of the company's real held-out hours carry an injected, physically "
                              "motivated fault (door left open, refrigerant leak, 2nd-stage compressor failure, "
                              "condenser fouling, stuck cabinet probe, power disturbance). Secondary check: real "
                              "service-report fault windows (14 days before the service date; approximate labels). "
                              "Training uses only real hours more than 45 days from any service visit.",
        "model": {"hidden": 64, "latent": 12},
        "base": ["806016", "806019", "806021", "806027"],
        "companies": {
            "biovault-north": {"name": "BioVault North", "entities": ["806017", "806018"]},
            "pharmacold-east": {"name": "PharmaCold East", "entities": ["806026", "806031"]},
            "labfreeze-west": {"name": "LabFreeze West", "entities": ["806276", "806279"]},
        },
    },
    "industrial_pumps": {
        "title": "Industrial pumps / process control",
        "summary": "Water-circulation pump testbed with 8 sensors (vibration, current, pressure, temperature, flow). "
                   "Detect valve faults, cavitation, rotor imbalance and sensor faults.",
        "dataset": "SKAB - Skoltech Anomaly Benchmark (Katser & Kozitsin, 2020), GPL-3.0",
        "dataset_url": "https://github.com/waico/SKAB",
        "entity": "experiment run (one CSV file)",
        "window": "20 seconds of 1 Hz readings, minus the run's first-minute (warm-up) baseline",
        "anomaly_definition": "majority of the window's rows carry SKAB's own 'anomaly' = 1 label (set by the experimenters "
                              "when they induced the fault).",
        "model": {"hidden": 48, "latent": 10},
        # base: one or more runs from each operating regime (flow ~125, ~32 and ~76 L/min), normal parts only
        "base": ["anomaly-free/anomaly-free", "valve1/0", "valve1/1", "other/1", "other/5"],
        "companies": {
            "aquaflow-plant1": {"name": "AquaFlow Plant 1", "entities": [f"valve1/{i}" for i in range(2, 9)]},
            "aquaflow-plant2": {"name": "AquaFlow Plant 2", "entities": [f"valve1/{i}" for i in range(9, 16)]},
            "hydrotech": {"name": "HydroTech Systems", "entities": [f"valve2/{i}" for i in range(4)]
                          + [f"other/{i}" for i in (2, 3, 4)] + [f"other/{i}" for i in range(6, 15)]},
        },
    },
    "iot_security": {
        "title": "IoT network security",
        "summary": "Traffic statistics of commercial IoT devices. Detect Mirai / BASHLITE botnet traffic.",
        "dataset": "N-BaIoT (Meidan et al., 2018), UCI Machine Learning Repository, CC BY 4.0",
        "dataset_url": "https://archive.ics.uci.edu/dataset/442",
        "entity": "IoT device",
        "window": "one 115-feature traffic-statistics vector (dataset's own windows)",
        "anomaly_definition": "row comes from a botnet-attack capture file (dataset's own file-level label).",
        "model": {"hidden": 64, "latent": 12},
        "base": ["Ennio_Doorbell", "Samsung_SNH_1011_N_Webcam", "Provision_PT_737E_Security_Camera"],
        "companies": {
            "smarthome-co": {"name": "SmartHome Co", "entities": ["Danmini_Doorbell", "Ecobee_Thermostat"]},
            "securecam-inc": {"name": "SecureCam Inc", "entities": ["Philips_B120N10_Baby_Monitor",
                                                                     "Provision_PT_838_Security_Camera"]},
            "homeguard": {"name": "HomeGuard", "entities": ["SimpleHome_XCS7_1002_WHT_Security_Camera",
                                                            "SimpleHome_XCS7_1003_WHT_Security_Camera"]},
        },
    },
    "healthcare_ecg": {
        "title": "Healthcare / cardiac monitoring",
        "summary": "Single-lead ECG heartbeats. Detect arrhythmic beats (supraventricular, ventricular, fusion) "
                   "in patients the model has never seen.",
        "dataset": "MIT-BIH Arrhythmia Database (Moody & Mark, 2001), PhysioNet, ODC-By",
        "dataset_url": "https://physionet.org/content/mitdb/1.0.0/",
        "entity": "patient (one record)",
        "window": "one heartbeat: 0.25 s before to 0.40 s after the R peak, plus RR-interval features",
        "anomaly_definition": "beat annotated by cardiologists as an AAMI S, V or F class beat. Normal = AAMI N class "
                              "(N, L, R, e, j). Unclassifiable (Q) beats are dropped; paced records are excluded.",
        "model": {"hidden": 64, "latent": 12},
        # Hospitals differ in what a normal beat looks like, so the decoder stays at each hospital and only the encoder
        # is shared. Measured in docs/PERSONALISATION.md; the other domains gain nothing from it.
        "personal": {"layers": "dec.", "lr": 1e-3},
        # de Chazal et al. (2004) DS1 = platform base data; DS2 = hospitals (inter-patient protocol)
        "base": ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
                 "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"],
        # test_entities: the hospital's held-out patients (never trained on). Picked so each hospital's test set
        # holds both supraventricular and ventricular arrhythmias; train patients contribute NORMAL beats only.
        "companies": {
            "st-marys": {"name": "St. Mary's Cardiology", "entities": ["100", "103", "105", "111", "113", "200", "232"],
                         "test_entities": ["113", "200", "232"]},
            "cityheart": {"name": "CityHeart Clinic", "entities": ["117", "121", "123", "202", "210", "212", "213"],
                          "test_entities": ["202", "210", "213"]},
            "riverside": {"name": "Riverside Hospital", "entities": ["214", "219", "221", "222", "228", "231", "233", "234"],
                          "test_entities": ["219", "222", "233"]},
        },
    },
}


def company_index() -> dict[str, dict]:
    """company_id -> {name, domain, entities}."""
    return {cid: {**c, "domain": d} for d, spec in DOMAINS.items() for cid, c in spec["companies"].items()}


def check_disjoint() -> None:
    """Rule 1: raise if any entity is assigned to two owners within a domain."""
    for d, spec in DOMAINS.items():
        seen: dict[str, str] = {e: "base" for e in spec["base"]}
        for cid, c in spec["companies"].items():
            for e in c["entities"]:
                if e in seen:
                    raise AssertionError(f"{d}: entity {e} assigned to both {seen[e]} and {cid}")
                seen[e] = cid
