# 11 · The operator layer (P7)

## 1. The idea

A hospital triage nurse doesn't diagnose. They write down *why* a patient
should be seen soon ("fever 39 °C, rising"), follow a fixed procedure, and log
every step with a timestamp. MAG_NULL's operator layer does the same for
contacts: a **transparent risk score** whose every term is shown, a few
**alert rules**, an **allowlist** for known friendly emitters, a **workflow**
with an action log, and **evidence** that can be checked later.

## 2. Why this stage exists

- A detection isn't a decision. An operator needs to prioritise, record what
  they did, and hand over evidence.
- A black-box "threat score" can't be explained or audited. Here every point of
  the score is traceable to a measurement.

## 3. Step by step

### 3a. Transparent risk score (`magnull/ops/risk.py`)

The score is a weighted sum of six named terms, each a value in [0, 1] from the
contact's own measurements. The weights sum to 1 and the score is shown out of
100. The weights are **illustrative**, not calibrated against any incident data,
and the score is **not a classification** (module docstring).

| Term | Weight | Value is 1 when… |
|---|---|---|
| drone_like_waveform | 0.30 | waveform is `narrowband_hopper` or `wideband_ofdm` |
| hop_regularity | 0.15 | hop-profile stability is 1 |
| persistence | 0.15 | heard for 10 s (`PERSISTENCE_FULL_S`) |
| rising_power | 0.15 | peak power rising at 20 dB/s (`RISE_FULL_DB_PER_S`) |
| signal_strength | 0.10 | median SNR 30 dB (`SNR_FULL_DB`) |
| swarm_context | 0.15 | part of a current swarm group |

**Worked example**: C-0001 after 0.3 s (trace: `8_risk.contacts`):

| Term | Value × weight | Points |
|---|---|---|
| drone_like_waveform | 1.0 × 0.30 | 30.0 |
| hop_regularity | 1.0 × 0.15 | 15.0 |
| persistence | 0.03 × 0.15 | 0.4 |
| rising_power | 0.054 × 0.15 | 0.8 |
| signal_strength | 0.491 × 0.10 | 4.9 |
| swarm_context | 0.0 × 0.15 | 0.0 |
| **Score** | | **51.2** |

The oven contact C-0002 scores 19.2 because it is not drone-like
(drone_like_waveform 0). The trace sets swarm_context to 0 because it runs the
score outside the ops service. In the console, the same kind of contact on the
5-drone scene shows 66 with swarm context 15.0 (inspector screenshot).

An **allowlisted** contact scores 0, and the reason is shown.

### 3b. Alert rules (`magnull/ops/rules.py`, thresholds illustrative)

- **Swarm**: when at least 3 drone-like contacts are confirmed at once
  (`SWARM_MIN_CONTACTS`), ONE grouped alert is raised. It is raised again only
  if the group grows. The overview screenshot shows one: "7 drone-link-like
  contacts confirmed at once".
- **RF silence after rising power**: a contact whose power was rising
  (≥ 3 dB/s) and then goes quiet. This is a **heuristic**, not evidence of
  intent (module docstring).
- Tracker alerts from part 09: new confirmed, quiet, lost, hop-profile change.

### 3c. Fingerprint allowlist

Entries match a contact by **RF fingerprint** (band, hop interval, bandwidth),
never by serial number or identity, which a passive system cannot see. Alerts
for matching contacts are suppressed and recorded as such (`Fingerprint`;
`suppressed` column in the alerts table).

### 3d. Workflow (`magnull/ops/workflow.py`)

```
NEW -> ACKNOWLEDGED -> CLASSIFIED -> DISPOSITION -> CLOSED   (reopen -> ACKNOWLEDGED)
```

- **Classification is the operator's judgement** (friendly / unknown /
  suspicious), never the pipeline's.
- **Disposition** uses the three response tiers in CISA's UAS guidance for
  critical infrastructure, named here `benign-log`, `suspicious-monitor` and
  `report` (to law enforcement) (module docstring).
- Every action is logged with a wall-clock time and an optional note, and
  nothing is ever deleted. An action that isn't allowed from the current state
  raises `WorkflowError`.

### 3e. Storage, evidence, history, export

- **SQLite** at `data/magnull.db` (gitignored), with tables for sessions,
  contacts, contact snapshots (one per contact per second of stream time),
  bursts, alerts, actions, evidence and allowlist (`magnull/ops/store.py`).
- **Evidence**: when an alert fires, the IQ from ±0.02 s around it is
  written as a SigMF `ci16_le` pair under `data/evidence/`. The **SHA-256** of
  the data file goes into both the `.sigmf-meta` file and the evidence table, so
  anyone can re-hash the file later and compare. Saves are rate-limited to one
  per contact per 10 s and at most 100 files (`EvidenceRecorder` defaults).
- **History** slider and **export** to CSV/JSON (part 10).

## 4. Where it lives in the code

- `magnull/ops/risk.py`: `WEIGHTS`, `Term`, `risk_score`, `power_slope_db_per_s`
- `magnull/ops/rules.py`: `Fingerprint`, `RuleState`, `swarm_group`, `apply_rules`
- `magnull/ops/workflow.py`: `STATES`, `ACTIONS`, `ContactWorkflow`, `WorkflowError`
- `magnull/ops/store.py`: `Store`, `SCHEMA`, `EXPORTABLE`
- `magnull/ops/evidence.py`: `IqRing`, `EvidenceRecorder`, `write_sigmf_ci16`, `sha256_file`
- `magnull/ops/service.py`: `Operations`, which ties them together for the API

## 5. Screenshots

![Inspector with risk terms](img/inspector.png)
*Risk panel in the inspector (**simulated**): 66/100, with each term's value,
weight and points. Its heading reads "transparent, illustrative weights", and
the text says "not a classification".*

![Workflow after Acknowledge](img/workflow_log.png)
*Workflow (**simulated**): state buttons, note field, operator classification,
CISA-tier disposition, allowlist by RF fingerprint, and the action log line.*

## 6. What can go wrong / measured limits

- **The weights are not calibrated.** A score of 66 means "more of the listed
  properties", not a probability of anything.
- **Swarm and RF-silence rules are heuristics** with illustrative thresholds.
  Ten unrelated hoppers in one band would also raise a swarm alert.
- **A fingerprint can be shared.** Two different devices with the same band,
  hop interval and bandwidth would both match an allowlist entry.

## 7. Check yourself

1. **Q: Is the risk score a probability that the contact is a drone?**
   A: No. It is a weighted sum of shown terms with illustrative weights, a
   prompt for attention and not a classification.
2. **Q: Who sets the classification in the workflow?**
   A: The operator. The pipeline never does.
3. **Q: What makes a saved clip "evidence" rather than a picture?**
   A: It is the raw IQ in a standard format (SigMF) with a SHA-256 hash stored
   alongside it and in the database, so anyone can verify it wasn't altered.
