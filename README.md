# Can a Car Tell It Is Being Hacked?

A small study of **intrusion detection on a car's internal network (the CAN bus)**. The detectors learn only what normal driving looks like. If they may raise only a few false alarms per hour, how many attacks do they catch, and which ones slip past?

A detector that cries wolf gets switched off, so false alarms per hour stand next to every detection number here. This is a defensive study on a public research dataset. It does not attack any vehicle.

## Main result

![False alarms per hour against attacks caught](figures/tradeoff.png)

Share of attack recordings caught, averaged over 12 train/test rotations. "Measured" is the false-alarm rate on normal recordings that were used neither for training nor for the threshold.

| Method | Budget per hour | Measured per hour | Injected (16) | Masquerade (13) | Accelerator (4) |
|---|---|---|---|---|---|
| Timing rule | 1 | 0.0 | 93.8% | 7.7% | 25.0% |
| Timing rule | 5 | 5.0 | 100.0% | 7.7% | 47.9% |
| Timing rule | 20 | 21.2 | 100.0% | 7.7% | 50.0% |
| Autoencoder | 1 | 1.7 | 20.3% | 0.0% | 0.0% |
| Autoencoder | 5 | 7.7 | 37.5% | 0.0% | 0.0% |
| Autoencoder | 20 | 37.3 | 38.0% | 0.0% | 8.3% |
| Combined | 1 | 1.7 | 93.8% | 7.7% | 25.0% |
| Combined | 5 | 7.4 | 97.9% | 7.7% | 25.0% |
| Combined | 20 | 38.6 | 100.0% | 7.7% | 50.0% |

- **Counting messages is enough for injected attacks.** The attacker's messages come on top of the real ones, so the ID arrives about twice as often. When the timing rule fires, the first alarm comes about 0.6 seconds after the attack starts (median).
- **Masquerade attacks slip past everything.** Here the real messages are removed, so the rate looks normal. The timing rule caught 1 of 13, and only through a side effect on another ID.
- **Hiding the timing defeats the timing rule.** At a budget of 5 per hour it caught all 13 fabrication attacks, but only 1 of their 13 masquerade versions at the same threshold.
- **The autoencoder did not help.** It was worse than the simple rule, it overshot its false-alarm budget, and combining the two was no better than the rule alone.
- **Checking the values did not help either.** Two extra checks, added after these results, caught no masquerade attack within the budget.

![Attacks caught by type and method](figures/heatmap.png)

The timing rule was corrected once, after a first run had already been scored on the attacks. See [what I learned](REPORT.md#4-what-i-learned). The full write-up is in [REPORT.md](REPORT.md).

## Data

[ROAD](https://zenodo.org/records/10462796) from Oak Ridge National Laboratory (CC BY 4.0, [arXiv:2012.14600](https://arxiv.org/abs/2012.14600)). `road.zip` holds 12 recordings of normal driving (about 3 hours, 10 on a dynamometer and 2 on the road) and 33 attack recordings (about 30 minutes), all from one car. Each recording is a candump text log, and a JSON file per folder gives its length and, for attacks, the injected ID, data and time interval. The archive also contains decoded signals, which are not used here.

| Group | Recordings | Content |
|---|---|---|
| Injected | 16 | 3 fuzzing, 13 fabrication: speedometer, coolant temperature, reverse light on and off, correlated signals |
| Masquerade | 13 | the same 13 fabrication recordings with the real messages removed, so not independent examples |
| Accelerator | 4 | the car is already compromised and no message is injected |

Single messages are not labelled. A message counts as injected if it lies in the interval and matches the injected ID and data.

## Design

| Part | Content |
|---|---|
| Windows | 1 second, no overlap |
| Timing rule | largest deviation of any ID from its usual message count |
| Autoencoder | message counts, gaps and byte changes per ID; score is the largest rebuilding error of any ID |
| Combined | alarm if either one fires, with one shared false-alarm budget |
| Split | leave one normal recording out, 12 rotations |
| Threshold | from normal recordings only, each scored by a model that did not train on it |

## Structure

```
src/car_intrusion/
  cli.py                  commands
  core/                   settings, environment record
  modules/
    dataset/              download, candump parser, metadata, message labels
    windows/              time windows, features per ID, scaling
    detectors/            timing rule, autoencoder
    evaluation/           splits, thresholds, detection metrics, the 12 rotations
    reporting/            tables, intervals, pairs, figures, which ID stands out
results/                  tables, env.txt, first_run/ from before the correction, followup/
figures/                  charts
tests/
```

## Run it

Python 3.11. The download is 557 MB and the unpacked logs take about 1.3 GB. After the download, everything takes about three minutes on an Apple M2 Pro.

```bash
pip install -r requirements.txt
./run_all.sh
```

Single steps: `PYTHONPATH=src python -m car_intrusion download | prepare | run | report | followup`

Tests: `pip install pytest && pytest`

Exact versions are in [results/env.txt](results/env.txt).

## Limits

- One car only.
- The masquerade attacks are simulated by deleting messages from the fabrication recordings.
- With about 3 hours of normal driving, the budget of 1 per hour is a rough estimate. Zero false alarms in 3 hours is still compatible with a true rate of about 1 per hour.
- There are only 1 to 4 recordings per attack type, so the 95% intervals are wide (see the report), and one fixed random seed.
