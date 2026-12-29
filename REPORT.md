# Can a Car Tell It Is Being Hacked?

Sameer Khan

## 1. Question

Control units in a car talk over the CAN bus. Every message carries an ID that says what it is about, but nothing proves who sent it, so any unit that can write to the bus can pretend to be another. A detector can learn what normal driving looks like and raise an alarm when something differs. If it cries wolf, it gets switched off. I therefore fix the number of false alarms per hour first and then ask:

- **RQ1:** How many attack recordings does each method catch at 1, 5 and 20 false alarms per hour?
- **RQ2:** Which attack types slip past, and why?
- **RQ3:** What does each method lose when a fabrication attack is replaced by its masquerade version?

This is an empirical study of simple detectors on a public dataset. It is not a new method, and it does not attack any vehicle.

## 2. Setup

**Data.** ROAD (Verma et al., 2020) has 12 recordings of normal driving (2.98 hours of complete windows) and 33 attack recordings, all from one car. I report three groups separately:

- **Injected (16):** 3 fuzzing and 13 fabrication recordings. The attacker's messages come on top of the real ones.
- **Masquerade (13):** the same 13 fabrication recordings with the real messages of the attacked ID removed. They are not independent examples.
- **Accelerator (4):** the car is already compromised and no message is injected. The whole recording counts as under attack.

Single messages are not labelled. A message counts as injected if it lies in the attack interval and matches the injected ID and data.

**Windows.** Each recording is cut into 1-second windows. For every ID a window holds the message count, the mean and spread of the gaps, and for each data byte how often and how far it changed.

**Methods.** (1) *Timing rule:* the largest deviation of any ID from its usual message count, in units of its usual range. (2) *Autoencoder:* fully connected, 256-32-256, on all window features. The score is the largest rebuilding error of any single ID. There was no hyperparameter search. (3) *Combined:* an alarm if either one fires, with one shared budget.

**Evaluation.** In each of 12 rotations one normal recording is held out and the detectors train on the other 11. The threshold comes from the scores of those 11, each scored by the rotation that had held it out. False alarms are counted on the held-out recording. Every flagged window counts as one false alarm. An attack is caught if at least one window with an injected message raises an alarm, and the delay runs from the start of the injection to the end of that window.

**Uncertainty.** The unit is the recording and not the window, because neighbouring windows are almost identical. A recording counts as caught if at least half of the rotations catch it. Shares have 95% Wilson intervals, methods are compared on the same recordings with an exact McNemar test, and false-alarm rates have a 95% bootstrap interval over the 12 normal recordings.

## 3. Results

### RQ1: How many attacks are caught?

| Method | Budget per hour | Measured per hour | Injected | Masquerade | Accelerator |
|---|---|---|---|---|---|
| Timing rule | 1 | 0.0 | 15/16 (72 to 99%) | 1/13 (1 to 33%) | 1/4 (5 to 70%) |
| Timing rule | 5 | 5.0 | 16/16 (81 to 100%) | 1/13 (1 to 33%) | 2/4 (15 to 85%) |
| Timing rule | 20 | 21.2 | 16/16 (81 to 100%) | 1/13 (1 to 33%) | 2/4 (15 to 85%) |
| Autoencoder | 1 | 1.7 | 3/16 (7 to 43%) | 0/13 (0 to 23%) | 0/4 (0 to 49%) |
| Autoencoder | 5 | 7.7 | 6/16 (18 to 61%) | 0/13 (0 to 23%) | 0/4 (0 to 49%) |
| Autoencoder | 20 | 37.3 | 6/16 (18 to 61%) | 0/13 (0 to 23%) | 0/4 (0 to 49%) |
| Combined | 1 | 1.7 | 15/16 (72 to 99%) | 1/13 (1 to 33%) | 1/4 (5 to 70%) |
| Combined | 5 | 7.4 | 16/16 (81 to 100%) | 1/13 (1 to 33%) | 1/4 (5 to 70%) |
| Combined | 20 | 38.6 | 16/16 (81 to 100%) | 1/13 (1 to 33%) | 2/4 (15 to 85%) |

![False alarms per hour against attacks caught](figures/tradeoff.png)

The figures show the share averaged over the rotations, so a value there can lie between two counts.

**Timing rule against autoencoder.** On injected attacks the timing rule caught 12 recordings that the autoencoder missed at budget 1, and 10 at budgets 5 and 20. The reverse never happened (p < 0.001 and p = 0.002). On masquerade and accelerator recordings every difference between methods is within chance. The combined detector caught no recording that the timing rule missed.

**Speed.** When the timing rule caught an injected attack, the median delay was about 0.6 seconds.

**False alarms vary strongly between drives.** The average hides this:

| Method | Budget | Measured (95% interval) | Drives with no false alarm | Worst drive |
|---|---|---|---|---|
| Timing rule | 1 | 0.0 (see limitations) | 12 of 12 | none |
| Timing rule | 5 | 5.0 (1.3 to 10.6) | 7 of 12 | 20.1 per hour |
| Timing rule | 20 | 21.2 (8.2 to 28.2) | 6 of 12 | 47.4 per hour |
| Autoencoder | 1 | 1.7 (0.0 to 2.9) | 10 of 12 | 3.8 per hour |
| Autoencoder | 5 | 7.7 (0.7 to 13.9) | 8 of 12 | 18.2 per hour |
| Autoencoder | 20 | 37.3 (3.5 to 66.9) | 7 of 12 | 89.9 per hour |

### RQ2: What slips past, and why?

![Attacks caught by type and method](figures/heatmap.png)

**Masquerade.** The real messages are gone, so the rate is normal and a timing rule has nothing to see. The only catch, `max_speedometer_attack_1_masquerade`, did not come from the forged ID: ID 0x280 rose from its usual 5 to 25 messages per second during the attack. This looks like a side effect in the car, but the data does not show the cause.

**Coolant temperature at the tightest budget.** This is the one injected attack the timing rule missed at budget 1. The ID normally sends only 10 messages per second. Doubling it gives a deviation of 11, just below the largest value in normal driving, 12.

**Most fabrication attacks, for the autoencoder.** It does react to them: the median error on the attacked ID is 11 to 33, while a typical normal window scores 0.22. But rare normal windows reach 45, so a threshold that respects the budget lies above most attacks. Of its 111 false alarms at budget 20, 94 came from the long road drive. When that drive is held out, the model has seen only 8 minutes of road driving.

**Accelerator.** In `accelerator_attack_drive_2`, ID 0x033 sends 282 messages in the first second and not the usual 100. With four recordings this says little.

### RQ3: What happens when the attacker hides the timing?

Each fabrication recording is paired with the masquerade recording made from it. The metadata confirms the same ID, data and interval for all 13 pairs. Detector and threshold are the same on both sides.

**Expectation.** The timing rule should lose the most, because masquerade removes the extra messages. This was written into the plan after the first results were known, so it is not a blind prediction.

| Method | Budget | Fabrication caught | Masquerade caught | Lost |
|---|---|---|---|---|
| Timing rule | 1 | 12 of 13 | 1 of 13 | 11 |
| Timing rule | 5 and 20 | 13 of 13 | 1 of 13 | 12 |
| Autoencoder | 1 | 0 of 13 | 0 of 13 | 0 |
| Autoencoder | 5 and 20 | 3 of 13 | 0 of 13 | 3 |
| Combined | 1 | 12 of 13 | 1 of 13 | 11 |
| Combined | 5 and 20 | 13 of 13 | 1 of 13 | 12 |

The timing rule did lose the most. The autoencoder lost less only because it had little to lose. Per pair, at a budget of 5 per hour, with seconds until the first alarm:

| Pair | Timing: fabrication | Timing: masquerade | Autoencoder: fabrication | Autoencoder: masquerade |
|---|---|---|---|---|
| Correlated signals 1 | 0.8 s | missed | 0.8 s | missed |
| Correlated signals 2 | 0.2 s | missed | 1.2 s | missed |
| Correlated signals 3 | 0.7 s | missed | 1.7 s | missed |
| Coolant temperature | 1.0 s | missed | missed | missed |
| Speedometer 1 | 1.0 s | 1.0 s | missed | missed |
| Speedometer 2 | 1.0 s | missed | missed | missed |
| Speedometer 3 | 0.5 s | missed | missed | missed |
| Reverse light off 1 | 0.4 s | missed | missed | missed |
| Reverse light off 2 | 0.8 s | missed | missed | missed |
| Reverse light off 3 | 0.5 s | missed | missed | missed |
| Reverse light on 1 | 1.1 s | missed | missed | missed |
| Reverse light on 2 | 0.6 s | missed | missed | missed |
| Reverse light on 3 | 0.9 s | missed | missed | missed |

All budgets and the combined detector are in `results/pairs.csv`.

**What drives the autoencoder.** The table splits the error behind its highest score in each recording by feature group. Most of these scores stayed below the threshold, so this explains the score and not always an alarm.

| Fabrication | Counts | Gaps | Data bytes |
|---|---|---|---|
| Correlated signals (3) | 16% | 0% | 84% |
| Coolant temperature (1) | 31% | 9% | 60% |
| Speedometer (3) | 33% | 0% | 67% |
| Reverse light on and off (6) | 47 to 48% | 0% | 52 to 53% |

The data bytes lead in every fabrication recording, because real and forged messages alternate and the bytes jump back and forth. Masquerade removes exactly this jumping. In all 13 masquerade recordings the highest score then belongs to another ID and not to the forged one. The split for each of them is in `results/explanations.csv`.

### Follow-up: checking the values

All methods above ignore whether a value makes sense. After seeing the results I added two checks: *never seen* flags byte values that did not occur in training, and *relations* predicts each ID's bytes from all other IDs and flags disagreement. Because I already knew which attacks slip past, this is exploratory.

| Method | Budget | Measured per hour | Masquerade caught |
|---|---|---|---|
| Never seen and relations | 1 | 1.3 | 0.0% |
| Never seen and relations | 5 | 1.3 | 0.0% |
| Never seen and relations | 20 | 25.5 | 0.0% |
| The same plus the timing rule | 1 | 1.3 | 7.7% |
| The same plus the timing rule | 5 | 6.4 | 7.7% |
| The same plus the timing rule | 20 | 22.5 | 7.7% |

**They did not help.** The first version was swamped by bytes that differ harmlessly from drive to drive. I revised it once, using normal drives only, to trust such bytes less. It still caught nothing. Both versions are in `results/followup/`.

There is a trace of signal. In 6 of 13 masquerade recordings (speedometer and correlated signals) the relations score reaches 12 to 18 during the attack and stays below 1.5 before and after it. But 6 of the 12 normal drives reach 100 when held out, so no threshold within the budget can use it.

## 4. What I learned

**Reading the scores changed the results.** My first timing rule caught only 24.5% of injected attacks at budget 1. It missed IDs whose rate had doubled, the very thing it is built to find. The normal recordings showed why. Parts of the car fall silent in normal use, for example with the ignition off, and this inflated the standard deviation I had used as the yardstick. I now measure the usual range separately upwards and downwards, applied the same change to the autoencoder's inputs, and reran everything. The new values come from normal driving only, but I noticed the flaw because of the attack results, so the study is not fully blind. The earlier tables are in `results/first_run/`.

**The simple rule beat the neural network.** For attacks that add messages, counting is enough on this car. The autoencoder saw the attacks too, but it was also surprised by unusual normal driving.

**The rare normal windows decide the result.** The typical normal window is far from any attack. The threshold is set by the few strangest windows in three hours, and those depend on which drives were recorded.

**One caught masquerade is not masquerade detection.** The summary table shows 1 of 13. Only the per-ID scores show that the alarm came from a different ID.

## 5. Limitations

- One car, one dataset, one random seed, and 1 to 4 recordings per attack type.
- Masquerade attacks are simulated by deleting messages.
- Three hours of normal driving allow only 2 alarms at a budget of 1 per hour. Zero measured false alarms is still compatible with a true rate of about 1 per hour (95% upper bound).
- The timing rule was corrected, and the value checks were designed, after attack results had been seen.
- The thresholds of one rotation use scores from models that trained on that rotation's held-out recording. The held-out scores themselves are never used.
- The last incomplete window is dropped, so `fuzzing_attack_3` is judged on 0.18 seconds of its 0.65-second attack.

## 6. Next questions

- Does the trace of signal in the relations check become usable with more varied normal driving, especially on the road?
- Do decoded signals, such as speed or gear, separate masquerade from normal driving better than raw bytes under the same false-alarm budget?
- Can a detector recognise that it is in a kind of driving it has never seen, and say so, rather than raise an alarm?

## References

- Verma, Bridges, Iannacone, Hollifield, Moriano, Hespeler, Kay, Combs (2020). A Comprehensive Guide to CAN IDS Data & Introduction of the ROAD Dataset. arXiv:2012.14600. The dataset used here (CC BY 4.0, https://zenodo.org/records/10462796).
- Cho, Shin (2016). Fingerprinting Electronic Control Units for Vehicle Intrusion Detection. USENIX Security. Uses the intervals of periodic messages to identify the sender, a much finer use of timing than counting.
- Hanselmann, Strauss, Dormann, Ulmer (2019). CANet: An Unsupervised Intrusion Detection System for High Dimensional CAN Bus Data. arXiv:1906.02492. A neural network trained without attack labels.
- Moriano, Bridges, Iannacone (2022). Detecting CAN Masquerade Attacks with Signal Clustering Similarity. arXiv:2201.02665. Looks for masquerade in the correlations between decoded signals.
- Moriano, Hespeler, Li, Bridges (2024). Evaluating Lightweight Unsupervised Online IDS for Masquerade Attacks in CAN. arXiv:2406.13778. Compares four detectors on ROAD masquerade attacks and finds that none detects every attack type.

**What this study adds.** It reports every detection next to a false-alarm rate per hour measured on held-out drives, and it follows each fabrication attack into its masquerade version at an unchanged threshold.

Every number comes from the files in `results/`: `summary.csv`, `caught_intervals.csv`, `method_comparisons.csv`, `false_alarm_spread.csv`, `pairs.csv`, `pair_counts.csv`, `explanations.csv`, `normal_scores.csv`, `false_alarms_by_recording.csv`, `dataset.csv`, `first_run/` and `followup/`.
