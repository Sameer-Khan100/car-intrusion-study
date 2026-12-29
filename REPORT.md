# Report: Can a Car Tell It Is Being Hacked?

## Question

A detector learns only normal driving. Under a fixed budget of false alarms per hour, how many attacks does it catch, how fast, and which ones slip past?

## Background

Control units in a car talk over the CAN bus. Every message carries an ID that says what it is about, but nothing proves who sent it. Any unit that can write to the bus can therefore send messages under another unit's ID.

## Data

ROAD has 12 normal recordings (2.98 hours of complete windows) and 33 attack recordings from one car. The derived labels agree with the metadata: in a fabrication recording such as `max_speedometer_attack_1`, the attacked ID runs at 100 messages per second before the attack and 200 during it. In the masquerade version it stays at 100.

Two groups are always reported apart from the rest:

- **Masquerade** recordings are edited copies of the fabrication recordings and not new examples.
- **Accelerator** recordings contain no injected messages. The whole recording counts as under attack, so chance hits are more likely than in the short attacks.

## Method

**Windows.** Each recording is cut into 1-second windows. The incomplete last window is dropped. For every ID a window holds the message count, the mean and spread of the gaps, and for each data byte how often and how far it changed.

**Timing rule.** Each ID's count is compared with its median in normal driving, in units of its usual range (1st to 99th percentile, at least one message). The score is the largest deviation of any ID. Messages with an ID never seen in training count as deviations.

**Autoencoder.** Fully connected, 256-32-256, 60 epochs, trained on the same scaled features. The score is the largest mean squared error of any single ID. There was no hyperparameter search.

**Combined.** Both detectors get the same number of alarms on the normal scores, raised until the windows flagged by either one use up the shared budget.

**Evaluation.** In each of 12 rotations one normal recording is held out. The detectors train on the other 11. The threshold comes from the scores of those 11, each scored by the rotation that had held it out. False alarms are counted on the held-out recording, and the same detector and threshold are applied to all attacks. Every flagged window counts as one false alarm, even when several are adjacent. An attack is caught if at least one window with an injected message raises an alarm. The delay runs from the start of the injection to the end of that window.

**Chance.** Random alarms also hit attacks now and then. `results/summary.csv` gives that chance for every row.

## Results

All numbers are in `results/summary.csv`, `results/by_attack.csv` and `results/false_alarms_by_recording.csv`.

| Method | Budget | Measured | Injected caught | Chance | Median delay |
|---|---|---|---|---|---|
| Timing rule | 1 | 0.0 | 93.8% | 0.6% | 0.63 s |
| Timing rule | 5 | 5.0 | 100.0% | 2.8% | 0.63 s |
| Timing rule | 20 | 21.2 | 100.0% | 10.5% | 0.61 s |
| Autoencoder | 1 | 1.7 | 20.3% | 0.6% | 0.38 s |
| Autoencoder | 5 | 7.7 | 37.5% | 2.8% | 0.66 s |
| Autoencoder | 20 | 37.3 | 38.0% | 10.5% | 0.63 s |
| Combined | 1 | 1.7 | 93.8% | 0.6% | 0.63 s |
| Combined | 5 | 7.4 | 97.9% | 2.8% | 0.63 s |
| Combined | 20 | 38.6 | 100.0% | 10.5% | 0.61 s |

Delays cover only the attacks that were caught, so the autoencoder's short delay at budget 1 mostly reflects fuzzing.

### Injected attacks: the simple rule wins

The attacker's messages are added to the real ones. The attacked ID then arrives about twice as often, a rate that this car does not reach in normal use. At 1 false alarm per hour the rule missed only the coolant attack. That ID normally sends 10 messages per second, so doubling it gives a deviation of 11, just below the largest value in normal driving, 12.

### Masquerade: almost everything slips past

With the real messages removed, the rate is normal and nothing is left for a timing rule to see. The one catch, `max_speedometer_attack_1_masquerade`, did not come from the forged ID. ID 0x280 rose from its usual 5 to 25 messages per second during the attack. This looks like a side effect in the car, but the data does not show the cause.

The autoencoder was meant to close this gap and caught none. Its error on the forged ID stayed between 0.003 and 0.27 (`results/explanations.csv`), about as low as in normal driving. The features describe how bytes *change*. A byte held at a false value simply does not change, and that is also common in normal driving. The features never see that the value itself is wrong, or that it disagrees with other signals.

### Why the autoencoder is weak on injected attacks

It does react: the median error on the attacked ID is 11 to 33, while a typical normal window scores 0.22. The problem is the tail of normal driving. Held-out normal windows reach 45 (`results/normal_scores.csv`), so a threshold that respects the budget sits above most attacks.

It also exceeded its budget. Of 111 false alarms at budget 20, 94 came from the long road recording. When that one is held out, the model has seen only 8 minutes of real road driving. The threshold does not carry over to a kind of driving that is missing from the training data.

### Accelerator recordings

The timing rule caught 1 of 4 at budget 1 and up to 2 of 4 at higher budgets. In `accelerator_attack_drive_2`, ID 0x033 sends 282 messages in the first second and not the usual 100. With four recordings, and an attack that began before the recording did, this says little.

## One correction after the first run

The first version measured deviations in standard deviations. It caught only 24.5% of injected attacks at budget 1 and missed IDs whose rate had doubled, the very thing it is built to find.

The normal recordings showed the reason. Parts of the car fall silent in normal use, for example with the ignition off. ID 0x0D0 almost always sends 100 messages per second and never more than 101, but the silent periods raised its standard deviation to 27. Doubling the rate was then under 4 standard deviations.

The spread is now measured separately upwards and downwards. The same change was applied to the autoencoder's inputs. The new values come from normal driving only, but **the flaw was noticed because of the attack results**, so the study is not fully blind. This was the only change, and nothing was adjusted afterwards. The earlier tables are kept in `results/first_run/`.

## Limits

- One car, one dataset, one random seed.
- Masquerade attacks are simulated by deleting messages.
- Three hours of normal driving allow only 2 alarms at a budget of 1 per hour. Zero measured false alarms is still compatible with a true rate of about 1 per hour (95% upper bound).
- The thresholds of one rotation use scores from models that trained on that rotation's held-out recording. The held-out scores themselves are never used.
- The last incomplete window is dropped, so `fuzzing_attack_3` is judged on 0.18 seconds of its 0.65-second attack.

## What would come next

Masquerade detection needs the *values* of the signals and the relations between them, for example speed against wheel speed and gear. More normal road driving would help the autoencoder more than a larger model.

## Citation

M. E. Verma et al., *ROAD: The Real ORNL Automotive Dynamometer Controller Area Network Intrusion Detection Dataset*, arXiv:2012.14600. Data: https://zenodo.org/records/10462796, CC BY 4.0.
