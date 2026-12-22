# Kobe user study

Everything needed to run the HCII 2027 study: the session app, its task file, pre-training,
logging and analysis. The study compares Kobe's priority controls with an RL-parameter
baseline, and the Inspector shown versus hidden, within subjects.

## Before any session

1. **Ethics.** Do not run anyone, pilots included, before the ethics committee's approval or
   exemption is in writing. Consent forms are separate from the app and are never stored with
   the logs.
2. **Pre-train every robot participants can see** (about an hour on two cores; faster with
   more):

   ```bash
   python study/pretrain.py --jobs 4
   ```

   Run it on the study laptop: training results can differ slightly between machines. The
   robots go to `study/cache/` (not committed).
3. **Read `study/pretrain_report.json`.** It lists, per program:
   - **monotonicity**: how often one step up in safety lowers speed near obstacles and
     collisions, and one step up in efficiency raises average speed (e.g. `17/20`);
   - **items**: every prediction question whose correct answer, measured on the trained robots,
     disagrees with what its wording implies (`MISMATCH`). Swap the configurations of those
     items in `study/tasks.json` for a pair that behaves as described, and re-run step 2.
     Predictions are always scored against the robots' measured behaviour, so a mismatched item
     still scores correctly but tests luck rather than understanding.

## Running a session

```bash
cd ide
npm run study
```

The researcher enters the participant number; the app shows the counterbalancing that number
gets. Press **Start session** and hand over the computer. A session takes about 50 minutes.
Data is appended to `study/data/P<nn>.jsonl` as it happens, so closing the app loses nothing.

To pilot with fast, untrained robots: `KOBE_STUDY_TASKS=<copy of tasks.json with
"trialLevel": 1> npm run study`.

## Session structure

RL-knowledge pre-test (4 questions + prior experience), then two parts, one per interface, each
with its own scenario set:

| # | Task | What the participant does | Measures |
|---|---|---|---|
| 0 | Practice | Explores the controls, runs robots | not scored |
| 1 | Specify | Sets the controls for the safest robot | success, time, runs, changes |
| 2 | Predict ×4 | Chooses which of two robots will be slower near obstacles / faster / bump more; then sees both | correct, confidence, time |
| 3 | Modify | Makes a careful, slow robot faster without making it less careful | success, time, runs, changes |
| 4 | Debug A | Fixes a robot that keeps bumping into things | success, time, runs, changes |
| 4b | Transfer | One prediction with the Inspector hidden | correct, confidence |
| 5 | Debug B | Fixes a robot that crawls in open space, without making it careless | success, time, runs, changes |
| 5b | Transfer | One prediction with the Inspector hidden | correct, confidence |
| 6 | Explain | Explains in writing why a robot behaves as it does | rubric score (below) |
| 7 | Questionnaire | SUS + 4 items: understanding, control, predictability, trust (1–5) | SUS 0–100, items |

In the priorities part, the Inspector is shown in practice, explain, and **one** of the two debug
tasks; hidden everywhere else. The baseline part never shows the Inspector; both interfaces show
the same-length help text under every control.

### Counterbalancing

From the participant number *n* (1-based), three factors cycle every 8 participants:

| n mod 8 | Part 1 | Part 2 | Inspector shown on |
|---|---|---|---|
| 1 | Priorities, set A | Baseline, set B | Debug A |
| 2 | Baseline, set A | Priorities, set B | Debug A |
| 3 | Priorities, set B | Baseline, set A | Debug A |
| 4 | Baseline, set B | Priorities, set A | Debug A |
| 5 | Priorities, set A | Baseline, set B | Debug B |
| 6 | Baseline, set A | Priorities, set B | Debug B |
| 7 | Priorities, set B | Baseline, set A | Debug B |
| 0 | Baseline, set B | Priorities, set A | Debug B |

Recruit in multiples of 8 (24 = three full cycles).

## Design decisions, by reviewer comment

**1. Fairness of the baseline.** The baseline is information-matched, not just a different UI:

- Both interfaces drive the **same robots**. Each control maps onto one effective training
  configuration (`configs.py`); equal configurations train and replay the identical robot
  (`tests/test_configs.py`). The baseline's *collision and proximity penalty weight* is Kobe's
  *safety*, its *speed reward weight* is *efficiency*, and so on.
- Same layout, tasks, arenas (by set), robots, metrics and number of steps.
- Every control in both interfaces has a plain-language description of matched length and detail
  (`study/controls.json`).
- The RL hyperparameters the baseline exposes (exploration, learning rate, discount) are shown
  with their descriptions but locked at Kobe's defaults, as are comfort/curiosity and their
  baseline equivalents. The only manipulated difference is the **vocabulary** of the two
  editable controls.
- RL prior knowledge is measured by the pre-test and entered as a covariate.

So the comparison supports the claim "for novices, controls named for intended behaviour support
prediction and debugging better than controls named for RL mechanisms, with the same information
and the same reachable behaviours", not "Kobe beats RL interfaces in general".

**2. Does the Inspector build understanding or only give access?** Each debug task is followed by
a transfer prediction about *new* configurations with the Inspector hidden. Access alone would
raise debug success but not transfer accuracy; understanding should raise both. The analysis
compares transfer accuracy after the Inspector-on debug task with transfer accuracy after the
Inspector-off one (`predictions.csv`, column `afterInspector`), within participants. Which
Inspector sections a participant opens, and when, is logged (`inspector_open`).

**3. Explanation rubric and agreement.** Explanations (task 6) are scored on four dimensions,
0–2 each, by two raters who see only the text (`explanations_for_rating.csv`: interface,
condition and participant removed, order shuffled):

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| **Priority**: which setting drives the behaviour | none, or the wrong one | a relevant setting, vaguely | the setting(s) responsible, named correctly |
| **Direction**: how the setting changes behaviour | absent or wrong | right direction for one setting | right direction, and the trade-off between settings |
| **Mechanism**: how settings act | none, or magical ("it just knows") | partly right ("the settings make it learn to…") | training rewards/penalties shape speed and steering during walks; the program decides the commands |
| **Misconception** (scored as absence) | a major one (settings change the program's commands; the robot decides by priority at run time) | a minor one | none |

Procedure: both raters independently score the same random 20%, compare,
and refine anchor wording until quadratic-weighted Cohen's kappa is at least 0.70 on every
dimension; then each rates all explanations independently. Report kappa per dimension
(`python study/analyze.py --raters r1.csv r2.csv`) and resolve disagreements by discussion for
the final scores.

**4. Matching the debug faults.** The two faults are mirror images: Debug A starts at safety 0,
efficiency 1 (bumps into things); Debug B at safety 1, efficiency 0 (crawls). Each is fixed by
moving one control at least two steps, with the other constraint stated in the goal. Which fault
shows the Inspector is counterbalanced (table above), so the Inspector is equally often on the
first and the second debug task; fault and position enter the model as factors. Interface order
and scenario set are counterbalanced too, and a practice task precedes each part. Pilot data
should confirm that the two faults have similar success rates and times.

**5. Ethics.** See "Before any session". Logs contain the participant code only.

## Data

`study/data/P<nn>.jsonl`, one JSON object per line, each with `t` (UTC time), `type`,
`participant`, `block`, `iface` (`kobe` | `baseline`), `set`, `task`:

| type | extra fields |
|---|---|
| `session_start` | `n`, `counterbalance`, `tasksVersion` |
| `pretest` | `answers`, `score`, `outOf` |
| `block_start` | |
| `task_start` | `inspector` (shown or not), `arena`, `program` |
| `config_change` | `key`, `value`, `config` |
| `run` | `config`, `cached`, `metrics` (20 evaluation arenas), `arenaMetrics` (the replayed arena) |
| `inspector_open` | `section` |
| `submit` | `config`, `success`, `runs`, `changes`, `timeMs`, `start` |
| `prediction` | `question`, `metric`, `choice`, `confidence`, `correct`, `actual`, `a`, `b`, `valueA`, `valueB`, `transfer`, `decisionMs` |
| `explanation` | `text`, `config`, `timeMs`, `inspector` |
| `questionnaire` | `answers` (`sus1`…`sus10`, `c1`…`c4`), `sus` |
| `session_end` | |

## Analysis

```bash
python study/analyze.py
```

writes `study/results/`: `tasks.csv`, `predictions.csv`, `participants.csv`,
`explanations_for_rating.csv` and `explanations_key.csv` (keep the key from the raters).

Suggested models: paired Wilcoxon signed-rank tests for SUS, task time and setting changes
between interfaces; mixed-effects logistic regression for prediction correctness
(interface + pre-test score, random intercepts for participant and item); for the Inspector
question, transfer correctness ~ afterInspector + fault + position, random intercept for
participant; McNemar's test for debug success with and without the Inspector.
