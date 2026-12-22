# The Kobe arena simulator

`sim2d.py` and `arena_env.py` replace the one-knob simulator in `backend.py`
for everything the IDE does. The old simulator is still there, unchanged, as
`world='legacy'` so the SIGCSE sweep results stay reproducible.

## Using it

1. Build your program in the editor, including the policy block.
2. Press **Run in Simulator**. A separate simulator window opens with your
   program and runs it **as written**: full commanded speed, no steering,
   nothing learned.
3. Choose a training length (Quick about 1 min, Standard about 3 min, Long about
   8 min) and press **Train robot**. You can stop early and keep what it has
   learned.
4. Switch between **Program as written** and **Trained robot**. The trained
   view shows the as-written path as a dashed line on the same arena, and the
   results table compares the two.
5. **New arena** reruns both on a different random arena.
6. Changed the program? Press **Run in Simulator** again; the window resets
   with the new program (a trained robot belongs to the program it was
   trained on).

The header shows the priority values the robot is actually trained with.

Bridges: `ipc/simulate_ipc.py` (one recorded run, as written or with a saved
policy) and `ipc/train_ipc.py` (training; saves the policy to the system temp
folder under `kobe-policies/`, and stops early when the window asks).

## Why it was needed

In the legacy simulator the policy output a single number, "aggressiveness",
that scaled speed. Sensor values were random draws fixed for the whole episode,
there was no space or obstacles, and collisions were coin flips. A policy
trained there could not steer anything, so nothing could transfer to a robot.

## What the arena is

A top-down 200 × 150 cm walled arena with a differential-drive robot
(7 cm radius), 2–4 box obstacles, red/green/blue floor patches, a UV lamp and a
sound source. Each training episode gets a new random arena; evaluation uses 20
fixed seeded arenas so runs are comparable.

Every Kobe sensor is computed from geometry, in the units EV3 sensors report:

| Sensor | Reading |
|---|---|
| `dist` | forward ultrasonic range in cm, 0–255, ±0.5 cm noise |
| `colour` | floor colour under the sensor (`white` floor, coloured patches) |
| `touch` | front bumper in contact |
| `IR` | obstacle signal 0 (nothing within 70 cm in a ±20° cone) to 100 (touching); `IR detected` = signal > 0 |
| `UV` | UV index 0–11, Gaussian falloff from the lamp |
| `gyro` | yaw relative to the start heading, −180..180° (an EV3 gyro mounted flat) |
| `sound` | 30 dB ambient to 90 dB at the source |

## How a program runs

The **program decides what the robot does; the learned policy decides how.**

- Control flow (observe, if, loops, break, halt) is executed by
  `LiveIRExecutor`, a subclass of the Gate‑2‑verified `IRTraceExecutor` whose
  scenario reads the live robot. Training therefore runs exactly the semantics
  the equivalence check validates.
- Motion commands take real time (0.1 s ticks):

| Command | Motion |
|---|---|
| `walk forward` | 1 s at 15 cm/s × speed (slowly 0.5, normally 1, quickly 1.5) |
| `run forward` | 1 s at twice the walk speed |
| `walk backward` | 1 s in reverse |
| `walk left/right` | 1 s forward, curving at 45°/s |
| `turn left/right` | 90° in place over 1 s |
| `stop` | 0.2 s stationary |
| `wait N ms/sec` | stationary for N (capped at 10 s) |

- While a walk or run is in progress the policy sets, every tick, a speed scale
  (25–100 % of the commanded speed) and a steering correction (±60°/s). Turns,
  stops and waits run exactly as written; the policy cannot change them.
- An episode ends when the program halts or after 30 s.

## What the priority values do

| Priority | Reward term (per tick) |
|---|---|
| efficiency | + distance moved |
| safety | − each new collision, − time spent pressed against something, − speed while something is within 25 cm ahead (proximity² × speed, so slowing down or steering away near obstacles is what pays) |
| comfort | − abrupt changes in the policy's speed and steering |
| curiosity | + entering a 10 cm cell the robot has rarely visited (1/√visits) |

All terms are per tick, not cumulative, which avoids the comfort saturation
found in the legacy simulator. Curiosity is now a reward on new ground, so it
can be measured by how much of the arena the robot covers.

An earlier version charged a flat amount per tick spent within 25 cm. Slowing
down near an obstacle then meant more ticks in the zone and a larger charge, so
high safety pushed the robot to rush past; safety moved behaviour the intended
way on 1 of 3 seeds. Charging for speed instead fixed that (see
`tests/results/arena_priority/`).

The policy also sees a closeness value derived from the declared distance
sensor (0 beyond 50 cm, 1 at contact), because distance/255 barely changes
across the 15–25 cm band where the safety reward acts.

## Obstacle course

The simulator window has a **World** switch: *Free arena* (the random arenas
above) or *Obstacle course*. A course is 200 × 150 cm with the robot starting
on the left, 3–5 boxes in the middle and a yellow finish zone from x = 170 cm
to the right wall. Neighbouring boxes always leave a gap of at least 24 cm
(the robot is 14 cm wide).

- The run counts as completed the moment the robot's centre or its colour
  sensor (6 cm ahead of the centre) is over the finish zone, so a program that
  stops on `colour is yellow` finishes. The episode then ends.
- Courses run for up to 45 s.
- When the replay reaches that moment the window shows a **Course completed!**
  notification with the time. The results table gets a *Course* row, and after
  training the summary gives the share of the 20 test courses completed.
- *New course* moves to the next layout. Training with the course selected
  trains on courses (`world: 'course'` in `train_ipc.py`); `simulate_ipc.py`
  takes `course: true`.

`examples/obstacle_course.kobe` is a program that does it. As written it
completes 37 of 50 test layouts (seeds 1000–1049), including the first course
the window shows. When something is close ahead it looks left and sidesteps to
whichever side is open; after a bump it backs up and shifts left; and the gyro
keeps it pointed east. The layouts it fails are mostly ones where a sidestep
lands it in front of the next box. A *Quick* training run on courses
completed 25% of the test courses, because the robot learns to slow down and
runs out of time, so the program as written is the better demo.

Note that `loop until (colour is yellow)` never ends in Gate 2's fixed test
scenario, which shows no yellow. Gate 2 now stops both executors at 5,000 steps
and compares the traces up to that point. The report marks this with
`trace_equivalence_capped`.

## Inspector

`explain.py` turns a compiled program into the plain-language explanation shown
in the editor's Explanation tab and the study's Inspector panel: the commands
and how long each takes, what training may change, the sensors, and how each
priority enters the reward. It reads arena_env's constants, so it stays in step
with the simulator.

## Study mode

`npm run study` runs the user study (Kobe vs an RL-parameter baseline, Inspector
on vs off). See `study/STUDY.md`.

## Checks

```bash
python -m unittest tests.test_arena -v            # geometry, program execution, env checker
python tests/arena_fuzz_smoke.py                  # all 200 fuzz programs run in the arena
python tests/arena_priority_check.py --priority safety   # does the priority move behaviour?
```

## Known gaps

- `colour is <wavelength range>` conditions always evaluate true. This is
  inherited from both verified executors, not introduced here.
- Conditions read the last observed value of a sensor. The semantic analyzer
  already warns when a condition uses a sensor that was never observed.
- The arena is kinematic: no wheel slip, inertia or motor lag. These matter
  for transfer to hardware and are the next thing to add.
