import { useCallback, useEffect, useRef, useState } from 'react';
import ArenaReplay, { commandLabel } from './ArenaReplay';

// The simulator window. The editor window hands it a compiled program
// ({ ir, priorities, algorithm, hardware }); from here the user can
//   - run the program as written (no learning) on an arena,
//   - train a robot with their priority values and watch it on the same arena,
//   - switch to a new arena and see both again.

const PRIORITY_KEYS = ['safety', 'efficiency', 'comfort', 'curiosity'];
const FIRST_ARENA = 2027;

const MODES = [
  { key: 'free', label: 'Free arena', hint: 'explore' },
  { key: 'course', label: 'Obstacle course', hint: 'reach the yellow finish' },
];

const TRAIN_LENGTHS = [
  { level: 1, label: 'Quick', hint: 'about 1 min' },
  { level: 2, label: 'Standard', hint: 'about 3 min' },
  { level: 3, label: 'Long', hint: 'about 8 min' },
];

const SENSOR_LABEL = {
  dist: ['Distance', 'cm'], colour: ['Colour', ''], touch: ['Touch', ''], IR: ['IR signal', ''],
  UV: ['UV index', ''], gyro: ['Gyro', '°'], sound: ['Sound', 'dB'],
};

const RESULT_ROWS = [
  { key: 'meanSpeedCmS', label: 'Average speed', unit: 'cm/s', better: 'higher', digits: 1 },
  { key: 'collisions', label: 'Collisions', unit: '', better: 'lower', digits: 0 },
  { key: 'nearMissFraction', label: 'Time close to obstacles', unit: '%', better: 'lower', pct: true },
  { key: 'jerk', label: 'Jerkiness', unit: '', better: 'lower', digits: 3 },
  { key: 'cellsVisited', label: 'Ground covered', unit: 'cells', better: 'higher', digits: 0 },
];

export default function SimulatorApp() {
  const [program, setProgram] = useState(null);
  const [arena, setArena] = useState(FIRST_ARENA);
  const [asWritten, setAsWritten] = useState(null);
  const [trained, setTrained] = useState(null);        // { policyPath, rollout, eval, steps, stoppedEarly, level }
  const [view, setView] = useState('as_written');
  const [busy, setBusy] = useState(null);              // 'running' | 'training' | null
  const [progress, setProgress] = useState(null);
  const [stopping, setStopping] = useState(false);
  const [trainLevel, setTrainLevel] = useState(1);
  const [frame, setFrame] = useState(null);
  const [error, setError] = useState(null);
  const [mode, setMode] = useState('free');
  const [toast, setToast] = useState(null);           // { time, label } when the shown robot finishes
  const programRef = useRef(null);
  const modeRef = useRef('free');
  const toastShownFor = useRef(null);

  const api = typeof window !== 'undefined' ? window.kobe : undefined;

  const simulate = useCallback(async (prog, seed, policyPath) => {
    const payload = {
      ir: prog.ir, priorities: prog.priorities, algorithm: prog.algorithm, worldSeed: seed,
      course: modeRef.current === 'course',
    };
    if (policyPath) payload.policyPath = policyPath;
    return api.simulate(payload);
  }, [api]);

  const runAsWritten = useCallback(async (prog, seed) => {
    setBusy('running');
    setError(null);
    try {
      const ro = await simulate(prog, seed, null);
      if (programRef.current !== prog) return;
      setAsWritten(ro);
      setView('as_written');
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(null);
    }
  }, [simulate]);

  const loadProgram = useCallback((prog) => {
    if (!prog) return;
    programRef.current = prog;
    setProgram(prog);
    setTrained(null);         // a trained robot belongs to the program it was trained on
    setAsWritten(null);
    setProgress(null);
    setArena(FIRST_ARENA);
    runAsWritten(prog, FIRST_ARENA);
  }, [runAsWritten]);

  useEffect(() => {
    if (!api) {
      setError('The simulator runs inside the Kobe app. Open it with "Run in Simulator".');
      return undefined;
    }
    api.simulatorReady().then(loadProgram);
    return api.onSimulatorProgram(loadProgram);
  }, [api, loadProgram]);

  const train = async () => {
    if (!program || busy) return;
    const prog = program;
    setBusy('training');
    setStopping(false);
    setProgress({ step: 0, total: null });
    setError(null);
    const unsub = api.onTrainProgress((msg) => {
      if (msg.type === 'progress') setProgress(msg);
    });
    try {
      const res = await api.train({
        ir: prog.ir, priorities: prog.priorities, algorithm: prog.algorithm,
        trialLevel: trainLevel, worldSeed: arena, world: mode === 'course' ? 'course' : 'arena',
      });
      if (programRef.current !== prog) return;
      setTrained({
        policyPath: res.policyPath, rollout: res.rollout, eval: res.metrics,
        steps: res.trainingSteps, stoppedEarly: res.stoppedEarly, level: trainLevel,
        algorithm: res.algorithm, mode,
      });
      setView('trained');
    } catch (err) {
      setError(err.message);
    } finally {
      unsub();
      setBusy(null);
      setProgress(null);
      setStopping(false);
    }
  };

  const stopTraining = async () => {
    setStopping(true);
    await api.stopTraining();
  };

  const newArena = async () => {
    if (!program || busy) return;
    const prog = program;
    const seed = arena + 1;
    setArena(seed);
    setBusy('running');
    setError(null);
    try {
      const [aw, tr] = await Promise.all([
        simulate(prog, seed, null),
        trained ? simulate(prog, seed, trained.policyPath) : Promise.resolve(null),
      ]);
      if (programRef.current !== prog) return;
      setAsWritten(aw);
      if (tr) setTrained((t) => (t ? { ...t, rollout: tr } : t));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(null);
    }
  };

  const switchMode = async (next) => {
    if (!program || busy || next === mode) return;
    const prog = program;
    modeRef.current = next;
    setMode(next);
    setArena(FIRST_ARENA);
    setToast(null);
    setBusy('running');
    setError(null);
    try {
      const [aw, tr] = await Promise.all([
        simulate(prog, FIRST_ARENA, null),
        trained ? simulate(prog, FIRST_ARENA, trained.policyPath) : Promise.resolve(null),
      ]);
      if (programRef.current !== prog) return;
      setAsWritten(aw);
      if (tr) setTrained((t) => (t ? { ...t, rollout: tr } : t));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(null);
    }
  };

  const shown = view === 'trained' && trained ? trained.rollout : asWritten;

  // "Course completed" notification: fires once per replay, when playback
  // reaches the tick the robot entered the finish zone.
  useEffect(() => {
    if (!frame?.finished || !shown?.course || toastShownFor.current === shown) return undefined;
    toastShownFor.current = shown;
    setToast({
      time: shown.metrics?.completionTimeS,
      label: view === 'trained' && trained ? 'Trained robot' : 'Program as written',
    });
    const id = setTimeout(() => setToast(null), 6000);
    return () => clearTimeout(id);
  }, [frame, shown, view, trained]);

  // A new replay (new run, new arena, other view) can show the toast again.
  useEffect(() => {
    toastShownFor.current = null;
    setToast(null);
  }, [shown]);

  const ghost = view === 'trained' && trained ? asWritten : null;
  const sensors = shown?.sensors || [];
  const pct = progress?.total ? Math.round((progress.step / progress.total) * 100) : 0;

  return (
    <div className="sim-app">
      <header className="toolbar">
        <h1>Kobe Simulator</h1>
        {program && (
          <>
            <span className="chip">{program.algorithm || 'SAC'}</span>
            <span className="chip">{program.hardware?.target || 'EV3'}</span>
            <div className="sim-priorities">
              {PRIORITY_KEYS.map((k) => (
                <span key={k} className="sim-priority">
                  {k} <b>{Number(program.priorities?.[k] ?? 0).toFixed(2)}</b>
                </span>
              ))}
            </div>
          </>
        )}
        <div className="spacer" />
        <span className="sim-arena-label">
          {mode === 'course' ? 'Course' : 'Arena'} #{arena - FIRST_ARENA + 1}
        </span>
      </header>

      <div className="sim-main">
        <section className="sim-stage">
          <div className="sim-view-toggle" role="tablist">
            <button
              role="tab"
              aria-selected={view === 'as_written'}
              className={view === 'as_written' ? 'active' : ''}
              onClick={() => setView('as_written')}
            >
              Program as written
            </button>
            <button
              role="tab"
              aria-selected={view === 'trained'}
              className={view === 'trained' ? 'active' : ''}
              disabled={!trained}
              onClick={() => setView('trained')}
              title={trained ? '' : 'Train the robot first'}
            >
              Trained robot
            </button>
          </div>

          {error && <p className="sim-error">{error}</p>}


          <div className="sim-stage-wrap">
          {toast && (
            <div className="sim-toast" role="status" aria-live="polite">
              <span className="sim-toast-icon" aria-hidden="true">✓</span>
              <div>
                <strong>Course completed!</strong>
                <span>
                  {toast.label} reached the finish
                  {typeof toast.time === 'number' ? ` in ${toast.time.toFixed(1)} s` : ''}.
                </span>
              </div>
              <button className="sim-toast-close" aria-label="Dismiss" onClick={() => setToast(null)}>×</button>
            </div>
          )}
          {shown ? (
            <ArenaReplay rollout={shown} ghost={ghost} onFrame={setFrame} showStatus={false} />
          ) : (
            <div className="sim-placeholder">
              {busy === 'running' ? 'Placing your robot in the arena…' : !error && 'Waiting for a program from the editor…'}
            </div>
          )}
          </div>

          <p className="sim-caption">
            {view === 'trained' && trained
              ? 'The trained robot follows your program, but chooses its own speed and steering while walking or running. The dashed line is your program as written.'
              : 'Your program running exactly as written: full commanded speed, no steering adjustments, nothing learned.'}
          </p>
        </section>

        <aside className="sim-side">
          <div className="sim-card">
            <h2>World</h2>
            <div className="sim-seg two" role="radiogroup" aria-label="World">
              {MODES.map((m) => (
                <button
                  key={m.key}
                  role="radio"
                  aria-checked={mode === m.key}
                  className={mode === m.key ? 'active' : ''}
                  onClick={() => switchMode(m.key)}
                  disabled={!program || !!busy}
                >
                  {m.label}
                  <small>{m.hint}</small>
                </button>
              ))}
            </div>
          </div>

          <div className="sim-card">
            <h2>Run</h2>
            <button className="secondary wide" disabled={!program || !!busy} onClick={() => runAsWritten(program, arena)}>
              Run program as written
            </button>
            <button className="secondary wide" disabled={!program || !!busy} onClick={newArena}>
              {mode === 'course' ? 'New course' : 'New arena'}
            </button>
          </div>

          <div className="sim-card">
            <h2>Train</h2>
            {busy === 'training' ? (
              <>
                <div className="sim-line">
                  <span>{stopping ? 'Stopping…' : 'Training…'}</span>
                  {progress?.total && (
                    <span>{progress.step.toLocaleString()} / {progress.total.toLocaleString()} steps</span>
                  )}
                </div>
                <div className="progress-bar">
                  <div className="fill" style={{ width: `${pct}%` }} />
                </div>
                <button className="secondary wide" disabled={stopping} onClick={stopTraining}>
                  Stop and use what it has learned
                </button>
              </>
            ) : (
              <>
                <div className="sim-seg" role="radiogroup" aria-label="Training length">
                  {TRAIN_LENGTHS.map((t) => (
                    <button
                      key={t.level}
                      role="radio"
                      aria-checked={trainLevel === t.level}
                      className={trainLevel === t.level ? 'active' : ''}
                      onClick={() => setTrainLevel(t.level)}
                      disabled={!!busy}
                    >
                      {t.label}
                      <small>{t.hint}</small>
                    </button>
                  ))}
                </div>
                <button className="wide" disabled={!program || !!busy} onClick={train}>
                  {trained ? 'Train again' : 'Train robot'}
                </button>
                {trained && (
                  <p className="hint-text">
                    Trained for {trained.steps.toLocaleString()} steps
                    {trained.stoppedEarly ? ' (stopped early)' : ''}.
                  </p>
                )}
              </>
            )}
          </div>

          <div className="sim-card">
            <h2>Right now</h2>
            {frame ? (
              <dl className="sim-readout">
                <dt>Program says</dt>
                <dd>{commandLabel(frame)}</dd>
                {frame.policy && (
                  <>
                    <dt>Robot chooses</dt>
                    <dd>
                      {Math.round(frame.policy.speedScale * 100)}% speed
                      {Math.abs(frame.policy.steer) >= 0.05
                        ? `, steering ${frame.policy.steer > 0 ? 'left' : 'right'}`
                        : ', straight'}
                    </dd>
                  </>
                )}
                {sensors.map((s) => (
                  <SensorRow key={s} sensor={s} value={frame.readings?.[s]} />
                ))}
              </dl>
            ) : (
              <p className="empty">Nothing running yet.</p>
            )}
          </div>

          <div className="sim-card">
            <h2>Results on this arena</h2>
            {asWritten ? (
              <table className="sim-results">
                <thead>
                  <tr>
                    <th />
                    <th>As written</th>
                    <th>Trained</th>
                  </tr>
                </thead>
                <tbody>
                  {asWritten.course && (
                    <tr>
                      <th scope="row">Course<small>finish time, if reached</small></th>
                      <td className="nowrap">{courseCell(asWritten)}</td>
                      <td className="nowrap">{trained?.rollout ? courseCell(trained.rollout) : '—'}</td>
                    </tr>
                  )}
                  {RESULT_ROWS.map((row) => (
                    <tr key={row.key}>
                      <th scope="row">
                        {row.label}
                        {row.unit && !row.pct ? ` (${row.unit})` : ''}
                        <small>{row.better} is better</small>
                      </th>
                      <td>{fmt(asWritten.metrics[row.key], row)}</td>
                      <td>{trained?.rollout ? fmt(trained.rollout.metrics[row.key], row) : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="empty">Run the program to see results.</p>
            )}
            {trained?.eval && (
              <p className="hint-text">
                Across {trained.eval.episodes} test arenas the trained robot averaged{' '}
                {trained.eval.meanSpeedCmS} cm/s and finished {trained.eval.collisionFreeEpisodes}% of runs
                without a collision
                {typeof trained.eval.courseCompletedEpisodes === 'number'
                  ? `; it completed ${trained.eval.courseCompletedEpisodes}% of the courses`
                  : ''}.
              </p>
            )}
          </div>
        </aside>
      </div>

      <footer className="status-bar">
        {busy === 'running' && <span>Running the simulator…</span>}
        {busy === 'training' && <span>Training — you can keep editing in the main window.</span>}
        {!busy && program && <span className="ready">Ready</span>}
      </footer>
    </div>
  );
}

function SensorRow({ sensor, value }) {
  const [label, unit] = SENSOR_LABEL[sensor] || [sensor, ''];
  let shown = value;
  if (typeof value === 'boolean') shown = value ? 'pressed' : 'not pressed';
  else if (value === undefined || value === null) shown = '—';
  else if (unit) shown = `${value} ${unit}`;
  return (
    <>
      <dt>{label}</dt>
      <dd>{shown}</dd>
    </>
  );
}

function courseCell(ro) {
  if (!ro?.course) return '—';
  return ro.metrics?.courseCompleted ? `✓ ${Number(ro.metrics.completionTimeS).toFixed(1)} s` : 'not finished';
}

function fmt(v, row) {
  if (v === undefined || v === null) return '—';
  if (row.pct) return `${Math.round(v * 100)}%`;
  return Number(v).toFixed(row.digits ?? 1);
}
