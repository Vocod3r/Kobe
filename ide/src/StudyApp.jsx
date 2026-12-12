import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ArenaReplay from './ArenaReplay';
import Inspector from './Inspector';

// Study mode (`npm run study`). Runs one participant through study/tasks.json:
// setup -> RL-knowledge pre-test -> block 1 -> block 2 -> done. A block is one
// interface ('kobe' = priorities, 'baseline' = RL controls) with one scenario
// set (A or B). Every action is appended to study/data/<participant>.jsonl.
//
// Configurations are held in priority terms {safety, efficiency, comfort,
// curiosity}. The baseline shows and edits the same values under RL names
// (study/controls.json 'maps'), so both interfaces reach the same robots.

const IFACE_NAME = { kobe: 'Priorities interface', baseline: 'RL parameters interface' };

function counterbalance(n) {
  const kobeFirst = n % 2 === 1;
  const firstSet = Math.floor((n - 1) / 2) % 2 === 0 ? 'A' : 'B';
  const inspectorOnFault = Math.floor((n - 1) / 4) % 2 === 0 ? 'fault_a' : 'fault_b';
  const order = kobeFirst ? ['kobe', 'baseline'] : ['baseline', 'kobe'];
  const sets = [firstSet, firstSet === 'A' ? 'B' : 'A'];
  return { kobeFirst, inspectorOnFault, blocks: order.map((iface, i) => ({ iface, set: sets[i] })) };
}

export default function StudyApp() {
  const api = window.kobe;
  const [tasks, setTasks] = useState(null);
  const [error, setError] = useState(null);
  const [session, setSession] = useState(null);
  const [phase, setPhase] = useState('setup');     // setup | pretest | intro | task | done
  const [blockIdx, setBlockIdx] = useState(0);
  const [taskIdx, setTaskIdx] = useState(0);
  const [logPath, setLogPath] = useState(null);

  useEffect(() => {
    if (!api?.studyTasks) { setError('Study mode runs inside the Kobe app (npm run study).'); return; }
    api.studyTasks().then(setTasks).catch((e) => setError(e.message));
  }, [api]);

  const block = session?.blocks[blockIdx];
  const task = tasks?.blockTasks[taskIdx];

  const log = useCallback(async (type, data = {}) => {
    if (!session) return;
    const p = await api.studyLog(session.participant, {
      type, participant: session.participant, block: block ? blockIdx + 1 : null,
      iface: block?.iface ?? null, set: block?.set ?? null, task: phase === 'task' ? task?.id : null, ...data,
    });
    setLogPath(p);
  }, [api, session, block, blockIdx, phase, task]);

  const next = useCallback(() => {
    if (taskIdx + 1 < tasks.blockTasks.length) { setTaskIdx(taskIdx + 1); return; }
    if (blockIdx + 1 < session.blocks.length) {
      setBlockIdx(blockIdx + 1); setTaskIdx(0); setPhase('intro'); return;
    }
    setPhase('done');
  }, [taskIdx, blockIdx, tasks, session]);

  useEffect(() => {
    if (phase === 'done' && session) log('session_end');
  }, [phase]); // eslint-disable-line react-hooks/exhaustive-deps

  if (error) return <div className="study"><p className="sim-error">{error}</p></div>;
  if (!tasks) return <div className="study"><p className="empty">Loading study…</p></div>;

  return (
    <div className="study">
      <header className="toolbar">
        <h1>Kobe Study</h1>
        {session && <span className="chip">{session.participant}</span>}
        {block && phase !== 'done' && <span className="chip">Part {blockIdx + 1} of 2</span>}
        <div className="spacer" />
        {phase === 'task' && task && <span className="study-progress">{task.title}</span>}
      </header>
      <main className="study-main">
        {phase === 'setup' && (
          <Setup onStart={async (s) => {
            setSession(s);
            await api.studyLog(s.participant, { type: 'session_start', participant: s.participant,
              n: s.n, counterbalance: s, tasksVersion: tasks.version });
            setPhase('pretest');
          }} />
        )}
        {phase === 'pretest' && (
          <Pretest items={tasks.rlKnowledgePretest} onDone={async (answers, score) => {
            await log('pretest', { answers, score, outOf: tasks.rlKnowledgePretest.filter((q) => q.answer !== null).length });
            setPhase('intro');
          }} />
        )}
        {phase === 'intro' && block && (
          <BlockIntro iface={block.iface} index={blockIdx} onStart={() => { log('block_start'); setPhase('task'); }} />
        )}
        {phase === 'task' && task && (
          <TaskScreen
            key={`${blockIdx}-${task.id}`}
            tasks={tasks} task={task} block={block} session={session} log={log}
            onDone={next}
          />
        )}
        {phase === 'done' && (
          <div className="study-card study-narrow">
            <h2>Thank you</h2>
            <p>The session is complete. Please let the researcher know you have finished.</p>
            {logPath && <p className="study-small">Data saved to {logPath}</p>}
          </div>
        )}
      </main>
    </div>
  );
}

// ── setup and pre-test ───────────────────────────────────────────────────────

function Setup({ onStart }) {
  const [n, setN] = useState('');
  const num = parseInt(n, 10);
  const cb = Number.isInteger(num) && num > 0 ? counterbalance(num) : null;
  return (
    <div className="study-card study-narrow">
      <h2>Researcher setup</h2>
      <label className="study-field">
        Participant number
        <input type="number" min="1" value={n} onChange={(e) => setN(e.target.value)} autoFocus />
      </label>
      {cb && (
        <dl className="study-dl">
          <dt>Participant ID</dt><dd>P{String(num).padStart(2, '0')}</dd>
          <dt>Part 1</dt><dd>{IFACE_NAME[cb.blocks[0].iface]}, scenario set {cb.blocks[0].set}</dd>
          <dt>Part 2</dt><dd>{IFACE_NAME[cb.blocks[1].iface]}, scenario set {cb.blocks[1].set}</dd>
          <dt>Inspector shown on</dt><dd>{cb.inspectorOnFault === 'fault_a' ? 'Task 4' : 'Task 5'} (priorities interface only)</dd>
        </dl>
      )}
      <button disabled={!cb}
        onClick={() => onStart({ ...cb, n: num, participant: `P${String(num).padStart(2, '0')}` })}>
        Start session
      </button>
      <p className="study-small">Hand the computer to the participant after pressing Start.</p>
    </div>
  );
}

function Pretest({ items, onDone }) {
  const [answers, setAnswers] = useState({});
  const complete = items.every((_, i) => answers[i] !== undefined);
  return (
    <div className="study-card study-narrow">
      <h2>Before we start</h2>
      <p>A few questions about what you already know. It is fine to answer "I don't know".</p>
      {items.map((q, i) => (
        <fieldset key={q.q} className="study-q">
          <legend>{i + 1}. {q.q}</legend>
          {q.options.map((o, j) => (
            <label key={o} className="study-radio">
              <input type="radio" name={`pre${i}`} checked={answers[i] === j}
                onChange={() => setAnswers({ ...answers, [i]: j })} />
              {o}
            </label>
          ))}
        </fieldset>
      ))}
      <button disabled={!complete} onClick={() => {
        const score = items.reduce((s, q, i) => s + (q.answer !== null && answers[i] === q.answer ? 1 : 0), 0);
        onDone(items.map((q, i) => ({ q: q.q, answer: q.options[answers[i]] })), score);
      }}>Continue</button>
    </div>
  );
}

function BlockIntro({ iface, index, onStart }) {
  return (
    <div className="study-card study-narrow">
      <h2>Part {index + 1}: {IFACE_NAME[iface]}</h2>
      {iface === 'kobe' ? (
        <p>In this part you control a robot with <b>priorities</b>: settings that say what matters to it,
          such as safety and efficiency. A program already tells the robot what to do; training uses your
          priorities to decide how it drives.</p>
      ) : (
        <p>In this part you control a robot with <b>reinforcement-learning parameters</b>: the reward weights
          and training settings used to train it. A program already tells the robot what to do; training
          uses your parameters to decide how it drives.</p>
      )}
      <p>Each control has a short description underneath it. You will do a practice round first.</p>
      <button onClick={onStart}>Start part {index + 1}</button>
    </div>
  );
}

// ── tasks ────────────────────────────────────────────────────────────────────

function useRunner(tasks, programKey, arenaSeed) {
  const api = window.kobe;
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(null);
  const run = useCallback(async (config) => {
    setBusy(true); setProgress(null);
    const unsub = api.onStudyProgress((m) => { if (m.type === 'progress') setProgress(m); });
    try {
      return await api.studyRun({
        program: tasks.programs[programKey], config: { ...tasks.locked, ...config },
        worldSeed: arenaSeed, trialLevel: tasks.trialLevel, seed: tasks.seed,
      });
    } finally { unsub(); setBusy(false); setProgress(null); }
  }, [api, tasks, programKey, arenaSeed]);
  return { run, busy, progress };
}

function TaskScreen({ tasks, task, block, session, log, onDone }) {
  const programKey = task.program || block.set;
  const arenaSeed = task.arena === 'practice' ? tasks.arenas.practice : tasks.arenas[block.set][task.arena];
  const inspectorVisible = block.iface === 'kobe'
    && (task.inspector === 'on' || (task.inspector === 'assigned' && task.id === session.inspectorOnFault));
  const shared = { tasks, task, block, log, onDone, programKey, arenaSeed, inspectorVisible };
  // React's development mode runs mount effects twice; log the start once.
  const started = useRef(false);
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    log('task_start', { inspector: inspectorVisible, arena: arenaSeed, program: programKey });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  if (task.type === 'configure') return <ConfigureTask {...shared} />;
  if (task.type === 'predict') return <PredictTask {...shared} />;
  if (task.type === 'explain') return <ExplainTask {...shared} />;
  if (task.type === 'questionnaire') return <Questionnaire {...shared} />;
  return null;
}

function meets(config, rules) {
  return (rules || []).every((r) => {
    const v = config[r.key];
    const w = r.ref !== undefined ? config[r.ref] : r.value;
    return { '>=': v >= w, '>': v > w, '<=': v <= w, '<': v < w, '==': v === w }[r.op];
  });
}

function ConfigureTask({ tasks, task, block, log, onDone, programKey, arenaSeed, inspectorVisible }) {
  const [config, setConfig] = useState({ ...tasks.locked, ...task.start });
  const [result, setResult] = useState(null);
  const [resultConfig, setResultConfig] = useState(null);
  const [error, setError] = useState(null);
  const counts = useRef({ runs: 0, changes: 0, t0: Date.now() });
  const { run, busy, progress } = useRunner(tasks, programKey, arenaSeed);

  const doRun = async () => {
    setError(null);
    const ran = { ...config };
    try {
      const r = await run(ran);
      counts.current.runs += 1;
      setResult(r);
      setResultConfig(ran);
      log('run', { config, cached: r.cached, metrics: r.metrics, arenaMetrics: r.rollout.metrics });
    } catch (e) { setError(e.message); log('run_error', { config, error: e.message }); }
  };

  const change = (key, value) => {
    if (busy) return;
    const nextCfg = { ...config, [key]: value };
    counts.current.changes += 1;
    setConfig(nextCfg);
    log('config_change', { key, value, config: nextCfg });
  };

  const submit = () => {
    const success = task.scored === false ? null : meets(config, task.success);
    log('submit', { config, success, runs: counts.current.runs, changes: counts.current.changes,
      timeMs: Date.now() - counts.current.t0, start: task.start });
    onDone();
  };

  return (
    <TaskLayout
      left={(
        <>
          <Goal title={task.title} text={task.goal} />
          <ControlPanel iface={block.iface} tasks={tasks} config={config} onChange={change} readOnly={busy} />
          <div className="study-actions">
            <button className="secondary" disabled={busy} onClick={doRun}>Run</button>
            <button disabled={busy} onClick={submit}>{task.scored === false ? 'Done' : 'Submit'}</button>
          </div>
          {error && <p className="sim-error">{error}</p>}
          <ProgramBox source={tasks.programs[programKey]} />
        </>
      )}
      centre={<RobotView result={result} busy={busy} progress={progress} tasks={tasks}
        stale={result && JSON.stringify(resultConfig) !== JSON.stringify(config)}
        hint="Press Run to see how a robot trained with these settings drives." />}
      right={inspectorVisible ? <StudyInspector tasks={tasks} programKey={programKey} config={config} log={log} /> : null}
    />
  );
}

function PredictTask({ tasks, task, block, log, onDone, programKey, arenaSeed }) {
  const [choice, setChoice] = useState(null);
  const [confidence, setConfidence] = useState(null);
  const [revealed, setRevealed] = useState(null);
  const [error, setError] = useState(null);
  const [show, setShow] = useState('a');
  const t0 = useRef(Date.now());
  const pre = useRef(null);
  const { run, busy, progress } = useRunner(tasks, programKey, arenaSeed);

  // Prepare both robots while the participant decides; nothing is shown yet.
  useEffect(() => {
    if (pre.current) return;               // development mode mounts twice
    pre.current = (async () => [await run(task.a), await run(task.b)])();
    pre.current.catch((e) => setError(e.message));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const submit = async () => {
    const decisionMs = Date.now() - t0.current;
    try {
      const [ra, rb] = await pre.current;
      const va = ra.metrics[task.metric];
      const vb = rb.metrics[task.metric];
      const actual = (task.better === 'higher' ? va > vb : va < vb) ? 'a' : 'b';
      setRevealed({ ra, rb, actual });
      log('prediction', { question: task.question, metric: task.metric, choice, confidence,
        correct: choice === actual, actual, a: task.a, b: task.b, valueA: va, valueB: vb,
        transfer: !!task.transfer, decisionMs });
    } catch (e) { setError(e.message); }
  };

  return (
    <TaskLayout
      left={(
        <>
          <Goal title={task.title} text={task.question} />
          <div className="study-ab">
            {['a', 'b'].map((k) => (
              <div key={k} className={`study-ab-col ${revealed?.actual === k ? 'study-actual' : ''}`}>
                <h3>Robot {k.toUpperCase()}</h3>
                <ControlPanel iface={block.iface} tasks={tasks} config={{ ...tasks.locked, ...task[k] }} readOnly compact />
              </div>
            ))}
          </div>
          {!revealed ? (
            <>
              <fieldset className="study-q">
                <legend>Your answer</legend>
                {['a', 'b'].map((k) => (
                  <label key={k} className="study-radio">
                    <input type="radio" name="choice" checked={choice === k} onChange={() => setChoice(k)} />
                    Robot {k.toUpperCase()}
                  </label>
                ))}
              </fieldset>
              <Likert label="How confident are you?" low="Guessing" high="Certain" value={confidence} onChange={setConfidence} />
              <button disabled={!choice || !confidence} onClick={submit}>Check answer</button>
            </>
          ) : (
            <>
              <p className="study-verdict">
                {choice === revealed.actual ? 'Correct.' : 'Not this time.'} Robot {revealed.actual.toUpperCase()} {
                  task.better === 'higher' ? 'had the higher' : 'had the lower'} value.
              </p>
              <button onClick={onDone}>Next</button>
            </>
          )}
          {error && <p className="sim-error">{error}</p>}
        </>
      )}
      centre={revealed ? (
        <div className="study-reveal">
          <div className="sim-view-toggle">
            {['a', 'b'].map((k) => (
              <button key={k} className={show === k ? 'active' : ''} onClick={() => setShow(k)}>Robot {k.toUpperCase()}</button>
            ))}
          </div>
          <RobotView result={show === 'a' ? revealed.ra : revealed.rb} tasks={tasks}
            compare={{ a: revealed.ra.metrics, b: revealed.rb.metrics, highlight: task.metric }} />
        </div>
      ) : (
        <div className="sim-placeholder">{busy && progress ? 'Preparing robots…' : 'Make your prediction, then check it.'}</div>
      )}
      right={null}
    />
  );
}

function ExplainTask({ tasks, task, block, log, onDone, programKey, arenaSeed, inspectorVisible }) {
  const [result, setResult] = useState(null);
  const [text, setText] = useState('');
  const [error, setError] = useState(null);
  const t0 = useRef(Date.now());
  const config = { ...tasks.locked, ...task.config };
  const { run, busy, progress } = useRunner(tasks, programKey, arenaSeed);
  const started = useRef(false);
  useEffect(() => {
    if (started.current) return;           // development mode mounts twice
    started.current = true;
    run(task.config).then(setResult).catch((e) => setError(e.message));
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <TaskLayout
      left={(
        <>
          <Goal title={task.title} text={task.prompt} />
          <ControlPanel iface={block.iface} tasks={tasks} config={config} readOnly />
          <textarea className="study-text" rows={8} value={text} onChange={(e) => setText(e.target.value)}
            placeholder="Write your explanation here." />
          <button disabled={text.trim().length < 20} onClick={() => {
            log('explanation', { text, config, timeMs: Date.now() - t0.current, inspector: inspectorVisible });
            onDone();
          }}>Submit</button>
          {error && <p className="sim-error">{error}</p>}
        </>
      )}
      centre={<RobotView result={result} busy={busy} progress={progress} tasks={tasks} />}
      right={inspectorVisible ? <StudyInspector tasks={tasks} programKey={programKey} config={config} log={log} /> : null}
    />
  );
}

function Questionnaire({ tasks, block, log, onDone }) {
  const items = useMemo(() => [
    ...tasks.sus.map((q, i) => ({ id: `sus${i + 1}`, q })),
    ...tasks.customItems.map((q, i) => ({ id: `c${i + 1}`, q })),
  ], [tasks]);
  const [a, setA] = useState({});
  const complete = items.every((it) => a[it.id]);
  const submit = () => {
    // SUS: odd items score-1, even items 5-score, sum x 2.5 (0-100).
    const sus = tasks.sus.reduce((s, _, i) => s + (i % 2 === 0 ? a[`sus${i + 1}`] - 1 : 5 - a[`sus${i + 1}`]), 0) * 2.5;
    log('questionnaire', { answers: a, sus });
    onDone();
  };
  return (
    <div className="study-card study-wide">
      <h2>About the {IFACE_NAME[block.iface].toLowerCase()}</h2>
      <p>Thinking only about the part you just finished, how much do you agree with each statement?</p>
      {items.map((it, i) => (
        <Likert key={it.id} label={`${i + 1}. ${it.q}`} low="Strongly disagree" high="Strongly agree"
          value={a[it.id]} onChange={(v) => setA({ ...a, [it.id]: v })} />
      ))}
      <button disabled={!complete} onClick={submit}>Continue</button>
    </div>
  );
}

// ── shared pieces ────────────────────────────────────────────────────────────

function TaskLayout({ left, centre, right }) {
  return (
    <div className={`study-task ${right ? 'with-right' : ''}`}>
      <section className="study-left">{left}</section>
      <section className="study-centre">{centre}</section>
      {right && <aside className="study-right">{right}</aside>}
    </div>
  );
}

function Goal({ title, text }) {
  return (
    <div className="study-goal">
      <h2>{title}</h2>
      <p>{text}</p>
    </div>
  );
}

function ProgramBox({ source }) {
  return (
    <details className="study-program">
      <summary>The robot's program (fixed)</summary>
      <pre className="code-block">{source}</pre>
    </details>
  );
}

// Kobe shows priorities; the baseline shows the same values under RL names.
// Controls not editable in the study are shown, locked, with their help text.
export function ControlPanel({ iface, tasks, config, onChange, readOnly = false, compact = false }) {
  const defs = tasks.controls[iface];
  const editable = new Set(tasks.editable[iface]);
  const step = tasks.editable.step;
  return (
    <div className={`study-controls ${compact ? 'compact' : ''}`}>
      {defs.map((c) => {
        const isEditable = !readOnly && editable.has(c.key);
        if (compact && !editable.has(c.key)) return null;
        const value = c.maps ? config[c.maps] : c.default;
        return (
          <div key={c.key} className={`study-control ${isEditable ? '' : 'locked'}`}>
            <div className="study-control-head">
              <span>{c.label}</span>
              <b>{c.options ? String(value) : Number(value).toFixed(2)}</b>
            </div>
            {!c.options && (
              <input type="range" min={0} max={1} step={step} value={value}
                disabled={!isEditable} aria-label={c.label}
                onChange={(e) => onChange && onChange(c.maps, Number(e.target.value))} />
            )}
            {!compact && <p className="study-help">{c.help}{!isEditable && !readOnly ? ' (Fixed in this study.)' : ''}</p>}
          </div>
        );
      })}
    </div>
  );
}

function RobotView({ result, busy, progress, tasks, hint, compare, stale = false }) {
  if (busy) {
    const pct = progress?.total ? Math.round((progress.step / progress.total) * 100) : null;
    return (
      <div className="sim-placeholder">
        {pct === null ? 'Preparing the robot…' : `Training this robot for the first time… ${pct}%`}
      </div>
    );
  }
  if (!result) return <div className="sim-placeholder">{hint}</div>;
  return (
    <div className={`study-robot ${stale ? 'study-stale' : ''}`}>
      {stale && (
        <p className="study-stale-note">
          This is the robot for your previous settings. Press Run to see the robot for your current settings.
        </p>
      )}
      <ArenaReplay rollout={result.rollout} showStatus />
      <table className="sim-results">
        <thead>
          <tr><th />{compare ? <><th>Robot A</th><th>Robot B</th></> : <th>This robot</th>}</tr>
        </thead>
        <tbody>
          {tasks.metrics.map((m) => (
            <tr key={m.key} className={compare?.highlight === m.key ? 'study-hl' : ''}>
              <th scope="row">{m.label}{m.unit ? ` (${m.unit})` : ''}</th>
              {compare ? (
                <><td>{fmt(compare.a[m.key], m)}</td><td>{fmt(compare.b[m.key], m)}</td></>
              ) : <td>{fmt(result.metrics[m.key], m)}</td>}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="hint-text">Averages over {result.metrics.episodes} test arenas. The replay shows one of them.</p>
    </div>
  );
}

function fmt(v, m) {
  return v === undefined || v === null ? '—' : Number(v).toFixed(m.digits ?? 1);
}

function Likert({ label, low, high, value, onChange }) {
  return (
    <fieldset className="study-likert">
      <legend>{label}</legend>
      <span className="study-small">{low}</span>
      {[1, 2, 3, 4, 5].map((v) => (
        <label key={v} className="study-likert-opt">
          <input type="radio" checked={value === v} onChange={() => onChange(v)} />
          <span>{v}</span>
        </label>
      ))}
      <span className="study-small">{high}</span>
    </fieldset>
  );
}

function StudyInspector({ tasks, programKey, config, log }) {
  const [exp, setExp] = useState(null);
  const key = JSON.stringify(config);
  useEffect(() => {
    let live = true;
    const id = setTimeout(() => {
      window.kobe.studyExplain({ program: tasks.programs[programKey], config })
        .then((e) => { if (live) setExp(e); }).catch(() => {});
    }, 250);
    return () => { live = false; clearTimeout(id); };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="study-inspector">
      <div className="pane-header">Inspector</div>
      <div className="study-inspector-body">
        <Inspector explanation={exp} empty="Loading the explanation…"
          onOpenSection={(s) => log('inspector_open', { section: s })} />
      </div>
    </div>
  );
}
