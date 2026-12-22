import { useCallback, useEffect, useRef, useState } from 'react';
import BlockEditor from './BlockEditor';
import Inspector from './Inspector';
import { DEFAULT_WORKSPACE_XML } from './blockly/blocks';
import obstacleCourseXml from './blockly/examples/obstacle_course.xml?raw';

const EXAMPLES = [
  { key: 'starter', label: 'Starter program', xml: DEFAULT_WORKSPACE_XML },
  { key: 'obstacle', label: 'Obstacle course', xml: obstacleCourseXml },
];

const TAB_KEYS = ['explanation', 'diagnostics', 'ir', 'generated'];
const POLICY_KEYS = ['curiosity', 'safety', 'comfort', 'efficiency'];

function App() {
  const [source, setSource] = useState('');
  const [fileError, setFileError] = useState(null);
  const editorRef = useRef(null);
  const fileInputRef = useRef(null);

  const loadBlocks = (xml) => {
    try {
      editorRef.current.loadXml(xml);
      setFileError(null);
    } catch (e) {
      setFileError(`Couldn't open that file: ${e.message}`);
    }
  };

  const openFile = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) loadBlocks(await file.text());
  };

  const saveFile = () => {
    const blob = new Blob([editorRef.current.getXml()], { type: 'application/xml' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'my-program.kobe.xml';
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const [compileResult, setCompileResult] = useState(null);
  const [activeTab, setActiveTab] = useState('explanation');
  const [generatedFile, setGeneratedFile] = useState('train');
  const [simOpened, setSimOpened] = useState(false);
  const [error, setError] = useState(null);
  const [compiledSource, setCompiledSource] = useState(null);   // the source compileResult belongs to
  const debounceRef = useRef(null);
  const compileSeq = useRef(0);

  const compile = useCallback(async (text) => {
    if (!window.kobe) {
      setError('Not running in Electron — IPC unavailable.');
      return;
    }
    const seq = ++compileSeq.current;
    try {
      setError(null);
      const result = await window.kobe.compile({ source: text, trialLevel: 2, target: 'rl' });
      if (seq !== compileSeq.current) return;   // a newer edit is already compiling
      setCompileResult(result);
      setCompiledSource(text);
    } catch (err) {
      if (seq === compileSeq.current) setError(err.message);
    }
  }, []);

  useEffect(() => {
    clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => compile(source), 400);
    return () => clearTimeout(debounceRef.current);
  }, [source, compile]);

  // Hand the compiled program to the simulator window (opens it, or brings it
  // forward with the new program if it is already open).
  const openSimulator = async () => {
    if (!upToDate || !compileResult || compileResult.blocked || !compileResult.ir) return;
    try {
      setError(null);
      await window.kobe.openSimulator({
        ir: compileResult.ir,
        priorities: compileResult.priorities,
        algorithm: compileResult.algorithm || 'SAC',
        hardware: compileResult.hardware || null,
      });
      setSimOpened(true);
    } catch (err) {
      setError(err.message);
    }
  };

  const blocked = compileResult?.blocked;
  // The blocks changed since the last compile finished: running now would send
  // the previous program to the simulator.
  const upToDate = compiledSource === source;
  const diagnostics = compileResult?.diagnostics || [];
  const codeFiles = compileResult?.code || {};
  const priorities = compileResult?.priorities;
  const algorithm = compileResult?.algorithm || 'SAC';

  return (
    <div className="app">
      <header className="toolbar">
        <h1>Kobe IDE</h1>
        <span className="chip">{algorithm}</span>
        <span className="chip">{compileResult?.hardware?.target || 'EV3'}</span>
        <div className="spacer" />
        <button className="secondary" onClick={() => compile(source)}>
          Recompile
        </button>
        <button onClick={openSimulator} disabled={!upToDate || blocked || !compileResult?.ir}>
          {upToDate ? 'Run in Simulator' : 'Compiling…'}
        </button>
      </header>

      <div className="main">
        <section className="editor-pane">
          <div className="pane-header editor-header">
            <span>Kobe Program</span>
            <div className="editor-actions">
              <select
                aria-label="Load an example"
                value=""
                onChange={(e) => {
                  const ex = EXAMPLES.find((x) => x.key === e.target.value);
                  if (ex) loadBlocks(ex.xml);
                }}
              >
                <option value="" disabled>Examples…</option>
                {EXAMPLES.map((ex) => <option key={ex.key} value={ex.key}>{ex.label}</option>)}
              </select>
              <button className="secondary small" onClick={() => fileInputRef.current?.click()}>Open…</button>
              <button className="secondary small" onClick={saveFile}>Save…</button>
              <input ref={fileInputRef} type="file" accept=".xml" hidden onChange={openFile} />
            </div>
          </div>
          {fileError && <p className="editor-error">{fileError}</p>}
          <div className="editor-wrap">
            <BlockEditor ref={editorRef} onSourceChange={setSource} />
          </div>

          <div className="sim-panel">
            <div className="pane-header">Robot goals</div>
            <div className="sim-body">
              {error && <p className="sim-error">{error}</p>}
              <div className="sim-idle">
                <p className="empty">
                  {blocked
                    ? 'Fix the warnings, then press Run in Simulator.'
                    : compileResult?.ir
                      ? simOpened
                        ? 'Changed something? Press Run in Simulator again to send it to the simulator window.'
                        : 'Press Run in Simulator to try your program in a new window.'
                      : 'Build a program to begin.'}
                </p>
                {priorities && (
                  <div className="priority-readout">
                    {POLICY_KEYS.map((k) => (
                      <div key={k} className="priority-row">
                        <span>{k}</span>
                        <span>{Number(priorities[k] ?? 0).toFixed(2)}</span>
                      </div>
                    ))}
                    <span className="hint-text">Set these in the policy block.</span>
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>

        <aside className="inspector">
          <div className="pane-header">What did Kobe generate?</div>
          <div className="tabs">
            {TAB_KEYS.map((tab) => (
              <div
                key={tab}
                className={`tab ${activeTab === tab ? 'active' : ''}`}
                onClick={() => setActiveTab(tab)}
              >
                {tab === 'ir' ? 'IR' : tab.charAt(0).toUpperCase() + tab.slice(1)}
              </div>
            ))}
          </div>

          <div className="tab-panel">
            {activeTab === 'explanation' && (
              <Inspector explanation={compileResult?.explanation} />
            )}

            {activeTab === 'diagnostics' && (
              diagnostics.length === 0 ? (
                <p className="empty">No diagnostics — program looks good.</p>
              ) : (
                <ul className="diagnostics">
                  {diagnostics.map((d, i) => (
                    <li key={i} className={d.severity}>
                      <div>{d.message}</div>
                      <div className="loc">line {d.line}, col {d.col}</div>
                    </li>
                  ))}
                </ul>
              )
            )}

            {activeTab === 'ir' && (
              compileResult?.ir ? (
                <pre className="code-block">{JSON.stringify(compileResult.ir, null, 2)}</pre>
              ) : (
                <p className="empty">Compile to see IR.</p>
              )
            )}

            {activeTab === 'generated' && (
              <>
                <div className="meta-row">
                  {['client', 'environment', 'train'].map((f) => (
                    <button
                      key={f}
                      className="secondary"
                      onClick={() => setGeneratedFile(f)}
                      style={{ opacity: generatedFile === f ? 1 : 0.6 }}
                    >
                      {f}.py
                    </button>
                  ))}
                </div>
                {codeFiles[generatedFile] ? (
                  <pre className="code-block">{codeFiles[generatedFile]}</pre>
                ) : (
                  <p className="empty">Generated code appears after a clean compile.</p>
                )}
              </>
            )}
          </div>
        </aside>
      </div>

      <footer className="status-bar">
        {error && <span style={{ color: 'var(--error)' }}>{error}</span>}
        {!error && !upToDate && <span>Compiling your blocks…</span>}
        {!error && upToDate && blocked && <span className="blocked">Fix the warnings before running</span>}
        {!error && upToDate && !blocked && compileResult?.ir && (
          <span className="ready">Ready to run</span>
        )}
      </footer>
    </div>
  );
}

export default App;