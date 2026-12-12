import { app, BrowserWindow, ipcMain } from 'electron';
import path from 'path';
import { fileURLToPath } from 'url';
import { spawn } from 'child_process';
import fs from 'fs';
import os from 'os';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..', '..');
const isDev = !app.isPackaged;
// Study mode: `npm run study` (or `electron . --study`) opens the study window
// instead of the editor. Participant data goes to study/data/<participant>.jsonl.
const isStudy = process.argv.includes('--study') || process.env.KOBE_STUDY === '1';
const STUDY_DIR = path.join(ROOT, 'study');
// KOBE_STUDY_TASKS points at another task file (pilots, quick tests).
const STUDY_TASKS = process.env.KOBE_STUDY_TASKS || path.join(STUDY_DIR, 'tasks.json');

function pythonCmd() {
  return process.platform === 'win32' ? 'python' : 'python3';
}

function runPython(script, payload) {
  return new Promise((resolve, reject) => {
    const proc = spawn(
      pythonCmd(),
      [path.join(ROOT, 'ipc', script)],
      {
        cwd: ROOT,
        stdio: ['pipe', 'pipe', 'pipe'],
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
      },
    );

    let stdout = '';
    let stderr = '';

    proc.stdout.on('data', (chunk) => { stdout += chunk.toString(); });
    proc.stderr.on('data', (chunk) => { stderr += chunk.toString(); });

    proc.on('error', reject);
    proc.on('close', (code) => {
      if (code !== 0 && !stdout.trim()) {
        reject(new Error(stderr || `Python exited with code ${code}`));
        return;
      }
      resolve({ stdout, stderr, code });
    });

    proc.stdin.write(JSON.stringify(payload));
    proc.stdin.end();
  });
}

function parseJsonResponse(stdout) {
  const trimmed = stdout.trim();
  if (!trimmed) throw new Error('Empty response from Python');

  // Single JSON object (pipeline) or last line may be the final object
  try {
    return JSON.parse(trimmed);
  } catch {
    const lines = trimmed.split('\n').filter(Boolean);
    for (let i = lines.length - 1; i >= 0; i--) {
      try {
        return JSON.parse(lines[i]);
      } catch {
        // keep searching
      }
    }
    throw new Error(`Could not parse JSON from Python output: ${trimmed.slice(0, 200)}`);
  }
}

const WEB_PREFS = {
  preload: path.join(__dirname, 'preload.cjs'),
  contextIsolation: true,
  nodeIntegration: false,
};

let mainWindow = null;
let simWindow = null;
let simReady = false;
let pendingSimProgram = null;

function loadView(win, view) {
  if (isDev) {
    win.loadURL(view ? `http://localhost:5173/?view=${view}` : 'http://localhost:5173');
  } else {
    const file = path.join(__dirname, '..', 'dist', 'index.html');
    win.loadFile(file, view ? { query: { view } } : undefined);
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({ width: 1400, height: 900, webPreferences: WEB_PREFS });
  loadView(mainWindow, null);
  if (isDev) mainWindow.webContents.openDevTools({ mode: 'detach' });
  mainWindow.on('closed', () => {
    mainWindow = null;
    if (simWindow) simWindow.close();
  });
}

// ── Simulator window ─────────────────────────────────────────────────────────
// One simulator window at a time. "Run in Simulator" in the editor opens it (or
// brings it forward) and hands it the compiled program; the simulator window
// then runs and trains on its own.

function openSimulator(program) {
  pendingSimProgram = program;
  if (simWindow && !simWindow.isDestroyed()) {
    if (simReady) simWindow.webContents.send('kobe:sim-program', program);
    if (simWindow.isMinimized()) simWindow.restore();
    simWindow.focus();
    return;
  }
  simReady = false;
  simWindow = new BrowserWindow({
    width: 1180,
    height: 820,
    minWidth: 900,
    minHeight: 640,
    title: 'Kobe Simulator',
    webPreferences: WEB_PREFS,
  });
  loadView(simWindow, 'simulator');
  const contentsId = simWindow.webContents.id;
  simWindow.on('closed', () => {
    stopTraining(contentsId, true);
    simWindow = null;
    simReady = false;
  });
}

ipcMain.handle('kobe:open-simulator', async (_evt, program) => {
  openSimulator(program);
  return true;
});

// The simulator window asks for its program once its page has loaded.
ipcMain.handle('kobe:sim-ready', async () => {
  simReady = true;
  return pendingSimProgram;
});

ipcMain.handle('kobe:simulate', async (_evt, payload) => {
  const { stdout } = await runPython('simulate_ipc.py', payload);
  const result = parseJsonResponse(stdout);
  if (result.error) throw new Error(result.error);
  return result;
});

// ── Training (cancellable) ───────────────────────────────────────────────────
// Each window can run one training job. Stopping creates a stop file that the
// trainer polls; it then evaluates what it has learned so far and replies
// normally. Closing the window kills the process outright.

const trainingJobs = new Map();   // webContents id -> { proc, stopFile }

function stopTraining(contentsId, kill = false) {
  const job = trainingJobs.get(contentsId);
  if (!job) return false;
  try { fs.writeFileSync(job.stopFile, 'stop'); } catch { /* ignore */ }
  if (kill) job.proc.kill();
  return true;
}

ipcMain.handle('kobe:train-stop', async (evt) => stopTraining(evt.sender.id));

ipcMain.handle('kobe:compile', async (_evt, payload) => {
  const { stdout, stderr } = await runPython('pipeline_ipc.py', payload);
  const result = parseJsonResponse(stdout);
  if (result.error) throw new Error(result.error);
  return result;
});

ipcMain.handle('kobe:train', async (evt, payload) => {
  const contentsId = evt.sender.id;
  if (trainingJobs.has(contentsId)) throw new Error('Training is already running.');
  const stopFile = path.join(os.tmpdir(), `kobe-stop-${process.pid}-${contentsId}-${Date.now()}`);
  return new Promise((resolve, reject) => {
    const proc = spawn(
      pythonCmd(),
      [path.join(ROOT, 'ipc', 'train_ipc.py')],
      {
        cwd: ROOT,
        stdio: ['pipe', 'pipe', 'pipe'],
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
      },
    );

    trainingJobs.set(contentsId, { proc, stopFile });
    const finish = () => {
      if (trainingJobs.get(contentsId)?.proc === proc) trainingJobs.delete(contentsId);
      fs.rm(stopFile, { force: true }, () => {});
    };

    let stderr = '';
    let pending = '';   // stdout arrives in arbitrary chunks; the final 'done' line
                        // carries the replay rollout and spans many of them

    proc.stderr.on('data', (chunk) => {
      stderr += chunk.toString();
    });

    proc.stdout.on('data', (chunk) => {
      pending += chunk.toString();
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines.filter(Boolean)) {
        try {
          const msg = JSON.parse(line);
          if (msg.type === 'done') {
            finish();
            resolve(msg);
          } else if (msg.type === 'error') {
            finish();
            reject(new Error(msg.error || 'Training failed'));
          } else if (!evt.sender.isDestroyed()) {
            evt.sender.send('kobe:train-progress', msg);
          }
        } catch {
          // ignore non-JSON noise
        }
      }
    });

    proc.on('error', (err) => { finish(); reject(err); });
    proc.on('close', (code) => {
      finish();
      if (code !== 0) {
        reject(new Error(stderr || `Training process exited with code ${code}`));
      }
    });

    proc.stdin.write(JSON.stringify({ ...payload, stopFile }));
    proc.stdin.end();
  });
});

// ── Study mode ───────────────────────────────────────────────────────────────

let studyWindow = null;

function createStudyWindow() {
  studyWindow = new BrowserWindow({
    width: 1360, height: 900, minWidth: 1100, minHeight: 720,
    title: 'Kobe Study', webPreferences: WEB_PREFS,
  });
  loadView(studyWindow, 'study');
  studyWindow.on('closed', () => { studyWindow = null; });
}

ipcMain.handle('study:tasks', async () => {
  const tasks = JSON.parse(fs.readFileSync(STUDY_TASKS, 'utf8'));
  tasks.controls = JSON.parse(fs.readFileSync(path.join(STUDY_DIR, 'controls.json'), 'utf8'));
  return tasks;
});

// One JSON object per line, appended as it happens, so nothing is lost if the
// app is closed mid-session. The participant id is sanitised for the filename.
ipcMain.handle('study:log', async (_evt, participant, event) => {
  const safe = String(participant || 'unknown').replace(/[^A-Za-z0-9_-]/g, '_');
  const dir = path.join(STUDY_DIR, 'data');
  fs.mkdirSync(dir, { recursive: true });
  const line = JSON.stringify({ t: new Date().toISOString(), ...event }) + '\n';
  fs.appendFileSync(path.join(dir, `${safe}.jsonl`), line);
  return path.join(dir, `${safe}.jsonl`);
});

ipcMain.handle('study:explain', async (_evt, payload) => {
  const { stdout } = await runPython('explain_ipc.py', payload);
  const result = parseJsonResponse(stdout);
  if (result.error) throw new Error(result.error);
  return result;
});

// Run one configuration: cached robots return in a couple of seconds; a cache
// miss trains (progress events on 'study:progress'). Same stop-file mechanism
// as training in the simulator window.
ipcMain.handle('study:run', async (evt, payload) => {
  const contentsId = evt.sender.id;
  if (trainingJobs.has(contentsId)) throw new Error('A robot is already being prepared.');
  const stopFile = path.join(os.tmpdir(), `kobe-study-stop-${process.pid}-${contentsId}-${Date.now()}`);
  return new Promise((resolve, reject) => {
    const proc = spawn(pythonCmd(), [path.join(ROOT, 'ipc', 'study_ipc.py')], {
      cwd: ROOT, stdio: ['pipe', 'pipe', 'pipe'], env: { ...process.env, PYTHONUNBUFFERED: '1' },
    });
    trainingJobs.set(contentsId, { proc, stopFile });
    // Release the job as soon as its result arrives, not when the process
    // exits a moment later: a prediction task starts robot B the instant
    // robot A's result is in.
    const finish = () => {
      if (trainingJobs.get(contentsId)?.proc === proc) trainingJobs.delete(contentsId);
      fs.rm(stopFile, { force: true }, () => {});
    };
    let stderr = '';
    let pending = '';
    proc.stderr.on('data', (c) => { stderr += c.toString(); });
    proc.stdout.on('data', (chunk) => {
      pending += chunk.toString();
      const lines = pending.split('\n');
      pending = lines.pop();
      for (const line of lines.filter(Boolean)) {
        try {
          const msg = JSON.parse(line);
          if (msg.type === 'done') { finish(); resolve(msg); }
          else if (msg.type === 'error') { finish(); reject(new Error(msg.error || 'Run failed')); }
          else if (!evt.sender.isDestroyed()) evt.sender.send('study:progress', msg);
        } catch { /* ignore non-JSON noise */ }
      }
    });
    proc.on('error', (err) => { finish(); reject(err); });
    proc.on('close', (code) => {
      finish();
      if (code !== 0) reject(new Error(stderr || `Study run exited with code ${code}`));
    });
    proc.stdin.write(JSON.stringify({ ...payload, stopFile }));
    proc.stdin.end();
  });
});

app.whenReady().then(() => {
  if (isStudy) {
    createStudyWindow();
    return;
  }
  createWindow();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});