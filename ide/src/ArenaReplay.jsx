import { useEffect, useRef, useState } from 'react';

// Plays back one recorded arena episode (simulate.run_episode).
// rollout = { world: {width, height, obstacles, patches, uvLamp, soundSource,
//                     robotRadius}, frames: [{t, x, y, theta, cmd, dir, collision,
//                     contact, dist, readings, policy}], dt, metrics }
//
// Props
//   rollout     the episode to play
//   ghost       optional second episode on the same arena, drawn as a faint
//               trail for comparison (e.g. the program as written)
//   onFrame     called with the frame currently shown
//   showStatus  show the one-line status under the controls (default true)

const PATCH_FILL = {
  red: '#c0392b', green: '#27ae60', blue: '#2e86de', yellow: '#f1c40f',
  orange: '#e67e22', black: '#111', white: '#ddd',
};

const CMD_LABEL = {
  walk: 'walk', run: 'run', turn: 'turn', stop: 'stop', wait: 'wait', idle: 'checking sensors',
};

export function commandLabel(f) {
  if (!f) return '';
  const base = CMD_LABEL[f.cmd] || f.cmd;
  return f.dir && f.cmd !== 'stop' && f.cmd !== 'wait' ? `${base} ${f.dir}` : base;
}

export default function ArenaReplay({ rollout, ghost = null, onFrame, showStatus = true }) {
  const canvasRef = useRef(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(2);
  const [width, setWidth] = useState(0);
  const frames = rollout?.frames || [];
  const last = Math.max(frames.length - 1, 0);

  useEffect(() => {
    setFrame(0);
    setPlaying(true);
  }, [rollout]);

  useEffect(() => {
    if (!playing || frames.length === 0) return undefined;
    const ms = ((rollout?.dt || 0.1) * 1000) / speed;
    const id = setInterval(() => {
      setFrame((f) => {
        if (f >= last) {
          setPlaying(false);
          return f;
        }
        return f + 1;
      });
    }, ms);
    return () => clearInterval(id);
  }, [playing, speed, last, rollout, frames.length]);

  // Redraw when the window (and so the canvas) is resized.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver(() => setWidth(canvas.clientWidth));
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [rollout]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !rollout || frames.length === 0) return;
    draw(canvas, rollout, Math.min(frame, last), ghost);
  }, [rollout, ghost, frame, last, width, frames.length]);

  const f = frames[Math.min(frame, last)];
  useEffect(() => {
    if (onFrame && f) onFrame(f);
  }, [f, onFrame]);

  if (!rollout || frames.length === 0) return null;
  const collisionsSoFar = frames.slice(0, frame + 1).filter((x) => x.collision).length;

  return (
    <div className="replay">
      <canvas ref={canvasRef} className="replay-canvas" />
      <div className="replay-controls">
        <button
          className="secondary"
          onClick={() => {
            if (frame >= last) setFrame(0);
            setPlaying((p) => !p || frame >= last);
          }}
        >
          {playing ? 'Pause' : frame >= last ? 'Replay' : 'Play'}
        </button>
        <input
          type="range"
          min={0}
          max={last}
          value={frame}
          aria-label="Replay position"
          onChange={(e) => {
            setPlaying(false);
            setFrame(Number(e.target.value));
          }}
        />
        <span className="replay-time">{((f.t || 0) * (rollout.dt || 0.1)).toFixed(1)} s</span>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Playback speed">
          <option value={1}>1×</option>
          <option value={2}>2×</option>
          <option value={4}>4×</option>
        </select>
      </div>
      {showStatus && (
        <div className="replay-status">
          <span>{commandLabel(f)}</span>
          <span>sonar {f.dist} cm</span>
          <span className={collisionsSoFar ? 'replay-bad' : ''}>
            {collisionsSoFar} collision{collisionsSoFar === 1 ? '' : 's'}
          </span>
        </div>
      )}
      <div className="replay-legend">
        <span><i style={{ background: '#4a4f57' }} />obstacle</span>
        {rollout.world?.finish && <span><i style={{ background: '#f2d14c' }} />finish</span>}
        <span><i className="ring" style={{ borderColor: '#8e44ad' }} />UV lamp</span>
        <span><i className="ring" style={{ borderColor: '#d35400' }} />sound source</span>
        <span><i style={{ background: '#e5534b' }} />collision</span>
        {ghost && <span><i className="dash" />program as written</span>}
      </div>
    </div>
  );
}

export function draw(canvas, rollout, frameIdx, ghost = null) {
  const { world, frames } = rollout;
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 400;
  const scale = cssW / world.width;
  const cssH = world.height * scale;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr * scale, 0, 0, -dpr * scale, 0, cssH * dpr); // y up, cm units

  ctx.fillStyle = '#f4f1ea';
  ctx.fillRect(0, 0, world.width, world.height);

  // 10 cm grid, the cells "curiosity" counts
  ctx.strokeStyle = 'rgba(0,0,0,0.05)';
  ctx.lineWidth = 0.3;
  for (let x = 10; x < world.width; x += 10) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, world.height); ctx.stroke();
  }
  for (let y = 10; y < world.height; y += 10) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(world.width, y); ctx.stroke();
  }

  for (const p of world.patches || []) {
    ctx.fillStyle = PATCH_FILL[p.colour] || '#999';
    ctx.globalAlpha = 0.55;
    ctx.fillRect(p.x0, p.y0, p.x1 - p.x0, p.y1 - p.y0);
    ctx.globalAlpha = 1;
  }

  if (world.finish) finishZone(ctx, world.finish, dpr * scale, cssH * dpr);

  marker(ctx, world.uvLamp, '#8e44ad');
  marker(ctx, world.soundSource, '#d35400');

  ctx.fillStyle = '#4a4f57';
  for (const o of world.obstacles || []) {
    ctx.fillRect(o.x0, o.y0, o.x1 - o.x0, o.y1 - o.y0);
  }

  ctx.strokeStyle = '#2c3038';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, world.width - 2, world.height - 2);

  // comparison trail (whole episode)
  if (ghost?.frames?.length) {
    ctx.strokeStyle = 'rgba(60,60,60,0.45)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 2]);
    path(ctx, ghost.frames);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // trail so far
  ctx.strokeStyle = '#2f81f7';
  ctx.lineWidth = 1.2;
  path(ctx, frames.slice(0, frameIdx + 1));
  ctx.stroke();

  ctx.fillStyle = '#e5534b';
  for (const fr of frames.slice(0, frameIdx + 1)) {
    if (fr.collision) {
      ctx.beginPath();
      ctx.arc(fr.x, fr.y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // robot
  const f = frames[frameIdx];
  const r = world.robotRadius || 7;
  if (typeof f.dist === 'number') {
    ctx.strokeStyle = 'rgba(31,111,235,0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(f.x, f.y);
    const reach = f.dist + 6;
    ctx.lineTo(f.x + Math.cos(f.theta) * reach, f.y + Math.sin(f.theta) * reach);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.fillStyle = f.contact ? '#e5534b' : '#1f6feb';
  ctx.beginPath();
  ctx.arc(f.x, f.y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(f.x, f.y);
  ctx.lineTo(f.x + Math.cos(f.theta) * r, f.y + Math.sin(f.theta) * r);
  ctx.stroke();
}

function path(ctx, frames) {
  ctx.beginPath();
  frames.forEach((fr, i) => {
    if (i === 0) ctx.moveTo(fr.x, fr.y);
    else ctx.lineTo(fr.x, fr.y);
  });
}

// The course's finish zone: a chequered strip on its left edge and an upright
// FINISH label (text is drawn with the y-flip undone so it isn't mirrored).
function finishZone(ctx, z, k, hPx) {
  const sq = 5;
  for (let y = z.y0, row = 0; y < z.y1; y += sq, row += 1) {
    for (let col = 0; col < 2; col += 1) {
      ctx.fillStyle = (row + col) % 2 ? '#2c3038' : '#ffffff';
      ctx.fillRect(z.x0 + col * sq, y, sq, Math.min(sq, z.y1 - y));
    }
  }
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const cx = ((z.x0 + sq * 2 + z.x1) / 2) * k;
  const cy = hPx - ((z.y0 + z.y1) / 2) * k;
  ctx.translate(cx, cy);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = 'rgba(120, 90, 0, 0.75)';
  ctx.font = `700 ${Math.round(9 * k)}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('FINISH', 0, 0);
  ctx.restore();
}

function marker(ctx, pt, colour) {
  if (!pt) return;
  ctx.strokeStyle = colour;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(pt[0], pt[1], 4, 0, Math.PI * 2);
  ctx.stroke();
}
