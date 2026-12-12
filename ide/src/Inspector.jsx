// Inspector: the plain-language explanation produced by explain.py.
// Used as a tab in the editor window and as a panel in the simulator window.
// `explanation` is the object returned by explain.explain(ir, priorities).
// `onOpenSection` (optional) is called with a section id when the reader opens
// one, so study mode can log what participants looked at.

import { useState } from 'react';

const SECTIONS = [
  { id: 'priorities', open: true },
  { id: 'program', open: false },
  { id: 'learning', open: false },
  { id: 'sensors', open: false },
];

export default function Inspector({ explanation, onOpenSection, empty = 'The explanation appears after a clean compile.' }) {
  const [open, setOpen] = useState(() =>
    Object.fromEntries(SECTIONS.map((s) => [s.id, s.open])));

  if (!explanation) {
    return <p className="empty">{empty}</p>;
  }

  const toggle = (id) => {
    setOpen((o) => {
      const next = { ...o, [id]: !o[id] };
      if (next[id] && onOpenSection) onOpenSection(id);
      return next;
    });
  };

  const e = explanation;
  return (
    <div className="explain">
      <p className="explain-summary">{e.summary}</p>

      <Section id="priorities" title={e.priorities.heading} open={open.priorities} onToggle={toggle}>
        <ul className="explain-prio">
          {e.priorities.rows.map((r) => (
            <li key={r.key}>
              <div className="explain-prio-head">
                <span className="explain-prio-name">{r.label}</span>
                <span className="explain-prio-value">{r.value.toFixed(2)}</span>
              </div>
              <div className="explain-bar" aria-hidden="true">
                <div className="explain-bar-fill" style={{ width: `${Math.round(r.value * 100)}%` }} />
              </div>
              <p className="explain-reading">{r.reading}</p>
              <p className="explain-term">{r.rewardTerm}</p>
            </li>
          ))}
        </ul>
        {e.priorities.tensions.map((t) => (
          <p key={t} className="explain-tension">{t}</p>
        ))}
        <p className="explain-note">{e.priorities.note}</p>
      </Section>

      <Section id="program" title={e.program.heading} open={open.program} onToggle={toggle}>
        <ul className="explain-list">
          {e.program.commands.map((c) => <li key={c}>{c}</li>)}
        </ul>
        {e.program.flow.map((f) => <p key={f} className="explain-note">{f}</p>)}
      </Section>

      <Section id="learning" title={e.learning.heading} open={open.learning} onToggle={toggle}>
        <ul className="explain-list">
          {e.learning.points.map((p) => <li key={p}>{p}</li>)}
        </ul>
      </Section>

      <Section id="sensors" title={e.sensors.heading} open={open.sensors} onToggle={toggle}>
        <ul className="explain-list">
          {e.sensors.items.map((s) => <li key={s}>{s}</li>)}
        </ul>
        <p className="explain-note">{e.sensors.note}</p>
      </Section>
    </div>
  );
}

function Section({ id, title, open, onToggle, children }) {
  return (
    <section className="explain-section">
      <button
        type="button"
        className="explain-toggle"
        aria-expanded={open}
        onClick={() => onToggle(id)}
      >
        <span className="explain-caret">{open ? '▾' : '▸'}</span>
        {title}
      </button>
      {open && <div className="explain-body">{children}</div>}
    </section>
  );
}
