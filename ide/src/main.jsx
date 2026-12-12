import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import SimulatorApp from './SimulatorApp';
import StudyApp from './StudyApp';
import './styles.css';

// One bundle serves every window: ?view=simulator and ?view=study (npm run study).
const view = new URLSearchParams(window.location.search).get('view');

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    {view === 'simulator' ? <SimulatorApp /> : view === 'study' ? <StudyApp /> : <App />}
  </React.StrictMode>,
);
