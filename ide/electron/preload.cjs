const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('kobe', {
  compile: (payload) => ipcRenderer.invoke('kobe:compile', payload),
  train: (payload) => ipcRenderer.invoke('kobe:train', payload),
  stopTraining: () => ipcRenderer.invoke('kobe:train-stop'),
  onTrainProgress: (callback) => {
    const listener = (_evt, data) => callback(data);
    ipcRenderer.on('kobe:train-progress', listener);
    return () => ipcRenderer.removeListener('kobe:train-progress', listener);
  },

  // Simulator window
  openSimulator: (program) => ipcRenderer.invoke('kobe:open-simulator', program),
  simulatorReady: () => ipcRenderer.invoke('kobe:sim-ready'),
  simulate: (payload) => ipcRenderer.invoke('kobe:simulate', payload),
  // Study mode
  studyTasks: () => ipcRenderer.invoke('study:tasks'),
  studyLog: (participant, event) => ipcRenderer.invoke('study:log', participant, event),
  studyRun: (payload) => ipcRenderer.invoke('study:run', payload),
  studyExplain: (payload) => ipcRenderer.invoke('study:explain', payload),
  onStudyProgress: (callback) => {
    const listener = (_evt, data) => callback(data);
    ipcRenderer.on('study:progress', listener);
    return () => ipcRenderer.removeListener('study:progress', listener);
  },

  onSimulatorProgram: (callback) => {
    const listener = (_evt, program) => callback(program);
    ipcRenderer.on('kobe:sim-program', listener);
    return () => ipcRenderer.removeListener('kobe:sim-program', listener);
  },
});
