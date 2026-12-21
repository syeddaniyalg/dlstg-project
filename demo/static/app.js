const SAMPLE_RATE = 16000;
const SEND_SAMPLES = 4000;
const VIEW_SECONDS = 60;
const TRANSITION_GAP = 1.0;
const MERGE_GAP = 0.05;
const ROW_HEIGHT = 40;
const MIN_ROWS = 4;
const PALETTE = ["#2f5d8a", "#b5473a", "#3f7f4f", "#8a6d2f", "#6b4f8a", "#2f7f7f", "#8a3f6b", "#5a5a5a"];

const state = {
  phase: "idle",
  latency: 1.0,
  decided: 0,
  sentSamples: 0,
  lastSendTime: 0,
  speakers: new Map(),
  order: [],
  transitions: new Map(),
  level: 0,
  lastFrame: performance.now(),
  smoothing: 0,
};

const session = {
  socket: null,
  context: null,
  stream: null,
  node: null,
  pending: [],
  pendingLength: 0,
};

const elements = {
  start: document.getElementById("start"),
  pause: document.getElementById("pause"),
  stop: document.getElementById("stop"),
  state: document.getElementById("state"),
  clock: document.getElementById("clock"),
  count: document.getElementById("count"),
  level: document.getElementById("level"),
  model: document.getElementById("model"),
  timeline: document.getElementById("timeline"),
  graph: document.getElementById("graph"),
};

function resetTimeline() {
  state.decided = 0;
  state.sentSamples = 0;
  state.lastSendTime = performance.now();
  state.speakers = new Map();
  state.order = [];
  state.transitions = new Map();
}

function liveTime() {
  const sent = state.sentSamples / SAMPLE_RATE;
  if (state.phase !== "listening") {
    return sent;
  }
  return sent + Math.min((performance.now() - state.lastSendTime) / 1000, SEND_SAMPLES / SAMPLE_RATE);
}

function decisionTime() {
  return Math.max(state.decided, liveTime() - state.latency);
}

function speakerFor(index) {
  if (!state.speakers.has(index)) {
    const number = state.order.length + 1;
    state.speakers.set(index, {
      index,
      label: `Speaker ${number}`,
      color: PALETTE[(number - 1) % PALETTE.length],
      blocks: [],
      total: 0,
      row: state.order.length,
      shownRow: state.order.length,
      appear: 0,
      x: null,
      y: null,
    });
    state.order.push(index);
  }
  return state.speakers.get(index);
}

function previousSpeaker(index, start) {
  let best = null;
  let bestEnd = -Infinity;
  for (const other of state.speakers.values()) {
    const last = other.blocks[other.blocks.length - 1];
    if (other.index === index || !last) {
      continue;
    }
    if (last[1] <= start + MERGE_GAP && start - last[1] <= TRANSITION_GAP && last[1] > bestEnd) {
      best = other.index;
      bestEnd = last[1];
    }
  }
  return best;
}

function countTransition(from, to) {
  const key = `${from}>${to}`;
  state.transitions.set(key, (state.transitions.get(key) || 0) + 1);
}

function addSegment(segment) {
  const speaker = speakerFor(segment.speaker);
  const last = speaker.blocks[speaker.blocks.length - 1];
  if (last && segment.start <= last[1] + MERGE_GAP) {
    speaker.total += Math.max(0, segment.end - Math.max(segment.start, last[1]));
    last[1] = Math.max(last[1], segment.end);
    return;
  }
  const from = previousSpeaker(segment.speaker, segment.start);
  if (from !== null) {
    countTransition(from, segment.speaker);
  }
  speaker.blocks.push([segment.start, segment.end]);
  speaker.total += segment.end - segment.start;
}

function receive(message) {
  if (message.type === "ready") {
    state.latency = message.latency;
    elements.model.textContent = `${message.model}, ${message.latency} s latency`;
  } else if (message.type === "segments") {
    message.segments.forEach(addSegment);
    state.decided = Math.max(state.decided, message.decided);
  } else if (message.type === "busy") {
    setPhase("error", "Server busy");
  }
}

function setPhase(phase, text) {
  state.phase = phase;
  elements.state.className = `pill ${phase}`;
  elements.state.textContent = text;
  elements.start.disabled = phase === "listening" || phase === "paused" || phase === "connecting";
  elements.pause.disabled = !(phase === "listening" || phase === "paused");
  elements.stop.disabled = !(phase === "listening" || phase === "paused");
  elements.pause.textContent = phase === "paused" ? "Resume" : "Pause";
}

function sendAudio(samples) {
  session.pending.push(samples);
  session.pendingLength += samples.length;
  let peak = 0;
  for (const value of samples) {
    peak = Math.max(peak, Math.abs(value));
  }
  state.level = Math.max(peak, state.level * 0.9);
  if (session.pendingLength < SEND_SAMPLES) {
    return;
  }
  const block = new Float32Array(session.pendingLength);
  let offset = 0;
  for (const part of session.pending) {
    block.set(part, offset);
    offset += part.length;
  }
  session.pending = [];
  session.pendingLength = 0;
  if (session.socket && session.socket.readyState === WebSocket.OPEN && state.phase === "listening") {
    session.socket.send(block.buffer);
    state.sentSamples += block.length;
    state.lastSendTime = performance.now();
  }
}

function openSocket() {
  return new Promise((resolve, reject) => {
    const protocol = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${protocol}://${location.host}/stream`);
    socket.binaryType = "arraybuffer";
    socket.onmessage = (event) => receive(JSON.parse(event.data));
    socket.onopen = () => resolve(socket);
    socket.onerror = () => reject(new Error("Cannot reach the server"));
    socket.onclose = () => {
      if (state.phase === "listening" || state.phase === "paused") {
        stopCapture();
        setPhase("error", "Connection closed");
      }
    };
  });
}

async function openMicrophone() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const context = new AudioContext({ sampleRate: SAMPLE_RATE });
  await context.audioWorklet.addModule("/static/capture-worklet.js");
  const source = context.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(context, "capture-processor");
  node.port.onmessage = (event) => sendAudio(event.data);
  source.connect(node);
  return { stream, context, node };
}

async function start() {
  setPhase("connecting", "Connecting");
  resetTimeline();
  try {
    session.socket = await openSocket();
    session.socket.send(JSON.stringify({ type: "start" }));
    Object.assign(session, await openMicrophone());
    state.lastSendTime = performance.now();
    setPhase("listening", "Listening");
  } catch (error) {
    stopCapture();
    setPhase("error", error.message || "Microphone unavailable");
  }
}

async function togglePause() {
  if (state.phase === "listening") {
    await session.context.suspend();
    setPhase("paused", "Paused");
  } else if (state.phase === "paused") {
    await session.context.resume();
    state.lastSendTime = performance.now();
    setPhase("listening", "Listening");
  }
}

function stopCapture() {
  if (session.stream) {
    session.stream.getTracks().forEach((track) => track.stop());
  }
  if (session.context) {
    session.context.close();
  }
  session.stream = null;
  session.context = null;
  session.node = null;
  session.pending = [];
  session.pendingLength = 0;
  state.level = 0;
}

function stop() {
  const socket = session.socket;
  stopCapture();
  setPhase("stopped", "Stopped");
  state.decided = Math.max(state.decided, state.sentSamples / SAMPLE_RATE - state.latency);
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "stop" }));
    socket.close();
  }
  session.socket = null;
}

function fitCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { context, width, height };
}

function formatTime(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function activeSpeakers(time) {
  const active = new Set();
  for (const speaker of state.speakers.values()) {
    const last = speaker.blocks[speaker.blocks.length - 1];
    if (last && last[1] >= state.decided - MERGE_GAP && last[0] <= time) {
      active.add(speaker.index);
    }
  }
  return active;
}

function drawTimeline() {
  const wanted = `${8 + ROW_HEIGHT * Math.max(state.order.length, MIN_ROWS) + 30}px`;
  if (elements.timeline.style.height !== wanted) {
    elements.timeline.style.height = wanted;
  }
  const { context, width, height } = fitCanvas(elements.timeline);
  const left = 130;
  const right = width - 12;
  const top = 8;
  const axis = height - 24;
  const live = liveTime();
  const decision = decisionTime();
  const end = Math.max(VIEW_SECONDS, live);
  const begin = end - VIEW_SECONDS;
  const scale = (right - left) / VIEW_SECONDS;
  const x = (time) => left + (time - begin) * scale;
  const rowHeight = ROW_HEIGHT;

  context.clearRect(0, 0, width, height);
  context.font = "12px Segoe UI, system-ui, sans-serif";

  for (let tick = Math.ceil(begin / 5) * 5; tick <= end; tick += 5) {
    context.strokeStyle = "#eceef1";
    context.beginPath();
    context.moveTo(x(tick), top);
    context.lineTo(x(tick), axis);
    context.stroke();
    context.fillStyle = "#5b6470";
    context.textAlign = "center";
    context.fillText(formatTime(tick), x(tick), axis + 16);
  }

  if (state.phase !== "idle") {
    context.fillStyle = "rgba(47, 93, 138, 0.07)";
    context.fillRect(x(Math.max(begin, decision)), top, x(live) - x(Math.max(begin, decision)), axis - top);
  }

  const active = activeSpeakers(decision);
  for (const index of state.order) {
    const speaker = state.speakers.get(index);
    speaker.shownRow += (speaker.row - speaker.shownRow) * state.smoothing;
    speaker.appear = Math.min(1, speaker.appear + state.smoothing);
    const y = top + speaker.shownRow * rowHeight;
    context.globalAlpha = speaker.appear;
    context.fillStyle = speaker.row % 2 === 0 ? "#fafbfc" : "#ffffff";
    context.fillRect(left, y, right - left, rowHeight);
    context.fillStyle = speaker.color;
    context.fillRect(8, y + rowHeight / 2 - 5, 10, 10);
    context.fillStyle = "#1c1f24";
    context.textAlign = "left";
    context.fillText(speaker.label, 24, y + rowHeight / 2 - 2);
    context.fillStyle = "#5b6470";
    context.fillText(`${speaker.total.toFixed(1)} s`, 24, y + rowHeight / 2 + 12);
    const blockTop = y + rowHeight * 0.2;
    const blockHeight = rowHeight * 0.6 * speaker.appear;
    context.fillStyle = speaker.color;
    speaker.blocks.forEach((block, position) => {
      const isLast = position === speaker.blocks.length - 1;
      const blockEnd = isLast && active.has(index) ? Math.max(block[1], decision) : block[1];
      if (blockEnd < begin) {
        return;
      }
      const startX = Math.max(left, x(block[0]));
      context.fillRect(startX, blockTop, Math.max(1.5, x(blockEnd) - startX), blockHeight);
    });
    context.globalAlpha = 1;
  }

  if (state.order.length === 0) {
    context.fillStyle = "#8a929c";
    context.textAlign = "center";
    const text = state.phase === "listening" ? "Listening. Speakers appear here once speech is detected." : "Press Start and speak.";
    context.fillText(text, (left + right) / 2, (top + axis) / 2);
  }

  context.strokeStyle = "#1c1f24";
  context.beginPath();
  context.moveTo(left, axis);
  context.lineTo(right, axis);
  context.stroke();
  if (state.phase !== "idle") {
    context.setLineDash([4, 3]);
    context.strokeStyle = "#2f5d8a";
    context.beginPath();
    context.moveTo(x(decision), top);
    context.lineTo(x(decision), axis);
    context.stroke();
    context.setLineDash([]);
  }
}

function nodePositions(width, height) {
  const count = state.order.length;
  const radius = Math.min(width, height) / 2 - 46;
  return state.order.map((index, position) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * position) / Math.max(count, 1);
    const spread = count === 1 ? 0 : radius;
    return [index, width / 2 + spread * Math.cos(angle), height / 2 + spread * Math.sin(angle)];
  });
}

function drawArrow(context, from, to, count, maxCount) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const length = Math.hypot(dx, dy) || 1;
  const ux = dx / length;
  const uy = dy / length;
  const bend = 14;
  const startX = from.x + ux * from.size - uy * 4;
  const startY = from.y + uy * from.size + ux * 4;
  const endX = to.x - ux * (to.size + 4) - uy * 4;
  const endY = to.y - uy * (to.size + 4) + ux * 4;
  const controlX = (startX + endX) / 2 - uy * bend;
  const controlY = (startY + endY) / 2 + ux * bend;
  context.strokeStyle = `rgba(28, 31, 36, ${0.25 + 0.55 * (count / maxCount)})`;
  context.lineWidth = 1 + 3 * (count / maxCount);
  context.beginPath();
  context.moveTo(startX, startY);
  context.quadraticCurveTo(controlX, controlY, endX, endY);
  context.stroke();
  const angle = Math.atan2(endY - controlY, endX - controlX);
  context.fillStyle = context.strokeStyle;
  context.beginPath();
  context.moveTo(endX, endY);
  context.lineTo(endX - 8 * Math.cos(angle - 0.4), endY - 8 * Math.sin(angle - 0.4));
  context.lineTo(endX - 8 * Math.cos(angle + 0.4), endY - 8 * Math.sin(angle + 0.4));
  context.closePath();
  context.fill();
  context.font = "11px Segoe UI, system-ui, sans-serif";
  const labelX = controlX - uy * 8;
  const labelY = controlY + ux * 8;
  context.fillStyle = "#ffffff";
  context.fillRect(labelX - 7, labelY - 9, 14, 13);
  context.fillStyle = "#5b6470";
  context.fillText(String(count), labelX, labelY + 1);
}

function drawGraph() {
  const { context, width, height } = fitCanvas(elements.graph);
  context.clearRect(0, 0, width, height);
  if (state.order.length === 0) {
    context.fillStyle = "#8a929c";
    context.textAlign = "center";
    context.font = "12px Segoe UI, system-ui, sans-serif";
    context.fillText("The graph grows as speakers are detected.", width / 2, height / 2);
    return;
  }
  const totalSpeech = Math.max(0.001, [...state.speakers.values()].reduce((sum, s) => sum + s.total, 0));
  for (const [index, targetX, targetY] of nodePositions(width, height)) {
    const speaker = state.speakers.get(index);
    speaker.x = speaker.x === null ? width / 2 : speaker.x + (targetX - speaker.x) * state.smoothing;
    speaker.y = speaker.y === null ? height / 2 : speaker.y + (targetY - speaker.y) * state.smoothing;
    speaker.size = 12 + 22 * Math.sqrt(speaker.total / totalSpeech);
  }
  const maxCount = Math.max(1, ...state.transitions.values());
  context.textAlign = "center";
  for (const [key, count] of state.transitions) {
    const [from, to] = key.split(">").map(Number);
    drawArrow(context, state.speakers.get(from), state.speakers.get(to), count, maxCount);
  }
  const active = activeSpeakers(decisionTime());
  const pulse = 0.5 + 0.5 * Math.sin(performance.now() / 180);
  for (const index of state.order) {
    const speaker = state.speakers.get(index);
    if (active.has(index) && state.phase === "listening") {
      context.strokeStyle = speaker.color;
      context.lineWidth = 2;
      context.globalAlpha = 0.35 + 0.4 * pulse;
      context.beginPath();
      context.arc(speaker.x, speaker.y, speaker.size + 5 + 3 * pulse, 0, 2 * Math.PI);
      context.stroke();
      context.globalAlpha = 1;
    }
    context.fillStyle = speaker.color;
    context.beginPath();
    context.arc(speaker.x, speaker.y, speaker.size, 0, 2 * Math.PI);
    context.fill();
    context.fillStyle = "#ffffff";
    context.font = "600 12px Segoe UI, system-ui, sans-serif";
    context.fillText(speaker.label.replace("Speaker ", "S"), speaker.x, speaker.y + 4);
    context.fillStyle = "#5b6470";
    context.font = "11px Segoe UI, system-ui, sans-serif";
    const below = speaker.y >= elements.graph.clientHeight / 2 - 1;
    const shareY = below ? speaker.y + speaker.size + 14 : speaker.y - speaker.size - 6;
    context.fillText(`${Math.round((100 * speaker.total) / totalSpeech)}%`, speaker.x, shareY);
  }
}

function frame() {
  const now = performance.now();
  state.smoothing = 1 - Math.exp(-(now - state.lastFrame) / 120);
  state.lastFrame = now;
  elements.clock.textContent = formatTime(liveTime());
  elements.count.textContent = String(state.order.length);
  elements.level.style.width = `${Math.min(100, state.level * 300)}%`;
  drawTimeline();
  drawGraph();
  requestAnimationFrame(frame);
}

elements.start.addEventListener("click", start);
elements.pause.addEventListener("click", togglePause);
elements.stop.addEventListener("click", stop);
window.demoApp = { state, receive, setPhase };
setPhase("idle", "Idle");
requestAnimationFrame(frame);
