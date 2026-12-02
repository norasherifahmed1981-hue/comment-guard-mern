import { useEffect, useRef, useState } from 'react';
import { api } from '../api.js';

// Shares a browser tab (e.g. TikTok), takes a picture every few seconds and sends it to
// the backend, which reads the comments (OCR) and checks them with the 8 models.
export default function ScreenScanner({ session, onResults }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const lastSig = useRef(null);
  const busy = useRef(false);
  const [running, setRunning] = useState(false);
  const [every, setEvery] = useState(3);
  const [area, setArea] = useState('right');          // which part of the tab is read: the comments panel or everything
  const [shot, setShot] = useState(null);
  const [checks, setChecks] = useState(0);           // { url, width, height, comments }
  const [msg, setMsg] = useState('Click "Share screen" and choose the browser tab with the comments.');

  const stop = (why = 'Stopped.') => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setRunning(false);
    setMsg(why);
  };

  const start = async () => {
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 5 }, audio: false });
      streamRef.current = stream;
      stream.getVideoTracks()[0].addEventListener('ended', () => stop('Sharing ended (Chrome\'s "Stop sharing" was clicked or the shared tab was closed). Click "Share screen" again.'));
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      lastSig.current = null;
      setRunning(true);
      setMsg('Sharing. Put the TikTok window next to this one; comments are checked every few seconds when the page moves.');
    } catch (e) {
      setMsg(e.name === 'NotAllowedError' ? 'Screen sharing was cancelled.' : `Could not share the screen: ${e.message}`);
    }
  };

  // a tiny 32x18 grey picture: if it did not change, the page did not move, so skip it
  const signature = (video) => {
    const c = document.createElement('canvas'); c.width = 32; c.height = 18;
    const sx = area === 'right' ? Math.round(video.videoWidth * 0.62) : 0;
    const g = c.getContext('2d'); g.drawImage(video, sx, 0, video.videoWidth - sx, video.videoHeight, 0, 0, 32, 18);
    const d = g.getImageData(0, 0, 32, 18).data; const s = [];
    for (let i = 0; i < d.length; i += 4) s.push((d[i] + d[i + 1] + d[i + 2]) / 3);
    return s;
  };
  const changed = (a, b) => !a || !b || a.reduce((acc, v, i) => acc + Math.abs(v - b[i]), 0) / a.length > 2;

  const capture = async (force = false) => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || busy.current) return;
    const sig = signature(video);
    setChecks((n) => n + 1);
    if (!force && !changed(sig, lastSig.current)) return;
    lastSig.current = sig;
    const canvas = canvasRef.current;
    // Only the comments panel (right side of TikTok) is read: a much smaller picture, so reading is
    // 2-3 times faster, and text written on the video is never read.
    const sx = area === 'right' ? Math.round(video.videoWidth * 0.62) : 0;
    const sw = video.videoWidth - sx, sh = video.videoHeight;
    const k = Math.min(1, 1400 / sw, 1400 / sh);         // Retina screens are huge: send a smaller picture
    canvas.width = Math.round(sw * k); canvas.height = Math.round(sh * k);
    canvas.getContext('2d').drawImage(video, sx, 0, sw, sh, 0, 0, canvas.width, canvas.height);
    const url = canvas.toDataURL('image/jpeg', 0.8);
    busy.current = true;
    setMsg('Reading the comments…');
    try {
      const r = await api.scan(url, session);
      setShot({ url, width: canvas.width, height: canvas.height, comments: r.comments });
      onResults(r.comments);
      const bad = r.comments.filter((c) => c.offensive).length;
      setMsg(r.note || `Found ${r.comments.length} comment(s), ${bad} offensive · ${new Date().toLocaleTimeString()}`);
    } catch (e) {
      setMsg(`Error: ${e.message}`);
    } finally {
      busy.current = false;
    }
  };

  // The timer runs in a Web Worker: Chrome slows down normal timers when this tab is in the background
  // (while you look at TikTok), but not timers inside a worker.
  const captureRef = useRef(capture);
  captureRef.current = capture;
  useEffect(() => {
    if (!running) return undefined;
    captureRef.current(true);
    const code = `setInterval(() => postMessage('tick'), ${every * 1000});`;
    const url = URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
    const worker = new Worker(url);
    worker.onmessage = () => captureRef.current(false);
    return () => { worker.terminate(); URL.revokeObjectURL(url); };
  }, [running, every]);   // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []);

  return (
    <div>
      <div className="row">
        {!running
          ? <button className="primary" onClick={start}>▶ Share screen</button>
          : <button className="danger" onClick={() => stop()}>■ Stop</button>}
        <button onClick={() => capture(true)} disabled={!running}>Check now</button>
        <label className="inline">Check every
          <select value={every} onChange={(e) => setEvery(Number(e.target.value))}>
            {[2, 3, 5, 10].map((s) => <option key={s} value={s}>{s} s</option>)}
          </select>
        </label>
        <label className="inline">Read
          <select value={area} onChange={(e) => { setArea(e.target.value); lastSig.current = null; }}>
            <option value="right">comments panel only (right side)</option>
            <option value="all">the whole tab</option>
          </select>
        </label>
        <span className="muted">{msg}</span>
      </div>
      <video ref={videoRef} muted playsInline className={running ? 'preview' : 'preview hidden'} />
      {running && <p className="small">Live preview of the shared tab · checks: {checks}</p>}
      <canvas ref={canvasRef} style={{ display: 'none' }} />
      {shot && (
        <div className="shot">
          <img src={shot.url} alt="Last screenshot" />
          {shot.comments.filter((c) => c.box).map((c) => {
            const [x0, y0, x1, y1] = c.box;
            return (
              <div key={c._id} className={`box ${c.offensive ? 'bad' : 'good'}`} title={`${c.text} (risk ${c.risk})`}
                style={{ left: `${(x0 / shot.width) * 100}%`, top: `${(y0 / shot.height) * 100}%`,
                  width: `${((x1 - x0) / shot.width) * 100}%`, height: `${((y1 - y0) / shot.height) * 100}%` }} />
            );
          })}
        </div>
      )}
    </div>
  );
}
