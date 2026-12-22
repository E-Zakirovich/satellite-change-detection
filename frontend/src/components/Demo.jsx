import { useEffect, useMemo, useState } from "react";
import Dropzone from "./Dropzone.jsx";
import Viewer from "./Viewer.jsx";
import { predict } from "../lib/predict";
import { analyse, binToPng } from "../lib/mask";
import { API_URL, DEFAULT_THRESHOLD } from "../config";

const useObjectUrl = (file) => {
  const url = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => url && URL.revokeObjectURL(url), [url]);
  return url;
};

export default function Demo({ entering, onHome }) {
  const [before, setBefore] = useState(null);
  const [after, setAfter] = useState(null);
  const [prob, setProb] = useState(null);
  const [ms, setMs] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [thr, setThr] = useState(DEFAULT_THRESHOLD);
  const [opacity, setOpacity] = useState(0.7);
  const [showMask, setShowMask] = useState(true);
  const beforeUrl = useObjectUrl(before), afterUrl = useObjectUrl(after);
  const res = useMemo(() => (prob ? analyse(prob, thr) : null), [prob, thr]);

  const run = async () => {
    setBusy(true); setError("");
    const t0 = performance.now();
    try {
      setProb(await predict(before, after));
      setMs(performance.now() - t0);
    } catch (e) { setError("Failed: " + e.message); }
    setBusy(false);
  };
  const reset = () => { setBefore(null); setAfter(null); setProb(null); setError(""); };
  const download = () => {
    const a = document.createElement("a");
    a.download = "change_mask.png";
    a.href = binToPng(res.bin, prob.w, prob.h);
    a.click();
  };
  // changing an input image invalidates the old result
  const pick = (set) => (f) => { set(f); setProb(null); };

  return (
    <div className={`page${entering ? " entering" : ""}`}>
      <header>
        <a className="logo" href="#" onClick={(e) => { e.preventDefault(); onHome(); }}><span className="dot" />ChangeScope</a>
        <a className="back" href="#" onClick={(e) => { e.preventDefault(); onHome(); }}>← Home</a>
        <span className={`badge${API_URL ? " live" : ""}`}>{API_URL ? "Live model" : "Demo mode"}</span>
      </header>
      <main>
        <section className="hero">
          <h1>Spot what changed <em>from space.</em></h1>
          <p>Upload a satellite image of the same area at two points in time. A Siamese U-Net highlights new and removed buildings.</p>
        </section>
        <section className="uploads">
          <Dropzone label="Before" file={before} url={beforeUrl} onFile={pick(setBefore)} />
          <Dropzone label="After" file={after} url={afterUrl} onFile={pick(setAfter)} />
        </section>
        <div className="actions">
          <button disabled={!before || !after || busy} onClick={run}>Detect changes</button>
          <button className="ghost" onClick={reset}>Reset</button>
        </div>
        <p className={`status${busy ? " busy" : ""}${error ? " err" : ""}`}>
          {busy ? "Running change detection…" : error || (prob && !API_URL ? "Demo mode: result comes from a placeholder, not the trained model." : "")}
        </p>

        {prob && res && (
          <section className="results">
            <div className="stats">
              <div className="stat"><span>{(res.area * 100).toFixed(1)}%</span><small>Area changed</small></div>
              <div className="stat"><span>{res.regions}</span><small>Change regions</small></div>
              <div className="stat"><span>{(ms / 1000).toFixed(2)} s</span><small>Inference time</small></div>
            </div>
            <Viewer beforeUrl={beforeUrl} afterUrl={afterUrl} prob={prob} bin={res.bin} thr={thr} opacity={opacity} showMask={showMask} />
            <div className="controls">
              <label>Mask opacity <input type="range" min="0" max="100" value={opacity * 100} onChange={(e) => setOpacity(e.target.value / 100)} /></label>
              <label>Threshold <input type="range" min="5" max="95" value={thr * 100} onChange={(e) => setThr(e.target.value / 100)} /><b>{thr.toFixed(2)}</b></label>
              <label className="chk"><input type="checkbox" checked={showMask} onChange={(e) => setShowMask(e.target.checked)} /> Show mask</label>
              <button className="ghost" onClick={download}>Download mask</button>
            </div>
          </section>
        )}
      </main>
      <footer>Siamese U-Net · LEVIR-CD+ · Built for demo</footer>
    </div>
  );
}
