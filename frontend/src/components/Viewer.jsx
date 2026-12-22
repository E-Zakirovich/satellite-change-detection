import { useEffect, useRef, useState } from "react";

/** After image at the bottom, change mask on top of it, BEFORE image clipped over the left part. */
export default function Viewer({ beforeUrl, afterUrl, prob, bin, thr, opacity, showMask }) {
  const canvas = useRef(null);
  const box = useRef(null);
  const [pos, setPos] = useState(50);
  const drag = useRef(false);

  useEffect(() => {
    const c = canvas.current;
    c.width = prob.w; c.height = prob.h;
    const x = c.getContext("2d"), im = x.createImageData(prob.w, prob.h);
    for (let i = 0; i < bin.length; i++) if (bin[i]) im.data.set([255, 61, 110, 255], i * 4);
    x.putImageData(im, 0, 0);
  }, [prob, bin, thr]);

  const move = (e) => {
    if (!drag.current) return;
    const r = box.current.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)));
  };
  useEffect(() => {
    const up = () => (drag.current = false);
    addEventListener("pointerup", up);
    addEventListener("pointermove", move);
    return () => { removeEventListener("pointerup", up); removeEventListener("pointermove", move); };
  }, []);

  return (
    <div className="viewer-wrap">
      <div className="viewer" ref={box} onPointerDown={(e) => { drag.current = true; move(e); }}>
        <img src={afterUrl} alt="after" draggable={false} />
        <canvas style={{ opacity: showMask ? opacity : 0 }} ref={canvas} id="vMask" />
        <div className="clip" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}>
          <img src={beforeUrl} alt="before" draggable={false} />
        </div>
        <div className="handle" style={{ left: pos + "%" }}><i /></div>
        <span className="tag l">Before</span>
        <span className="tag r">After</span>
      </div>
    </div>
  );
}
