import { useEffect, useRef, useState } from "react";

const EXAMPLES = [
  { n: 1, t: "Suburban expansion", c: "New houses appear along existing roads." },
  { n: 2, t: "Arid outskirts", c: "Construction on previously empty ground." },
  { n: 3, t: "Mixed land use", c: "Buildings added between farmland and roads." },
];

function ExampleCard({ n, t, c, i }) {
  const box = useRef(null);
  const [pos, setPos] = useState(50);
  const user = useRef(false);
  useEffect(() => {
    let raf;
    const t0 = performance.now() + i * 700;
    const f = (now) => { if (user.current) return; setPos(50 + 42 * Math.sin((now - t0) / 1100)); raf = requestAnimationFrame(f); };
    raf = requestAnimationFrame(f);
    return () => cancelAnimationFrame(raf);
  }, [i]);
  const mv = (e) => {
    user.current = true;
    const r = box.current.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)));
  };
  return (
    <article className="ex">
      <div className="v" ref={box} onPointerMove={mv} onPointerDown={mv}>
        <img src={`/examples/ex${n}_after.jpg`} alt="After" />
        <img src={`/examples/ex${n}_mask.png`} alt="Detected changes" />
        <div className="c" style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}><img src={`/examples/ex${n}_before.jpg`} alt="Before" /></div>
        <div className="h" style={{ left: pos + "%" }} />
        <span className="tg l">Before</span><span className="tg r">After + changes</span>
      </div>
      <div className="cap"><b>{t}</b>{c}</div>
    </article>
  );
}

export default function Landing({ leaving, onTry }) {
  const go = (e) => { e.preventDefault(); onTry(e.currentTarget.getBoundingClientRect()); };
  return (
    <div className={`page landing${leaving ? " leaving" : ""}`}>
      <header>
        <a className="logo" href="#"><span className="dot" />ChangeScope</a>
        <a className="back" href="#demo" onClick={go}>Demo →</a>
      </header>
      <main>
        <section className="hero">
          <span className="eyebrow">Computer vision · Remote sensing</span>
          <h1>Spot what changed <em>from space.</em></h1>
          <p>A Siamese U-Net compares two satellite images of the same place and highlights new buildings, automatically.</p>
          <a className="cta" href="#demo" onClick={go}>Try demo</a>
        </section>
        <section className="sec">
          <h2>See it in action</h2>
          <p>Move your mouse (or finger) over an image to compare before and after. The pink areas are detected changes.</p>
          <div className="examples">{EXAMPLES.map((e, i) => <ExampleCard key={e.n} i={i} {...e} />)}</div>
          <div className="note">Illustrative example scenes, not real model output yet.</div>
        </section>
        <section className="sec">
          <h2>How it works</h2>
          <p>Three steps, a few seconds.</p>
          <div className="steps">
            <div className="step"><i>1</i><b>Upload two images</b><span>A "before" and an "after" picture of the same area.</span></div>
            <div className="step"><i>2</i><b>The model compares them</b><span>A shared encoder reads both images and fuses their features at every scale.</span></div>
            <div className="step"><i>3</i><b>Explore the result</b><span>Slide between dates, adjust the threshold, and see how much area changed.</span></div>
          </div>
        </section>
      </main>
      <footer>Siamese U-Net · LEVIR-CD+ · Built for demo</footer>
    </div>
  );
}
