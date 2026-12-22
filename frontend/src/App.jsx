import { useEffect, useState } from "react";
import Landing from "./components/Landing.jsx";
import Demo from "./components/Demo.jsx";

const isDemo = () => location.hash === "#demo";
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export default function App() {
  const [view, setView] = useState(isDemo() ? "demo" : "landing");
  const [wipe, setWipe] = useState(null); // null | {phase:'cover'|'reveal', x, y}

  useEffect(() => {
    const h = () => { setWipe(null); setView(isDemo() ? "demo" : "landing"); };
    addEventListener("hashchange", h);
    return () => removeEventListener("hashchange", h);
  }, []);

  const tryDemo = (r) => {
    if (reduced()) { location.hash = "demo"; return; }
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    setWipe({ phase: "pre", x, y }); // mount at radius 0, then grow (so the CSS transition runs)
    requestAnimationFrame(() => requestAnimationFrame(() => setWipe({ phase: "cover", x, y })));
    setTimeout(() => {
      history.pushState(null, "", "#demo");
      setView("demo");
      scrollTo(0, 0);
      setWipe({ phase: "reveal" });
      setTimeout(() => setWipe(null), 1000);
    }, 650);
  };
  const home = () => { history.pushState(null, "", location.pathname); setView("landing"); scrollTo(0, 0); };

  return (
    <>
      <div className="bg" />
      {view === "landing"
        ? <Landing leaving={wipe?.phase === "cover" || wipe?.phase === "pre"} onTry={tryDemo} />
        : <Demo entering={!!wipe || undefined} onHome={home} />}
      {wipe && (
        <div
          className={`wipe ${wipe.phase === "cover" ? "go" : wipe.phase === "reveal" ? "reveal" : ""}`}
          style={wipe.phase !== "reveal" ? { "--x": wipe.x + "px", "--y": wipe.y + "px" } : undefined}
        />
      )}
    </>
  );
}
