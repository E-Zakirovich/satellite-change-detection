import { useRef, useState } from "react";

export default function Dropzone({ label, file, url, onFile }) {
  const input = useRef(null);
  const [over, setOver] = useState(false);
  const take = (f) => f && f.type.startsWith("image/") && onFile(f);
  return (
    <div
      className={`drop${over ? " over" : ""}${file ? " has" : ""}`}
      data-name={file?.name}
      onClick={() => input.current.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files[0]); }}
    >
      <input ref={input} type="file" accept="image/*" hidden onChange={(e) => take(e.target.files[0])} />
      <div className="ph">
        <svg viewBox="0 0 24 24"><path d="M12 16V4m0 0L7 9m5-5 5 5M4 20h16" /></svg>
        <b>{label}</b>
        <span>Drop or click to upload</span>
      </div>
      {url && <img src={url} alt={label} />}
    </div>
  );
}
