"""Send one test photo to the app's AI re-rank exactly like the theme does, print what came back (order, exact, info)."""
import io, os, json, base64, numpy as np, requests
from PIL import Image
exec(open("eval/photo_test.py").read().split("TESTS = [")[0])
F, CAT = os.environ.get("PHOTO", "22.jpg"), os.environ.get("CAT", "necklaces")
meta = _get(RAW + f"data/{CAT}.json").json(); hs = meta["handles"]
V = np.frombuffer(_get(RAW + f"data/{CAT}.bin").content, np.int8).reshape(-1, d).astype(np.float32) / 127
owner = np.repeat(np.arange(len(meta["counts"])), meta["counts"])
im = Image.open(io.BytesIO(requests.get(RAW + "queries/t/" + F).content)).convert("RGB"); im.thumbnail((900, 900))
o = run(crops(im, M["crops"])); Q = proj(o)
S = Q @ V.T; P = np.full((len(Q), len(hs)), -9.0); np.maximum.at(P.T, owner, S.T); sc = P.max(0); order = [hs[i] for i in np.argsort(-sc)]
print("EMB_TOP8", [titles.get(h, h) for h in order[:8]])
q = im.copy(); q.thumbnail((768, 768)); buf = io.BytesIO(); q.save(buf, "JPEG", quality=85)
r = requests.post("https://jewel-app-ic3o.onrender.com/vs/rerank", headers={"origin": "https://sa-jewel.com", "content-type": "application/json"},
                  data=json.dumps({"img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), "ids": order}), timeout=120)
print("HTTP", r.status_code)
j = r.json()
print("AI_TOP10", [titles.get(h, h) for h in (j.get("ids") or [])[:10]])
print("EXACT", j.get("exact"), titles.get(j.get("exact"), ""))
info = j.get("info") or {}
print("INFO", json.dumps({k: info.get(k) for k in ["brand", "metal", "err", "picks", "scanned", "scanErr", "sure", "why", "ms"]}, ensure_ascii=False))
print("CANDS", [titles.get(h, h) for h in (info.get("cands") or [])])
