"""Latency and accuracy of the short-answer VLM on the Pi (llama-server on :8080).

  python3 vlm_short.py [repeat]      run from ~/edgelog-fast5 (needs data/colour_eval)
"""
import os, sys, time, json, base64, urllib.request, statistics as st
import cv2

SYS = os.environ.get("VLM_SYS", "Describe the person. Reply: upper lower outerwear bag glasses hat.")
SIZE = tuple(int(x) for x in os.environ.get("VLM_SIZE", "96x192").split("x"))
URL = "http://127.0.0.1:8080/v1/chat/completions"
COL = {"multi": "multicolour", "nv": "not_visible", "unk": "unknown"}
OUT = {"nv": "not_visible", "unk": "unknown"}
YN = {"yes": "present", "no": "absent", "nv": "not_visible", "unk": "unknown"}


def call(img, max_tokens=10):
    img = cv2.resize(img, SIZE)
    b = base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()
    body = dict(messages=[{"role": "system", "content": SYS},
                          {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}, {"type": "text", "text": "attributes?"}]}],
                max_tokens=max_tokens, temperature=0, cache_prompt=True, chat_template_kwargs={"enable_thinking": False})
    t = time.perf_counter()
    d = json.loads(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120).read())
    dt = time.perf_counter() - t
    txt = d["choices"][0]["message"]["content"].split("</think>")[-1].strip()
    return dt, txt, d["usage"], d.get("timings", {})


def parse(txt):
    p = txt.split()
    if len(p) < 5:
        return None
    return dict(upper=COL.get(p[0], p[0]), lower=COL.get(p[1], p[1]), outerwear=OUT.get(p[2], p[2]), bag=YN.get(p[3], p[3]), glasses=YN.get(p[4], p[4]), hat=YN.get(p[5], p[5]) if len(p) > 5 else "")


def main():
    rep = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    L = json.load(open("data/colour_eval/labels.json"))
    sc = {"upper": [0, 0], "lower": [0, 0]}
    T, bad = [], 0
    call(cv2.imread("data/colour_eval/crops/" + L[0]["file"]))  # warm up system prompt cache
    for r in range(rep):
        for it in L:
            img = cv2.imread("data/colour_eval/crops/" + it["file"])
            dt, txt, u, tm = call(img)
            T.append(dt)
            p = parse(txt)
            if r == 0:
                print(it["file"], f"{dt:.2f}s", repr(txt), u["completion_tokens"], round(tm.get("prompt_ms", 0)), round(tm.get("predicted_ms", 0)), flush=True)
                if p is None:
                    bad += 1
                    continue
                for part in ("upper", "lower"):
                    want = it[part]
                    if want is None:
                        continue
                    sc[part][0] += p[part] in want
                    sc[part][1] += 1
    T.sort()
    print(f"RESULT calls {len(T)} unparsed {bad} upper {sc['upper']} lower {sc['lower']} latency s min {T[0]:.2f} med {st.median(T):.2f} p95 {T[int(.95 * len(T))]:.2f} max {T[-1]:.2f}")


if __name__ == "__main__":
    main()
