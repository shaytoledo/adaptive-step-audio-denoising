"""A local web page for listening to the separation results, with a short form to note what you hear.

Picks a few mixtures per TIR level (fixed random choice, so everyone gets the same ones) and shows, for each:
the mixture, the clean target (gt1), the interferer (gt2), gt1 after VAE+vocoder (if pipeline_baseline.py ran)
and the ZeroSep outputs at the chosen step budgets, with their scores. Your answers stay in the browser;
"Download answers" saves them as a CSV to share.

Usage (repo root):
    python scripts/listening_page.py --outputs outputs/esc50_v1 --pipeline-from outputs/pipeline_ref
    then open outputs/listening.html in Chrome (double-click it)
"""
import argparse
import html
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def rel(path, start):
    return Path(os.path.relpath(path, start)).as_posix()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs/esc50_v1")
    ap.add_argument("--dataset", default="data/esc50_v1")
    ap.add_argument("--pipeline-from", default="outputs/pipeline_ref")
    ap.add_argument("--per-tir", type=int, default=3, help="mixtures per TIR level")
    ap.add_argument("--steps", type=int, nargs="+", default=[10, 20, 50])
    ap.add_argument("--seed", type=int, default=0, help="which ZeroSep seed to play")
    ap.add_argument("--ids", nargs="+", help="pick these mixtures instead of a random choice")
    ap.add_argument("--page", default="outputs/listening.html")
    args = ap.parse_args(argv)

    outputs, dataset = (ROOT / args.outputs).resolve(), (ROOT / args.dataset).resolve()
    pipe = (ROOT / args.pipeline_from).resolve()
    page = (ROOT / args.page).resolve()
    meta = pd.read_csv(dataset / "metadata.csv").set_index("mix_id")
    meta = meta[[(outputs / m).is_dir() for m in meta.index]]
    if args.ids:
        chosen = [m for m in args.ids if m in meta.index]
    else:
        rng = random.Random(2026)
        chosen = []
        for tir in sorted(meta.tir_db.unique()):
            ids = sorted(meta.index[meta.tir_db == tir])
            chosen += sorted(rng.sample(ids, min(args.per_tir, len(ids))))
    scores = {}
    res = outputs / "metrics" / "results.csv"
    if res.exists():
        r = pd.read_csv(res)
        scores = {(a, b): (c, d, e) for a, b, c, d, e in zip(r.mix_id, r.variant, r.clap_t, r.clap_a, r.lpaps)}
    pres = pipe / "metrics" / "results.csv"
    if pres.exists():
        r = pd.read_csv(pres)
        scores.update({(a, b): (c, d, e) for a, b, c, d, e in zip(r.mix_id, r.variant, r.clap_t, r.clap_a, r.lpaps)})

    cards = []
    for mid in chosen:
        m = meta.loc[mid]
        d = dataset / "mixtures" / mid
        tracks = [("התערובת", "_ref_mix", d / "mix.wav"),
                  (f"היעד הנקי (gt1): {m.target_class}", "_ref_gt1", d / "gt1.wav"),
                  (f"המפריע (gt2): {m.interferer_class}", None, d / "gt2.wav"),
                  ("היעד הנקי אחרי VAE ו־vocoder (התקרה)", "_ref_pipe_gt1", pipe / mid / "_ref_pipe_gt1.wav")]
        for b in args.steps:
            tracks.append((f"ZeroSep, {b} צעדים", f"steps{b}_seed{args.seed}", outputs / mid / f"steps{b}_seed{args.seed}.wav"))
        rows = []
        for label, var, path in tracks:
            if not path.exists():
                continue
            sc = scores.get((mid, var)) if var else None
            stext = (f'<span class="sc" dir="ltr">CLAP-T {sc[0]:.3f} · CLAP-A {sc[1]:.3f} · LPAPS {sc[2]:.2f}</span>'
                     if sc else "")
            rows.append(f'<div class="tr"><div class="lb">{html.escape(label)}</div>'
                        f'<audio controls preload="none" src="{html.escape(rel(path, page.parent))}"></audio>{stext}</div>')
        qs = "".join(
            f'<div class="q"><span class="ql">{b} צעדים: המפריע</span>'
            + "".join(f'<label><input type="radio" name="{mid}_{b}" value="{v}"> {t}</label>'
                      for v, t in [("removed", "הוסר"), ("weaker", "נחלש"), ("same", "לא השתנה")])
            + "</div>" for b in args.steps)
        cards.append(f'<section data-mix="{mid}"><h2><span dir="ltr">{mid}</span> · TIR <span dir="ltr">{m.tir_db:+g} dB</span>'
                     f' · prompt: <span dir="ltr">"{html.escape(m.prompt_target)}"</span></h2>{"".join(rows)}'
                     f'<div class="form">{qs}<textarea name="{mid}_note" placeholder="הערות (עיוות, ארטיפקטים, משהו מוזר)"></textarea></div></section>')

    doc = f"""<!DOCTYPE html><html lang="he" dir="rtl"><head><meta charset="utf-8"><title>האזנה לתוצאות ZeroSep</title>
<style>body{{font-family:system-ui,Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#1b2330}}
h1{{font-size:22px}} section{{border:1px solid #dde2ea;border-radius:10px;padding:12px 16px;margin:14px 0}}
h2{{font-size:16px;margin:0 0 8px}} .tr{{display:flex;align-items:center;gap:12px;margin:4px 0;flex-wrap:wrap}}
.lb{{width:300px}} audio{{height:32px;width:300px}} .sc{{font-size:12px;color:#5d6877}}
.form{{margin-top:8px;background:#f5f7fa;border-radius:8px;padding:8px 10px}} .q{{margin:3px 0}} .ql{{display:inline-block;width:150px}}
label{{margin-inline-end:14px}} textarea{{width:100%;margin-top:6px;min-height:36px;font:inherit}}
button{{font:inherit;padding:6px 14px;border-radius:6px;border:1px solid #9aa6b5;background:#fff;cursor:pointer}}</style></head><body>
<h1>האזנה לתוצאות ZeroSep</h1>
<p>לכל תערובת: האזינו לתערובת, ליעד הנקי ולמפריע, ואז לפלטים. סמנו אם המפריע הוסר, נחלש או לא השתנה.
התשובות נשמרות בדפדפן; בסוף לחצו "הורדת התשובות" ושלחו את הקובץ לקבוצה.
הפלטים: seed <span dir="ltr">{args.seed}</span>. ציונים: CLAP-T ו־CLAP-A גבוה = טוב, LPAPS נמוך = טוב.</p>
<p><button id="dl">הורדת התשובות (CSV)</button></p>
{"".join(cards)}
<script>
const KEY='zerosep-listening';
let saved={{}}; try{{saved=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
document.querySelectorAll('input[type=radio]').forEach(el=>{{ if(saved[el.name]===el.value) el.checked=true;
  el.addEventListener('change',()=>{{saved[el.name]=el.value; try{{localStorage.setItem(KEY,JSON.stringify(saved))}}catch(e){{}}}}); }});
document.querySelectorAll('textarea').forEach(el=>{{ el.value=saved[el.name]||'';
  el.addEventListener('input',()=>{{saved[el.name]=el.value; try{{localStorage.setItem(KEY,JSON.stringify(saved))}}catch(e){{}}}}); }});
document.getElementById('dl').onclick=()=>{{
  const steps={json.dumps(args.steps)}; const rows=[['mix_id','steps','interferer','note']];
  document.querySelectorAll('section').forEach(s=>{{const m=s.dataset.mix; const note=(saved[m+'_note']||'').replace(/"/g,'""');
    steps.forEach(b=>rows.push([m,b,saved[m+'_'+b]||'','"'+note+'"']));}});
  const blob=new Blob(['\\ufeff'+rows.map(r=>r.join(',')).join('\\n')],{{type:'text/csv'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='listening_answers.csv'; a.click();}};
</script></body></html>"""
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(doc, encoding="utf-8")
    print(f"{len(chosen)} mixtures: {', '.join(chosen)}\n-> {page}  (open it in Chrome)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
