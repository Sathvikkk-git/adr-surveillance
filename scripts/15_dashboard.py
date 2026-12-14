"""Phase 12 (D34) - one self-contained offline page: reports/dashboard.html.

Built ONLY from the files in reports/ (tables, JSON, figures): no number is typed here. The page needs no server and
no internet: images are embedded, and a small script searches the drug-ADR signal table. Open it by double-clicking.

Usage:
    python scripts/15_dashboard.py
"""

from __future__ import annotations

import base64
import html
import json
import sys
from datetime import date

import pandas as pd

from adr import config

T, F = config.TABLES, config.FIGURES


def jload(name):
    p = T / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def img(name: str, alt: str) -> str:
    p = F / name
    if not p.exists():
        return ""
    b = base64.b64encode(p.read_bytes()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b}">'


def fig(name: str, title: str, caption: str) -> str:
    tag = img(name, title)
    return f'<figure><div class="frame">{tag}</div><figcaption><b>{html.escape(title)}.</b> {html.escape(caption)}</figcaption></figure>' if tag else ""


def tile(value: str, label: str, note: str = "") -> str:
    return (f'<div class="tile"><div class="v">{html.escape(value)}</div><div class="l">{html.escape(label)}</div>'
            f'<div class="n">{html.escape(note)}</div></div>')


def main() -> int:
    pre, eda, graph, adr = jload("preprocess_summary.json"), jload("eda_summary.json"), jload("graph_metrics.json"), jload("adr_summary.json")
    sig, st, ev, ex = jload("signals_summary.json"), jload("stats_results.json"), jload("eval_weak.json"), jload("extractor_validation.json")
    if not all([pre, eda, graph, adr, sig, st, ev]):
        print("STOPPED: run the earlier scripts first (03, 04, 07, 10, 11, 11b, 12, 13).")
        return 1
    sent = jload("sentiment_summary.json")
    n_rows, n_texts = pre["rows_total"], pre["text_groups"]["distinct_texts"]
    flagged = adr["flagged_one_row_per_text"]["share_flagged_pct"]
    main_set = ev["unseen-text test rows, one per text (main)"]
    lr = main_set["logreg"]

    tiles = [
        tile(f"{n_rows:,}", "patient reviews", f"{n_texts:,} distinct texts (brand and generic copies counted once)"),
        tile(f"{graph['n_drugs']:,}", "drugs", f"{graph['n_conditions']:,} conditions"),
        tile(f"{flagged:.1f}%", "of texts carry a potential-ADR flag", "a screening flag from a word list; accuracy comes from the human-labelled set"),
        tile(f"{sig['strict_signals_evans_and_ROR_lower_gt_1_and_BH_q_lt_0.05']:,}", "drug-ADR pairs pass the strict signal screen",
             f"of {sig['pairs_with_3_or_more_comentions']:,} tested; rank by strength, not by passing"),
        tile(f"{sent['spearman_polarity_vs_rating_one_per_text']['rho']:.2f}", "sentiment vs star rating (Spearman)", "weak but real: TextBlob is a blunt instrument"),
        tile(f"{lr['f1']:.2f}", "classifier F1 vs the rule", "on unseen texts; this is how well it copies the rule, not real accuracy"),
    ]
    if ex:
        prov = pd.read_csv(config.ANNOTATION / "label_provenance.csv") if (config.ANNOTATION / "label_provenance.csv").exists() else None
        n_user = int((prov["source"] == "user").sum()) if prov is not None else 0
        gold = (f"precision {ex['precision']['value']:.2f} ({ex['precision']['ci95_low']:.2f}-{ex['precision']['ci95_high']:.2f}), "
                f"recall {ex['recall']['value']:.2f} ({ex['recall']['ci95_low']:.2f}-{ex['recall']['ci95_high']:.2f}), "
                f"F1 {ex['f1']['value']:.2f} ({ex['f1']['ci95_low']:.2f}-{ex['f1']['ci95_high']:.2f})")
        gold_html = (f'<div class="pending"><b>Validation against {ex["n"]} labelled reviews:</b> {html.escape(gold)}.<br>'
                     f'<b>How the labels were made:</b> {n_user} rows by the project author and {ex["n"] - n_user} drafted by an AI assistant from the written guidelines, '
                     f'then accepted by the author. They are not independent human labels, so treat these scores as provisional.</div>')
        gj = jload("eval_gold.json")
        if gj:
            names = {"rule": "Word list", "logreg": "Logistic regression", "logreg_recall90": "Logistic regression (recall 0.90)", "rf": "Random forest"}
            rows = "".join(f'<tr><td>{names.get(k, k)}</td><td class="n">{v["precision"]:.2f}</td><td class="n">{v["recall"]:.2f}</td>'
                           f'<td class="n">{v["f1"]:.2f} <small>({v["f1_ci95"][0]:.2f}-{v["f1_ci95"][1]:.2f})</small></td></tr>' for k, v in gj.items())
            gold_html += ('<section><h2>Word list against the classifiers (labelled reviews)</h2><div class="search"><div class="tablewrap"><table>'
                          '<thead><tr><th>Method</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">F1 (95% interval)</th></tr></thead>'
                          f'<tbody>{rows}</tbody></table></div><small>The intervals overlap: with 300 reviews the methods cannot be separated.</small></div></section>')
        cd = jload("external_cadec.json")
        if cd:
            gold_html += ('<section><h2>Outside check: CADEC forum posts</h2><div class="search">'
                          f'<p class="lead">On {cd["n_posts"]:,} patient posts annotated by people (CSIRO), the unchanged word list scores precision '
                          f'{cd["precision"]["value"]:.2f}, recall {cd["recall"]["value"]:.2f} ({cd["recall"]["ci95_low"]:.2f}-{cd["recall"]["ci95_high"]:.2f}), '
                          f'F1 {cd["f1"]["value"]:.2f}. {100 * cd["share_posts_with_adr"]:.0f}% of these posts contain a side effect, so precision is close to the flag-everything baseline '
                          f'({cd["share_posts_with_adr"]:.2f}); recall is the informative number. The list has a term from {100 * cd["phrase_coverage"]:.0f}% of the {cd["n_adr_phrases"]:,} side-effect phrases people marked.</p></div></section>')
        et = T / "extractor_error_types.csv"
        if et.exists():
            e = pd.read_csv(et)
            nice = {"condition_or_history": "the 'side effect' is the illness or history", "other_drug_or_cause": "belongs to another drug or cause",
                    "not_own_experience": "not the writer's own experience", "negation_missed": "negation missed", "borderline_guideline_gap": "borderline, rule unclear",
                    "term_not_in_lexicon": "wording not in the word list", "unspecific_or_narrative": "unspecific or told as a story",
                    "removed_from_lexicon_D37": "term removed from the list on purpose", "negation_wrong": "wrongly treated as negated"}
            rows = "".join(f'<tr><td>{"False alarm" if r.error == "false positive" else "Missed"}</td><td>{html.escape(nice.get(r.error_type, r.error_type))}</td><td class="n">{r.n}</td></tr>' for r in e.itertuples())
            gold_html += ('<section><h2>Where the word list goes wrong</h2><div class="search"><div class="tablewrap"><table><thead><tr><th>Error</th><th>Reason</th><th class="n">Reviews</th></tr></thead>'
                          f'<tbody>{rows}</tbody></table></div></div></section>')
    else:
        gold_html = ('<p class="pending"><b>Human validation pending.</b> The 300-review gold set has not been labelled yet, so no number on this page '
                     'says how accurate the word list is. Until then, read every flag as a hint for a human reader.</p>')

    h = st["H1"]; h3 = st["H3"]; h4 = st["H4"]
    sections = [
        ("What patients write", "".join([
            fig("eda_rating_distribution.png", "Ratings", "How patients rate their drugs."),
            fig("eda_top_conditions.png", "Conditions", "The most-reviewed conditions."),
            fig("eda_reviews_per_year.png", "Reviews per year", "How the number of reviews changed over time."),
        ])),
        ("How patients feel: sentiment", fig("sentiment_by_rating.png", "TextBlob polarity by rating",
            "Sentiment rises with the star rating but overlaps a lot; many positive-rated reviews describe side effects.")),
        ("Which drugs are reviewed for which conditions", fig("graph_drug_condition.png", "Drug-Condition graph",
            "Line width = number of reviews for the pair.")),
        ("Potential signals", fig("signals_top.png", "Strongest drug-ADR pairs", "Reporting odds ratio with 95% interval (log scale). Some strong pairs are not side effects (see limits).")
         + fig("quadrants.png", "Satisfied despite a flag", "A potential-ADR flag does not mean a bad review.")
         + fig("adr_trend.png", "Flags over time", "Share of review texts with a flag, per year.")),
        ("Statistical tests", f'<p class="lead">Rating differs across the 8 most-reviewed conditions (ANOVA eta-squared {h["eta_squared"]:.3f}, {h["eta_squared_size"]}); '
         f'condition and the potential-ADR flag are associated (Cramer\'s V {h3["cramers_v"]:.2f}, {h3["cramers_v_size"]}); flagged reviews rate {abs(h4["mean_diff_1_minus_0"]):.2f} points lower on average '
         f'(Cohen\'s d {h4["cohens_d"]:.2f}, {h4["cohens_d_size"]}). Associations only; no causes.</p>'
         + fig("stats_rating_box.png", "Rating by condition", "Box = middle 50% of ratings.")
         + fig("stats_chi2_heatmap_adr.png", "Condition vs flag", "Orange = more flags than expected, blue = fewer.")),
        ("Classifier and its explanation", fig("logreg_top_coefficients.png", "Words the classifier uses", "It mostly relearns the word list and its negations.")
         + fig("eval_weak_confusion_logreg.png", "Classifier vs the rule", "Agreement with the word-list flag on unseen texts.")),
    ]
    body = "".join(f'<section><h2>{html.escape(t)}</h2>{c}</section>' for t, c in sections if c)

    sg = pd.read_csv(T / "signals_all.csv")
    sg = sg[sg["strict_signal"]][["drugName", "canonical_adr", "a", "n_drug", "rate_drug_pct", "rate_others_pct", "ROR", "ROR_ci_low"]]
    data = [[r.drugName, r.canonical_adr, int(r.a), int(r.n_drug), round(r.rate_drug_pct, 1), round(r.rate_others_pct, 2), round(r.ROR, 1), round(r.ROR_ci_low, 1)]
            for r in sg.itertuples()]

    page = TEMPLATE.replace("__TILES__", "".join(tiles)).replace("__GOLD__", gold_html).replace("__BODY__", body) \
        .replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__DATE__", date.today().isoformat()) \
        .replace("__NTEXTS__", f"{n_texts:,}")
    out = config.REPORTS / "dashboard.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(data):,} searchable signal rows)")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ADR Surveillance Dashboard</title>
<style>
:root{--bg:#fcfcfb;--card:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--line:#e7e6e2;--blue:#2a78d6;--orange:#eb6834;--warn:#fff4e5}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#141413;--card:#1d1d1b;--ink:#f1f0ec;--ink2:#b3b1aa;--line:#33322f;--warn:#2b2316}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:1.7rem;margin:0 0 4px}h2{font-size:1.25rem;margin:40px 0 12px}
.sub{color:var(--ink2);margin:0 0 20px}
.notice{background:var(--warn);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:16px 0;font-size:.95rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.tile .v{font-size:1.7rem;font-weight:700;color:var(--blue)}.tile .l{font-weight:600}.tile .n{color:var(--ink2);font-size:.85rem;margin-top:4px}
figure{margin:18px 0}.frame{background:#fcfcfb;border:1px solid var(--line);border-radius:10px;padding:6px;overflow-x:auto}
.frame img{display:block;max-width:100%;height:auto;margin:0 auto}figcaption{color:var(--ink2);font-size:.9rem;margin-top:6px}
.lead{margin:0 0 8px}.pending{background:var(--warn);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.ok{color:var(--ink)}
.search{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
input{width:100%;padding:10px 12px;font-size:1rem;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink)}
table{width:100%;border-collapse:collapse;margin-top:10px;font-size:.9rem}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--ink2);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.tablewrap{overflow-x:auto}small{color:var(--ink2)}ul{padding-left:20px}
</style></head><body><div class="wrap">
<h1>ADR Surveillance &amp; Pharmacovigilance Sentiment Intelligence</h1>
<p class="sub">Local pipeline results on the UCI Drugs.com review dataset. Generated __DATE__ from the files in <code>reports/</code>.</p>
<div class="notice"><b>Screening output only.</b> A potential signal is a hint for a human reader, not a diagnosis, a safety conclusion or proof that a drug caused anything.</div>
<div class="tiles">__TILES__</div>
__GOLD__
<section><h2>Search the potential signals</h2>
<div class="search"><label for="q">Type a drug or a side effect (for example <i>isotretinoin</i> or <i>hot flashes</i>)</label>
<input id="q" type="search" placeholder="drug or side effect" autocomplete="off">
<div class="tablewrap"><table id="t"><thead><tr><th>Drug</th><th>Side effect (word-list name)</th><th class="n">Reviews with it</th><th class="n">% of this drug's reviews</th><th class="n">% of other drugs'</th><th class="n">ROR</th><th class="n">ROR lower 95%</th></tr></thead><tbody></tbody></table></div>
<small id="hint"></small></div></section>
__BODY__
<section><h2>Limits to keep in mind</h2><ul>
<li>These are patient reviews, not safety reports; the number of people taking each drug is unknown.</li>
<li>The side-effect flag comes from a word list. It cannot read context: a patient describing their own illness, or a benefit, can be flagged. Some strong "signals" are of this kind (for example an itch for an anti-itch product, or dreams for a drug used against nightmares).</li>
<li>With __NTEXTS__ review texts almost every difference is statistically significant; look at effect sizes and interval widths.</li>
<li>Classifier scores against the rule only show how well it copies the rule. Real accuracy needs the human-labelled set.</li>
</ul></section>
</div>
<script>
const D=__DATA__;
const q=document.getElementById('q'),tb=document.querySelector('#t tbody'),hint=document.getElementById('hint');
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function render(){
  const s=q.value.trim().toLowerCase();
  let rows=s?D.filter(r=>r[0].toLowerCase().includes(s)||r[1].toLowerCase().includes(s)):D;
  rows=rows.slice().sort((a,b)=>b[7]-a[7]);
  const shown=rows.slice(0,25);
  tb.innerHTML=shown.map(r=>'<tr><td>'+esc(r[0])+'</td><td>'+esc(r[1])+'</td><td class="n">'+r[2]+'</td><td class="n">'+r[4]+'</td><td class="n">'+r[5]+'</td><td class="n">'+r[6]+'</td><td class="n">'+r[7]+'</td></tr>').join('');
  hint.textContent=(s?rows.length+' matching pairs; ':D.length+' strict signal pairs; ')+'showing the strongest '+shown.length+', ranked by the lower bound of the ROR. ROR = reporting odds ratio against all other drugs.';
}
q.addEventListener('input',render);render();
</script></body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
