# Annotation guidelines (Phase 8, D25)  —  DRAFT: edit them BEFORE you start labelling

Write the rule first, then label. Do not change the rule halfway; if you must, re-check the rows you already did.

## The question
For each review: **does the reviewer report experiencing at least one unwanted effect while taking THIS drug?**
This is a screening label ("potential ADR"). You are not deciding whether the drug *caused* it.

## Fill in these three columns of `annotation/gold_sample.csv`
| Column | What to write |
|---|---|
| `human_adr` | `1` = yes, `0` = no. Every row needs one of these two. |
| `human_terms` | The unwanted effect(s) you saw, in a few words, separated by `;` (e.g. `nausea; weight gain`). Leave empty for 0. |
| `notes` | Anything doubtful. Required when you were unsure. |

## Label 1 when
- The reviewer says this drug gave them (or they got while on it) an unwanted physical or mental effect: nausea, headache, weight gain, mood swings, spotting, dizziness...
- The effect is mentioned together with other good things ("works great, but I get dry mouth") — still 1.

## Label 0 when
- Only benefits are described.
- The unwanted effect belongs to a **different or previous** drug ("on the pill before this I had migraines").
- The effect is **explicitly absent** ("no side effects", "I did not get nauseous").
- Only **lack of effect** is described ("did not work", "too expensive").
- The "effect" is the **condition being treated** (an insomnia review that says "I still cannot sleep").
- The effect is described as something the drug **fixed** ("my cramps disappeared").
- The review is a question or a story with no personal experience of the drug.

## When unsure
Apply the rule as written, write the doubt in `notes`, and move on. Do not look at the rating, the extractor output or `reports/` while labelling (blind labelling: seeing the extractor's answer makes you agree with it).

## Six worked examples (invented for this guide; not from the data)
| Review (shortened) | Label | Why |
|---|---|---|
| "Great for my acne. Skin is clear after 2 months." | 0 | Only a benefit. |
| "Works well but I feel dizzy for an hour after each dose." | 1 | Benefit **and** an unwanted effect. |
| "Switched from Drug A because it gave me terrible headaches. This one is fine, no problems." | 0 | The headaches belong to the previous drug; the effect is absent for this one. |
| "I took it for insomnia and I am still awake at 3am every night." | 0 | Lack of effect / the condition itself, not a new effect. |
| "No weight gain, but my mood was all over the place." | 1 | One effect is denied, another is reported. |
| "My doctor warned me about nausea but I haven't had any yet." | 0 | Explicitly absent. |

## Practical
- Open the CSV in Excel or a text editor; keep the file as CSV (UTF-8). Do not sort or delete rows.
- 300 reviews take about 2 to 3 hours. Do it in two or three sittings; note your breaks if your attention drops.
- Do not edit the `review` text.
- When you finish, tell me ("labels done"). I then run `scripts/09_validate_extractor.py`.
- Do not tune the lexicon on these 300 reviews afterwards. If you want to improve the lexicon, use a different sample and record it in `DECISIONS.md`.
