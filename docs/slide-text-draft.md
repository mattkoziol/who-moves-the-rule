# Slide text draft (≤ 6 lines per slide, ≥ 20 pt)

Draft wording to rewrite in your own voice. Numbers are from `data/app/results.json` (commit a4a5b9a).
Slide sizes: Canva 1920 × 1080. Titles 64 pt (≈ 32 pt on a 13.3-inch slide), body 44 pt (≈ 22 pt), notes 40 pt.

---

## 1 · Title
**Who Moves the Rule?:** Linking Public Comments to EPA Rule Revisions, Paragraph by Paragraph
**Matthew Koziol** · Florida State University · IDC4290, December 2026

> Say: "I'm Matthew Koziol. Today I'm presenting Who Moves the Rule, which links public comments to the exact
> paragraphs EPA rewrote between a proposed and final rule."

## 2 · Problem (P) and prior work (S)
Title: **310,315 people commented on five EPA rules. Which comments changed them?**
- Every rule goes proposed → public comments → final, and the comments are public
- 90% of those people signed mass-campaign form letters
- Prior work: counts comments, or hand-codes a few rules [cite]
- Gap: nobody links comments to the exact paragraphs that changed

(keep the proposed → comments → ? → final diagram above the bullets)

> Say: "Agencies must read every comment, but nobody can see which ones mattered."
> Before presenting: replace [cite] with the papers we verify for the report's related work.

## 3 · Data
Title: **Five EPA rules, proposed in 2023 and finalized in 2024**
Figure: `figures/slide_rules_table.png` (x 140, y 230, width 1640)
- One line under the table: Sources: Regulations.gov + Federal Register. "Rewritten" = under 75% of wording kept

## 4 · Challenges (C)
Title: **Three things make this hard**
Figure: `figures/slide_people_vs_commenters.png` (right half: x 1000, y 230, width 780)
Left half, three challenges (tag each C1–C3 in navy):
- **C1** Form letters: 90% of "people" are campaign signers
- **C2** Comments hide in PDFs, some scanned
- **C3** No answer key: which paragraph is a comment about?

> Say: "Also, the rules differ: 11% to 58% of paragraphs rewritten, so I only compare within a rule."

## 5 · Method (M)
Title: **Each step answers one challenge**
(keep the two-row diagram; add C1/C2 tags on "Group form letters, OCR" and C3 on "Link to paragraphs")
- New vs. counting comments: paragraph level, distinct commenters, attachments, two link methods

> Say: "To address C1 we group form letters; for C2 we extract and OCR attachments; for C3 we use comments
> that cite a section number as a free answer key."

## 6 · Evaluation setup
Title: **Setup: 1,940 paragraphs, 924 labeled passages, 3 baselines**
Three columns (heading + 2 lines each):
- **Data:** 5 rules · 1,940 paragraphs · 7,597 distinct commenters
- **Baselines:** random pick · keyword (TF-IDF) · meaning (embedding)
- **Metrics:** right section on first guess · rewrite rate with vs. without commenters, within each rule
Bottom line: **RQ1** linking accuracy · **RQ2** do commented paragraphs change more · **RQ3** does who matter · **RQ4** sensitivity

## 7 · Results
Title: **Commented paragraphs were rewritten 1.7× as often, but clearly in only 2 of 5 rules**
Figures: `figures/slide_matcher_accuracy.png` (x 140, y 200, width 1640),
`figures/slide_rewrite_ratios.png` (x 140, y 590, width 1640)

> Say: "Every matcher beats random; combined ties keyword. Commented paragraphs: 1.7× overall, driven by trucks
> and coal ash. Citations alone: no difference. By group, all 1.3–1.7×: nobody stands out."

## 8 · Case study + sensitivity
Title: **A rewrite up close, and the result holds at any cutoff**
Left: `figures/slide_redline.png` (x 140, y 300, width 800), caption above it: "Most-discussed PFAS paragraph: 63% kept"
Right: `figures/slide_threshold_sensitivity.png` (x 1000, y 230, width 800)

> Say: "EPA moved the trigger numbers into a table. On the right: from 60% to 90%, commented paragraphs are
> rewritten more often."
> Failure case (say it): "In the cars rule only 1 in 3 confident matches lands in the exact cited section."

## 9 · Conclusion (three lines + limits)
Title: **Who moves the rule? Organizations, not crowds**
1. **Conceptually:** links comments to the exact paragraphs that changed, not just counts
2. **Technically:** form-letter grouping, attachment OCR, and section citations as a free answer key
3. **Experimentally:** 5 rules, 1,940 paragraphs: commented paragraphs 1.7× as likely rewritten; more organizations → 1.46× odds; campaign size → no effect
- Limits: five rules, one year; association, not cause

## 10 · Thank you
**Thank you. Questions?**
Matthew Koziol · [your FSU email]
Code: github.com/mattkoziol/who-moves-the-rule · Dashboard: [Streamlit URL once deployed]

## Backup slides (11+)
- B1 Full matcher accuracy table (`figures/matcher_accuracy.png`)
- B2 Who commented: rule-adjusted ratios by group
- B3 Rewrite share per rule (`figures/rewrite_share.png`)
- B4 Pipeline details: comment window, placeholder dates, cutoff calibration
