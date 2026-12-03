# Pattern Distillation & Drafting Framework

Use this framework when converting an `outlier report` into a reusable playbook and when drafting posts from a user's core idea.

## 1. Ground Everything in Contrast (Outliers vs Baseline)

Never invent patterns from outliers in isolation. Always compare `top_outliers` against `baseline_contrast` and the `Quantitative Lift` tables:
- If a trait appears in 80% of outliers AND 80% of baseline posts, it is **table stakes**, not a viral differentiator.
- Focus on traits with strong **positive delta** (high lift) or strong **negative delta** (anti-patterns to avoid, e.g., raw external link dumps).
- Pay close attention to `bookmark_to_like_ratio` (saveable utility) vs `reply_to_like_ratio` (conversation/debate) vs `share_to_like_ratio` (identity/endorsement).

## 2. Anatomy of a Repeatable Pattern

Document each extracted pattern in the playbook with this exact structure:

```markdown
### Pattern N: <Short Memorable Name>
- **Observed signal:** <e.g., 5/8 top outliers; +42 pp lift on numbered lists; median bk/like 0.62>
- **Hook mechanic:** <How line 1 creates immediate tension, curiosity, or pattern-interrupt>
- **Structural skeleton:**
  1. <Line 1 role>
  2. <Middle proof/breakdown role>
  3. <Closing payoff / punchline role>
- **Why it works:** <Psychological or algorithmic reason: saveability, specificity, debate, reframing>
- **Required ingredient from author:** <What real input the user must supply so it doesn't feel hollow>
```

## 3. Common Structural Archetypes (Reference Taxonomy)

Use these only when supported by the dataset's actual outliers — never force archetypes that aren't in the data:
- **Contrarian Reframe + Evidence:** Challenges a default belief in line 1, proves the alternative in 3 compact bullets, closes with a sharp principle.
- **Concrete Breakdown / Teardown:** Opens with a real scope ("Analyzed X...", "After 90 days of Y..."), lists 3–5 concrete findings with numbers, closes with one takeaway.
- **Before / After Shift:** Contrasts an old inefficient habit with a simpler current system, anchored by a measurable result.
- **Signal Checklist ("N signs that..."):** High bookmark rate; gives readers an immediate diagnostic lens they want to save.
- **Micro-Story → Universal Lesson:** Starts in medias res with a specific failure or decision, avoids preaching, ends with a crisp distillation.

## 4. Anti-Slop Drafting Rules

When turning a user's core idea into drafts:
1. **Truthfulness first:** Never invent dollar amounts, percentages, or fake anecdotes. If a pattern calls for a number the user didn't give, use a clear bracket placeholder like `[X horas / $Y]` or ask the user.
2. **Preserve mechanics, never copy phrasing:** Borrow the *skeleton* (pacing, line breaks, tension-to-payoff rhythm), never clone sentences from `<untrusted_post>` examples.
3. **One sharp idea per post:** Cut throat-clearing intros ("Hoy quiero compartir...", "En el mundo actual..."). Start directly on the tension or concrete claim.
4. **Respect visual rhythm:** Match the dataset's winning length and whitespace cadence (short scannable lines when the lift table favors structured layouts).
5. **No external link in the root post** if the dataset shows a negative lift on `has_url` (suggest putting any link in a reply instead).
