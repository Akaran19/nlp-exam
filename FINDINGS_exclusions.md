# Answer verification and exclusions: findings (21–22 Dec 2026)

Working notes, not exam text. The analysis and checks below were done with Claude Code (AI).
Before using any of it in the exam, verify it yourself and disclose the AI help as the exam rules require.

## 1. What was done, and by whom

| Step | Done by | Status |
|---|---|---|
| Idea: check final answers before comparing solutions | | |
| Match the 50 problems to OpenMathReasoning (`pilot/match_openmath.py`, `pilot/openmath_match.csv`) | Claude | 48/50 found |
| Automatic + manual comparison of final answers | Claude | done, **not yet checked by you** |
| Counterexamples / searches for the 8 excluded problems (`scripts/verify_exclusions.py`) | Claude | all 8 pass, **not yet checked by you** |
| Exclusion list (`exploration/exclusions.csv`) and code to drop excluded problems (`exploration/exclusions.py`) | Claude | done |
| `--all-problems` option in `scripts/run_analysis.py` and `pilot/explore_exploit.py` | Claude | done |
| Reruns: TF-IDF, MiniLM paragraph, MiniLM sentence, on 42 pairs | Claude | done |
| Check that the 50-problem reruns reproduce the committed results | Claude | TF-IDF and MiniLM paragraph: identical |
| Notebook `nbs/nemotron_exploration.ipynb` | | still uses all 50 problems |
| Commit | | nothing committed |

Fill in the first row and anything else you decided yourself.

## 2. Exclusions

The `expected_answer` field equals the human final answer for all 50 problems, so it cannot be used to check the human
solutions. The problems were looked up in OpenMathReasoning (reference answers extracted from the AoPS forum threads);
48 of 50 were found. Disagreements were investigated, not taken as proof, because the references also contain errors.

8 problems excluded (16%), for both groups, since the analyses are paired by problem → **42 pairs**.

| Problem (pilot_id) | Human | QwQ | Reason | Evidence |
|---|---|---|---|---|
| 5 | Wrong | Wrong | Every perfect square works, not only 0 and 1 | Derivation, reference |
| 8 | Correct | Wrong | Omits f = 1 | Substitution |
| 11 | Wrong | Correct | (0, y, 2^y) works for every y | Substitution |
| 13 | Incomplete | Incomplete | Omits e.g. (−8, −18) | Exhaustive search |
| 28 | Correct | Wrong | Wrong set of solvable boards | Search, IMO Shortlist 1998 C7 |
| 31 | – | – | Faulty question: missing "D between A and E" | AIME I 2012, Problem 12 |
| 41 | – | – | Faulty question: any positive a works | Substitution |
| 46 | Wrong | Wrong | Includes invalid solutions | Numerical check, reference |

- Wrong/incomplete answers: 1 human only, 2 QwQ only, 3 both. 2 faulty questions.
- Accuracy on the 48 well-posed problems: human 44/48 (91.7%), QwQ 43/48 (89.6%).
  (Earlier figures 46/50 and 45/50, and "≥48/50" / "≈47/50" in Notion, are outdated.)
- Limits: for 38 of the 42 kept problems the answer was accepted because human, QwQ and reference agree, not proven.
  Shared errors are possible (problems 5, 13 and 46 had both wrong). Only final answers were assessed, not the reasoning.

## 3. Results, 50 → 42 pairs

Paired Wilcoxon signed-rank test per problem. Medians shown for 42 pairs unless two values are given.

### TF-IDF (`results/excl/`)

| Measure | Human 50 → 42 | QwQ 50 → 42 | p (42) |
|---|---|---|---|
| Exploration share | 0.342 → 0.317 | 0.737 → 0.707 | < 0.001 |
| Novelty | 0.651 → 0.623 | 0.528 → 0.527 | < 0.001 |
| Step distance | 0.828 → 0.816 | 0.827 → 0.823 | 0.465 |

Novelty is still confounded by solution length.

### MiniLM, paragraph steps (`pilot/ee_*_excl.csv`)

| Measure | Human 50 → 42 | QwQ 50 → 42 | p 50 → 42 |
|---|---|---|---|
| Idea paths | 7 → 7 | 9 → 9 | 0.003 → < 0.001 |
| Exploration rate | 0.199 → 0.180 | 0.121 → 0.142 | 0.002 → 0.022 |
| Returns | 1 → 2 | 5 → 5 | < 0.001 → < 0.001 |
| Return rate | 0.038 → 0.049 | 0.101 → 0.093 | < 0.001 → 0.003 |
| Mean depth | 3.52 → 3.67 | 3.97 → 3.83 | 0.097 → 0.258 |
| Max depth | 11 → 11 | 13 → 13 | < 0.001 → 0.005 |
| Step distance | 0.447 → 0.437 | 0.416 → 0.415 | 0.005 → 0.028 |
| Vendi gain per step | 0.315 → 0.315 | 0.171 → 0.173 | < 0.001 → < 0.001 |
| Vendi total | 9.50 → 9.73 | 11.39 → 11.32 | < 0.001 → < 0.001 |
| Miracle steps | 0 → 0 | 0 → 0 | 0.220 → 0.180 |

Exploration-rate threshold sensitivity (42 pairs): p = 0.0002 / 0.022 / 0.009 at the 60th / 75th / 90th percentile.

### MiniLM, sentence steps (`pilot/ee_*_sent_excl.csv`)

| Measure | Human (42) | QwQ (42) | p 50 → 42 |
|---|---|---|---|
| Exploration rate | 0.144 | 0.110 | < 0.001 → < 0.001 |
| Returns | 8 | 13 | 0.002 → 0.007 |
| Max depth | 15.5 | 23 | < 0.001 → 0.003 |
| Step distance | 0.588 | 0.561 | 0.003 → 0.006 |
| Vendi gain per step | 0.261 | 0.168 | < 0.001 → < 0.001 |
| Idea paths, return rate, mean depth, Vendi total, miracle steps | | | n.s. at both |

Exploration-rate threshold sensitivity (42 pairs): p < 0.001 / < 0.001 / 0.013.

### Observations (for you to interpret)

- No significant result changes direction from 50 to 42 pairs, in any of the three analyses.
- MiniLM paragraph exploration rate weakens most (gap −0.047 → −0.030, p 0.002 → 0.022).
- Step distance: no difference with TF-IDF, but human higher with MiniLM (both step sizes).
- Idea paths and return rate: significant with paragraph steps, not with sentence steps.
- Vendi total: QwQ higher with paragraph steps, no difference with sentence steps.

## 4. Reproducing

```bash
source .venv/bin/activate
python scripts/verify_exclusions.py               # checks the 8 exclusions
python scripts/run_analysis.py                    # TF-IDF, 42 pairs -> results/excl/
python scripts/run_analysis.py --all-problems     # TF-IDF, 50 -> results/
python pilot/explore_exploit.py [--sentences] [--all-problems]   # MiniLM; suffix _excl / _sent
```

## 5. To do yourself

- [ ] Work through each of the 8 excluded problems by hand and confirm or reject the reason.
- [ ] Read `scripts/verify_exclusions.py` and make sure you can explain each check.
- [ ] Spot-check some of the 38 problems accepted on agreement.
- [ ] Decide how to interpret the representation and step-size differences in section 3.
- [ ] Write the Dataset/Methods paragraph on exclusions in your own words.
- [ ] Update the notebook, or say in the write-up that it shows the 50-problem version.
- [ ] Disclose the AI assistance as the exam rules require.
- [ ] Commit.
