# Make a blind 60-answer sheet for hand-checking the AI grader.
# Run from the repository root:  python results/v2/hand_check/make_hand_check_60.py
#
# Which 60 answers:
#   - all 17 answers the grader flagged UNSUPPORTED or WRONG (the main result),
#   - all 5 WITH_CHECK answers that declined an answerable question (the check's cost),
#   - 38 more answers picked at random (fixed seed, so it can be repeated).
# A purely random 60 would include almost no flagged answers, so it could not test the main result.
#
# The sheet does NOT show the AI grader's label, so the human labels are not influenced by it.
# The AI labels are saved in a separate key file, used later to measure agreement.
import os
import pandas as pd

FOLDER = os.path.join("results", "v2", "hand_check")
answers = pd.read_csv(os.path.join("results", "v2", "answers.csv"))

flagged = answers[answers.label.isin(["UNSUPPORTED", "WRONG"])]
needless_declines = answers[(answers.version == "WITH_CHECK") &
                            (answers.type == "answerable") &
                            (answers.label == "DECLINED")]
chosen = pd.concat([flagged, needless_declines])

others = answers.drop(chosen.index)
random_others = others.sample(60 - len(chosen), random_state=2026)
sample = pd.concat([chosen, random_others])

# Shuffle so flagged and normal answers are mixed and cannot be guessed from their position.
sample = sample.sample(frac=1, random_state=7).reset_index(drop=True)
sample.insert(0, "row", range(1, len(sample) + 1))

sheet = sample[["row", "id", "question", "answer"]].copy()
sheet["your_label"] = ""   # CORRECT, UNSUPPORTED, WRONG or DECLINED
sheet["note"] = ""         # optional: why
sheet.to_csv(os.path.join(FOLDER, "hand_check_60_TO_FILL.csv"), index=False, encoding="utf-8-sig")

# Mark why each answer was chosen, so the agreement can be reported separately for each group.
chosen_keys = set(zip(chosen.id, chosen.version, chosen["sample"]))
key = sample[["row", "id", "version", "sample", "label", "reason"]].copy()
key["why_chosen"] = "random"
for index, row in key.iterrows():
    if (row["id"], row["version"], row["sample"]) in chosen_keys:
        key.loc[index, "why_chosen"] = "flagged_or_needless_decline"
key.to_csv(os.path.join(FOLDER, "hand_check_60_ai_key.csv"), index=False, encoding="utf-8-sig")
print("sheet rows:", len(sheet))
