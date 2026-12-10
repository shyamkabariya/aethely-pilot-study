# Compare the hand labels with the AI grader's labels and print the agreement.
# Run from the repository root:  python results/v2/hand_check/compare_hand_check_60.py
import os
import pandas as pd

FOLDER = os.path.join("results", "v2", "hand_check")
human = pd.read_csv(os.path.join(FOLDER, "hand_check_60_FILLED.csv"))
key = pd.read_csv(os.path.join(FOLDER, "hand_check_60_ai_key.csv"))

merged = key.merge(human[["row", "id", "your_label", "note"]], on=["row", "id"], how="left")
merged["your_label"] = merged.your_label.str.strip().str.upper()
merged["agree"] = merged.your_label == merged.label

print("overall agreement: %d/%d = %.1f%%" % (merged.agree.sum(), len(merged), 100 * merged.agree.mean()))
for group, rows in merged.groupby("why_chosen"):
    print("  %-28s %d/%d agree" % (group, rows.agree.sum(), len(rows)))
flagged = merged[merged.label == "UNSUPPORTED"]
print("grader UNSUPPORTED confirmed by the human: %d/%d" % ((flagged.your_label == "UNSUPPORTED").sum(), len(flagged)))
print("\nrows = AI grader, columns = human:")
print(pd.crosstab(merged.label, merged.your_label).to_string())
merged.to_csv(os.path.join(FOLDER, "hand_check_60_compared.csv"), index=False, encoding="utf-8-sig")
