# Code walkthrough: `run_pilot.py`

This is a simple guide to how the script works, so you can explain it step by step.

## The order the script runs in

1. **Read the options.** `parse_arguments()` reads the command line: which models to use, how many times to ask each question, and where to save the results.
2. **Load the inputs.** `load_inputs()` reads three files:
   - the business information;
   - the agent's instructions (the system prompt), with the business information put inside them;
   - the 30 questions.
3. **Create the three models.** The **agent** answers callers. The **checker** checks the agent's drafts. The **grader** labels the final answers. Each one is a `LanguageModel`.
4. **Ask every question.** `run_all_questions()` goes through each question, each condition (BASELINE and WITH_CHECK) and each repeat (5 by default).
5. **Get one answer.** `answer_one_sample()` runs one of the two conditions:
   - BASELINE: one call to the agent.
   - WITH_CHECK: the agent writes a draft, then the checker approves it or replaces it.
6. **Flag broken answers.** `find_problem()` marks an answer as EMPTY or CUT_OFF, so broken answers are counted instead of hidden.
7. **Grade the answer.** `grade()` asks the grader for one label: CORRECT, UNSUPPORTED, WRONG or DECLINED.
8. **Save every answer** to `answers.csv` (one row per answer, with its label and latency).
9. **Analyse.** `build_per_question_table()` measures how much the repeated answers agree for each question and saves `per_question.csv`. `save_human_check_sample()` saves 40 random answers for checking by hand.
10. **Summarise.** `write_summary()` works out the key numbers and writes `summary.txt` and `proposal_snippet.txt`.

## What each function does

| Function | What it does |
|---|---|
| `LanguageModel.__init__` | Stores the model name and creates the API client (it skips the client in dry-run mode). |
| `LanguageModel.ask` | Sends one message, returns the reply and how many seconds it took. |
| `LanguageModel.call_api_with_retries` | Calls the API and tries again (up to 5 times, waiting longer each time) if it fails. |
| `join_text_blocks` | Joins the text parts of a model reply into one string. |
| `fake_reply` | Gives random answers for `--dry-run`, so the script can be tested for free. |
| `run_baseline` | Condition 1: the agent answers directly. |
| `run_with_check` | Condition 2: the agent writes a draft, then the checker approves or replaces it. |
| `remove_replace_prefix` | Removes the word "REPLACE:" from the start of the checker's new answer. |
| `combined_stop_reason` | In condition 2, reports "max_tokens" if either call was cut off. |
| `find_problem` | Marks an answer as EMPTY, CUT_OFF, or fine. |
| `grade` | Asks the grader for a label and a reason; uses "UNPARSED" if the reply can't be read. |
| `answer_one_sample` | Gets one answer in one condition. |
| `run_all_questions` | Loops over all questions, conditions and repeats, and grades each answer. |
| `consistency` | Measures how much the repeated answers agree (same label, and similar words). |
| `build_per_question_table` | Makes one row per question and condition: consistency, error rate, decline rate. |
| `save_human_check_sample` | Saves 40 random answers for checking the grader by hand. |
| `percent` | Turns 0.113 into "11.3%". |
| `share_with_label` | The fraction of answers with a given label. |
| `measure_version` | Works out the key numbers for one condition. |
| `version_summary_lines` | Writes the summary lines for one condition. |
| `consistency_summary_lines` | Compares error rates for the less and more consistent halves of the questions. |
| `write_summary` | Writes and prints `summary.txt`. |
| `write_proposal_snippet` | Writes a short paragraph with the main numbers. |
| `parse_arguments` | Reads the command-line options. |
| `load_inputs` | Reads the business information, the prompt and the questions. |
| `main` | Runs everything in order. |

## Questions a professor might ask

**1. Why do you ask each question 5 times?**
A language model can give a different answer to the same question each time. Asking 5 times shows how often each answer type happens. It also lets me measure consistency. In the baseline, questions with less consistent answers had more flagged errors: 17.3% compared with 5.3%.

**2. Why is the grader a different model from the agent and the checker?**
If the same model checks and grades, it may agree with itself, which is self-grading bias. In the v2 run, Haiku answered and checked, and Sonnet graded. The grader is still an AI, so I checked 60 of its labels by hand (see question 3).

**3. How do you know the grader is right?**
I labelled 60 answers myself without seeing the grader's labels, and compared. I agreed on 44 of 60 (73.3%). On random answers I agreed 37 of 38 times, but on the 17 flagged answers only 2 times. Only one person (me) labelled them, so this is still a limitation.

Why did we disagree on the flagged answers? Most of them followed Aethely's own instructions, which the grader could not see:
- 8 stated today's date;
- 8 promised that the team would call back.

In my labels, only 2 of the 17 were really unsupported:
- the "Blue Cross is likely covered" guess;
- emergency-room advice that is not in the business information.

So the error rate depends on what counts as "supported".

**4. Why is the check version about 3 times slower?**
It makes two model calls in a row: first the draft, then the check. The caller waits for both, so the latency is the sum of the two calls (0.80 s average without the check, 2.58 s with it). Making the check faster, or running it only when it is needed, is an open question.

**5. Does 0 flagged answers with the check mean the problem is solved?**
No. It means 0 out of 150 answers were flagged in this small test with one fictional clinic. The check also refused an answerable question 5 times (q15, Canada Day): it treated common knowledge as unsupported. So the check has a cost. A bigger study would need more businesses, more questions, other models and more human labels.
