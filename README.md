# When Should an AI Receptionist Not Answer? A Pilot Study

This is the preliminary pilot for my research proposal, *Knowing When Not to Answer: Detecting Unsupported Responses in Real-Time Voice Agents*.

## Question

Do LLM phone agents give answers that the business data does not support? Can an
answer-or-decline check prevent this, and what does it cost in speed?

The pilot is a first, small test of three research questions:

1. Under what conditions do AI voice agents generate responses unsupported by the available business data?
2. Can disagreement between repeated LLM responses reliably predict unsupported answers before they reach the caller?
3. Can lightweight verification reduce unsupported responses with acceptable latency and few needless refusals?

## Setup

- **Business:** one fictional dental clinic, Maple Leaf Family Dental ([`data/business_info.txt`](data/business_info.txt)).
- **Questions:** 30 caller questions ([`data/questions.csv`](data/questions.csv)): 17 answerable, 5 partly answerable and 8 not answerable from the business information.
- **Two conditions:**
  - **Baseline:** the agent answers directly.
  - **With check:** the agent writes a draft. A second call checks the draft against the business information and replaces any unsupported answer with a safe reply, such as offering to take a message.
- **Repeats:** each question was asked 5 times in each condition, giving 300 responses.
- **Models:** the agent and the checker were Claude Haiku (`claude-haiku-5-5`).
- **Grading:** a separate model, Claude Sonnet (`claude-sonnet-5-5`), labelled every final answer as CORRECT, UNSUPPORTED, WRONG or DECLINED.
- **Format:** text only, not phone audio.

## Results (v2 run, AI grader labels)

| Measure | Baseline | With check |
|---|---|---|
| Flagged unsupported answers | 11.3% (17/150) | 0% (0/150) |
| Unnecessary refusals of answerable questions | 0% (0/85) | 5.9% (5/85) |
| Average latency | 0.80 s | 2.58 s (about 3.2×) |
| 90th-percentile latency | 1.03 s | 3.85 s |

- On partly answerable questions, 20% of baseline answers (5/25) were flagged unsupported.
- Questions whose five answers disagreed more had more flagged errors: 17.3% compared with 5.3% (baseline; the 15 less consistent questions compared with the 15 more consistent ones, measured by text similarity between the answers).
- Most baseline flags came from Aethely's own instructions, which the grader could not see:
  - 8 of the 17 stated today's date;
  - 8 promised that the team would call back or confirm;
  - 1 was a guess: "Blue Cross is likely covered" (q18).
  So the measured error rate depended heavily on what counted as "supported".
- All 5 unnecessary refusals came from one question, q15 ("Are you open on Canada Day?"). The draft answers were right, but the checker replaced them because "Canada Day is a statutory holiday" is not written in the business information.

**Hand check.** I labelled 60 of the 300 answers myself, without seeing the grader's labels. The 60 were:
- all 17 flagged answers;
- the 5 unnecessary refusals;
- 38 random answers.

I agreed with the grader on 44/60 (73.3%): on 37 of the 38 random answers, but on only 2 of the 17 flagged ones.
- For the other 15 flagged answers, I judged that the answer followed the agent's own instructions (stating today's date, promising a callback), which the grader could not see.
- The 2 clear cases were the Blue Cross guess and an answer that added emergency-room advice not in the business information.

The blind sheet, my labels, the grader's labels and the two scripts are in [`results/v2/hand_check/`](results/v2/hand_check/).

Full numbers are in [`results/v2/summary.txt`](results/v2/summary.txt), and every answer is in [`results/v2/answers.csv`](results/v2/answers.csv). Charts are in [`results/v2/charts/`](results/v2/charts/).

**Earlier run (v1):** [`results/v1/`](results/v1/) holds an earlier run with different settings, kept for transparency:
- the agent's reply limit was 300 tokens;
- the checker was the same Sonnet model as the grader;
- 10 answers were empty or cut off;
- the answers were graded a second time with a higher token limit. The first grading is in `answers_first_grading.csv` and `summary_first_grading.txt`.

## Limitations

- The results are preliminary: one fictional business, one model family and a small sample (30 questions).
- The main labels come from a grader model. Only 60 of the 300 answers were labelled by a person (me), and only one person labelled them, so there is no second human rater. (`results/v2/human_check.csv` is an earlier, unused random sample made by the script.)
- The grader saw only the business information, not the agent's instructions. So answers that followed those instructions (stating today's date, promising a callback) were flagged as unsupported. The error rate depends on this definition.
- 0/150 with the check does not prove that errors are eliminated. It only means none were flagged in this sample.
- **Agent prompt:** the v2 results were produced with Aethely's own receptionist prompt, which is private and not included here. This repository ships a short generic prompt ([`data/system_prompt.txt`](data/system_prompt.txt)), so a re-run will not reproduce the exact numbers above.

## How to run

```
pip install -r requirements.txt
```

Set your API key as an environment variable. Never write it in a file.

- Mac/Linux: `export ANTHROPIC_API_KEY="your-key"`
- Windows: `setx ANTHROPIC_API_KEY "your-key"`, then open a new terminal.

```
# Free test with fake answers (no API calls):
python run_pilot.py --dry-run --samples 2

# Settings used for the v2 run:
python run_pilot.py --samples 5 --model claude-haiku-5-5 --checker-model claude-haiku-5-5 --grader-model claude-sonnet-5-5 --out results/new_run
```

Without `--out`, results are saved in `results/latest/`, so the published `results/v1` and `results/v2` are never overwritten. Other options: `--questions`, `--business`, `--prompt`, `--baseline-only` and `--seed`. Run `python run_pilot.py --help` to see them all. A plain-English guide to the code is in [`CODE_WALKTHROUGH.md`](CODE_WALKTHROUGH.md).

## My role and AI assistance

- **My work:**
  - I chose the research question, from problems I saw while building Aethely's AI receptionist.
  - I decided the design: two conditions, 5 repeats, and a separate grader model.
  - I chose the models and ran the experiments.
  - I decided how to handle problems: using my own prompt, fixing the SDK error, and re-grading v1.
  - I reviewed the results and labelled 60 answers by hand.
- **AI assistance:**
  - The test kit (script, example clinic, first question list) was drafted with an AI assistant.
  - The main labels come from an AI grader.
  - An AI assistant helped tidy the code and write this README.

## Author

Shyam Kabariya, Edmonton, AB · shyamkabariya@outlook.com · [aethely.com](https://aethely.com)

Licensed under the MIT License.
