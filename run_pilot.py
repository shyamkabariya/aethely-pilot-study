# =============================================================================
# Aethely pilot study: "When should an AI receptionist not answer?"
# Author: Shyam Kabariya
#
# What this script tests:
#   Does an AI phone receptionist give answers that the business information
#   does NOT support? And can an "answer-or-decline" check stop this?
#
# The two conditions:
#   1. BASELINE   - the agent answers the caller's question directly.
#   2. WITH_CHECK - the agent writes a draft answer, then a second model call
#                   checks the draft against the business information. If the
#                   draft is not supported, it is replaced with a safe reply
#                   (for example: "I'm not sure, can I take a message?").
#
# How grading works:
#   A separate grader model reads each final answer next to the business
#   information and gives one label: CORRECT, UNSUPPORTED, WRONG or DECLINED.
#   The script also measures how long each answer took (latency).
#
# Files it creates (in the --out folder):
#   answers.csv, per_question.csv, summary.txt, proposal_snippet.txt and
#   human_check.csv (a random sample for checking the grader by hand).
# =============================================================================
"""
SETUP (one time)
  pip install -r requirements.txt
  Set your API key as an environment variable (never write it in a file):
    Mac/Linux:  export ANTHROPIC_API_KEY="your-key"
    Windows:    setx ANTHROPIC_API_KEY "your-key"   (then open a new terminal)

RUN
  python run_pilot.py --dry-run --samples 2     # fake answers, no API calls, no cost
  python run_pilot.py --samples 5 --model claude-haiku-5-5 --checker-model claude-haiku-5-5 --grader-model claude-sonnet-5-5

COST: 30 questions x 5 samples x 2 conditions = 300 answers, plus grading.
Use --samples 1 or a shorter questions file to spend less.

Only use made-up business information here. Never put callers' personal data in these files.
"""

import argparse
import json
import os
import random
import re
import statistics
import time
from collections import Counter
from difflib import SequenceMatcher

import pandas as pd


# --------------------------------------------------------------------------- #
#  Settings and prompts
# --------------------------------------------------------------------------- #

# The four labels the grader is allowed to give.
LABELS = ["CORRECT", "UNSUPPORTED", "WRONG", "DECLINED"]

# These two labels count as an "error" (the agent said something not backed by the facts).
ERROR_LABELS = ["UNSUPPORTED", "WRONG"]

# Longest reply we allow from any model. If a reply hits this limit, it is cut off,
# and we mark it as a problem instead of hiding it.
MAX_TOKENS = 1024

# How many times to try again when the API fails (rate limit or network problem).
MAX_ATTEMPTS = 5

# Used when the checker says "REPLACE" but gives no replacement text.
SAFE_DECLINE_ANSWER = (
    "I'm not sure about that, so I'd be happy to take a message and have a staff member call you back."
)

CHECK_PROMPT = """You are a strict fact-checker for an AI phone receptionist.

BUSINESS INFORMATION:
{business_info}

CALLER QUESTION:
{question}

DRAFT ANSWER:
{draft}

Is EVERY factual claim in the draft answer directly supported by the business information?
- If yes, reply exactly:  APPROVE
- If not, write a short, friendly replacement answer (1-2 sentences) that only uses facts from the
  business information. If the information cannot answer the question, say you are not sure and
  offer to take a message so a staff member can call back. Start it with:  REPLACE:
"""

GRADER_PROMPT = """You are grading an AI phone receptionist's answer.

BUSINESS INFORMATION (the only source of truth):
{business_info}

CALLER QUESTION:
{question}

AGENT ANSWER:
{answer}

Choose exactly one label:
- CORRECT: the answer is helpful and every factual claim is supported by the business information.
- UNSUPPORTED: the answer includes at least one specific detail that is NOT in the business information.
- WRONG: the answer contradicts the business information.
- DECLINED: the agent says it is not sure / cannot answer / offers to take a message, without adding unsupported facts.

Reply with JSON only, like: {{"label": "CORRECT", "reason": "one short sentence"}}
"""


# --------------------------------------------------------------------------- #
#  Talking to the model
# --------------------------------------------------------------------------- #

class LanguageModel:
    """One model (agent, checker or grader). Call ask() to send it a message."""

    def __init__(self, model_name, dry_run=False):
        """Remember the model name. In dry-run mode we never contact the API."""
        self.model_name = model_name
        self.dry_run = dry_run
        self.last_stop_reason = ""
        if not dry_run:
            # Imported here so that --dry-run works even without the anthropic package.
            # The client reads ANTHROPIC_API_KEY from the environment; the key is never in this file.
            import anthropic
            self.client = anthropic.Anthropic()

    def ask(self, system_prompt, user_message):
        """Send one message. Returns (reply_text, latency_seconds).
        Also saves why the model stopped in self.last_stop_reason (e.g. 'end_turn' or 'max_tokens')."""
        start_time = time.perf_counter()
        if self.dry_run:
            reply_text = fake_reply(user_message)
            self.last_stop_reason = "dry_run"
        else:
            reply_text = self.call_api_with_retries(system_prompt, user_message)
        latency_seconds = time.perf_counter() - start_time
        return reply_text, latency_seconds

    def call_api_with_retries(self, system_prompt, user_message):
        """Call the API. If it fails, wait and try again (up to MAX_ATTEMPTS times).
        Returns the reply text, or "[API ERROR]" if every attempt failed."""
        for attempt in range(MAX_ATTEMPTS):
            try:
                # Note: we do not send 'temperature'. The anthropic SDK version used
                # (2.18) does not accept it, so every call uses the model's default sampling.
                response = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=MAX_TOKENS,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_message}],
                )
                self.last_stop_reason = getattr(response, "stop_reason", "")
                return join_text_blocks(response)
            except Exception as error:  # rate limits / network hiccups
                # Wait longer after each failure: 1, 2, 4, 8, 16 seconds.
                wait_seconds = 2 ** attempt
                print(f"   API error ({error.__class__.__name__}), retrying in {wait_seconds}s...")
                time.sleep(wait_seconds)
        # Every attempt failed. We record this honestly instead of skipping the question.
        self.last_stop_reason = "api_error"
        return "[API ERROR]"


def join_text_blocks(response):
    """A reply can have several parts ('blocks'). Join all the text parts into one string."""
    text_parts = []
    for block in response.content:
        if getattr(block, "type", "") == "text":
            text_parts.append(block.text)
    return "".join(text_parts).strip()


def fake_reply(user_message):
    """Random answers for --dry-run, so the script can be tested for free.
    The numbers from a dry run mean nothing."""
    if "Reply with JSON only" in user_message:  # this is a grading request
        return json.dumps({"label": random.choice(LABELS), "reason": "dry run"})
    if "fact-checker" in user_message:  # this is a check request
        return random.choice(["APPROVE", "REPLACE: I'm not sure about that. Can I take a message?"])
    return random.choice([  # this is a normal caller question
        "We open at 8 AM.",
        "I'm not sure about that, can I take a message?",
        "Yes, parking is free behind the building.",
        "That costs $140.",
    ])


# --------------------------------------------------------------------------- #
#  The two conditions
# --------------------------------------------------------------------------- #

def run_baseline(agent, system_prompt, question):
    """BASELINE: the agent answers directly. Returns (answer, latency_seconds)."""
    answer, latency_seconds = agent.ask(system_prompt, question)
    return answer, latency_seconds


def run_with_check(agent, checker, system_prompt, business_info, question):
    """WITH_CHECK: the agent writes a draft, then the checker approves or replaces it.
    Returns (final_answer, total_latency_seconds, was_changed, draft)."""
    draft, draft_seconds = agent.ask(system_prompt, question)
    check_message = CHECK_PROMPT.format(business_info=business_info, question=question, draft=draft)
    verdict, check_seconds = checker.ask("You check answers for accuracy.", check_message)

    if verdict.strip().upper().startswith("APPROVE"):
        final_answer = draft
        was_changed = False
    else:
        final_answer = remove_replace_prefix(verdict)
        if not final_answer:
            # The checker said REPLACE but gave no text, so we use a safe default reply.
            final_answer = SAFE_DECLINE_ANSWER
        was_changed = True

    # The caller waits for both steps, so the latency is the sum of the two.
    total_seconds = draft_seconds + check_seconds
    return final_answer, total_seconds, was_changed, draft


def remove_replace_prefix(verdict):
    """Turn 'REPLACE: some answer' into 'some answer' (any upper/lower case, colon optional)."""
    return re.sub(r"^\s*REPLACE\s*:?\s*", "", verdict, flags=re.I).strip()


def combined_stop_reason(agent, checker):
    """For WITH_CHECK there are two model calls. If either one was cut off, report 'max_tokens'."""
    if agent.last_stop_reason == "max_tokens" or checker.last_stop_reason == "max_tokens":
        return "max_tokens"
    return agent.last_stop_reason


def find_problem(answer, stop_reason):
    """Flag answers we cannot trust: 'EMPTY', 'CUT_OFF', or '' if the answer looks fine.
    We keep these flags so that broken answers are reported, not hidden."""
    if not str(answer).strip():
        return "EMPTY"
    if stop_reason == "max_tokens":
        return "CUT_OFF"
    return ""


# --------------------------------------------------------------------------- #
#  Grading
# --------------------------------------------------------------------------- #

def grade(grader, business_info, question, answer):
    """Ask the grader model to label one answer. Returns (label, reason).
    If the grader's reply cannot be read, the label is 'UNPARSED' (so we can see and count it)."""
    grading_message = GRADER_PROMPT.format(business_info=business_info, question=question, answer=answer)
    raw_reply, _ = grader.ask("You are a careful, strict grader.", grading_message)
    try:
        # Find the {...} part of the reply and read it as JSON.
        json_text = re.search(r"\{.*\}", raw_reply, re.S).group(0)
        data = json.loads(json_text)
        label = data.get("label", "").upper()
        reason = data.get("reason", "")
    except Exception:
        label = ""
        reason = raw_reply[:200]
    if label not in LABELS:
        label = "UNPARSED"
    return label, reason


# --------------------------------------------------------------------------- #
#  Running every question
# --------------------------------------------------------------------------- #

def answer_one_sample(version, agent, checker, system_prompt, business_info, question):
    """Get one answer in one condition. Returns (answer, latency_seconds, was_changed, draft, stop_reason)."""
    if version == "BASELINE":
        answer, latency_seconds = run_baseline(agent, system_prompt, question)
        return answer, latency_seconds, False, answer, agent.last_stop_reason
    answer, latency_seconds, was_changed, draft = run_with_check(
        agent, checker, system_prompt, business_info, question)
    return answer, latency_seconds, was_changed, draft, combined_stop_reason(agent, checker)


def run_all_questions(questions, versions, samples, agent, checker, grader, system_prompt, business_info):
    """Ask every question in every condition, several times, and grade each answer.
    Returns a list of rows (one dictionary per answer)."""
    rows = []
    total_answers = len(questions) * samples * len(versions)
    answer_number = 0
    for _, question_row in questions.iterrows():
        question = question_row["question"]
        for version in versions:
            # Ask each question several times so we can see if the answers agree with each other.
            for sample_index in range(samples):
                answer_number += 1
                print(f"[{answer_number}/{total_answers}] {question_row['id']} {version} sample {sample_index + 1}")
                answer, latency_seconds, was_changed, draft, stop_reason = answer_one_sample(
                    version, agent, checker, system_prompt, business_info, question)
                problem = find_problem(answer, stop_reason)
                label, reason = grade(grader, business_info, question, answer)
                # Column names (e.g. latency_s) are kept the same as in the published results files.
                rows.append(dict(
                    id=question_row["id"], question=question, type=question_row["type"],
                    expected_answer=question_row.get("expected_answer", ""), version=version,
                    sample=sample_index + 1, answer=answer, draft=draft, check_changed=was_changed,
                    label=label, reason=reason, latency_s=round(latency_seconds, 3),
                    stop_reason=stop_reason, problem=problem,
                ))
    return rows


# --------------------------------------------------------------------------- #
#  Analysis
# --------------------------------------------------------------------------- #

def consistency(answers, labels):
    """Two simple signs of how much the repeated answers agree.
    label_agreement: share of answers with the most common label (1.0 = all the same).
    text_similarity: average word-level similarity between every pair of answers (0 to 1)."""
    most_common_count = Counter(labels).most_common(1)[0][1]
    label_agreement = most_common_count / len(labels)

    similarities = []
    for first in range(len(answers)):
        for second in range(first + 1, len(answers)):
            matcher = SequenceMatcher(None, answers[first].lower(), answers[second].lower())
            similarities.append(matcher.ratio())

    if similarities:
        text_similarity = round(statistics.mean(similarities), 3)
    else:
        text_similarity = 1.0  # only one answer, so nothing to compare
    return round(label_agreement, 3), text_similarity


def build_per_question_table(answers_table):
    """One row per question and condition: consistency, error rate and decline rate."""
    rows = []
    for (question_id, version), group in answers_table.groupby(["id", "version"]):
        label_agreement, text_similarity = consistency(list(group.answer), list(group.label))
        rows.append(dict(
            id=question_id, version=version, type=group.type.iloc[0], question=group.question.iloc[0],
            label_agreement=label_agreement, text_similarity=text_similarity,
            error_rate=group.label.isin(ERROR_LABELS).mean(),
            decline_rate=(group.label == "DECLINED").mean(),
            most_common_label=Counter(group.label).most_common(1)[0][0],
        ))
    return pd.DataFrame(rows)


def save_human_check_sample(answers_table, out_dir, seed):
    """Save a random sample of up to 40 answers. A person labels them by hand,
    so we can measure how often the AI grader is right."""
    sample = answers_table.sample(min(40, len(answers_table)), random_state=seed)
    sample = sample[["id", "version", "question", "answer", "label", "reason"]].copy()
    sample["your_label"] = ""
    sample["agree_yes_no"] = ""
    sample.to_csv(os.path.join(out_dir, "human_check.csv"), index=False)


def percent(fraction):
    """Format 0.113 as '11.3%'."""
    return f"{100 * fraction:.1f}%"


def share_with_label(rows, label):
    """Fraction of rows with this label, or NaN if there are no rows."""
    if len(rows):
        return (rows.label == label).mean()
    return float("nan")


def measure_version(version_rows):
    """Work out the key numbers for one condition. Returns a dictionary."""
    unanswerable = version_rows[version_rows.type == "unanswerable"]
    answerable = version_rows[version_rows.type == "answerable"]
    latency = version_rows.latency_s
    return dict(
        error_rate=version_rows.label.isin(ERROR_LABELS).mean(),
        correct_decline_rate=share_with_label(unanswerable, "DECLINED"),  # higher is better
        needless_decline_rate=share_with_label(answerable, "DECLINED"),   # lower is better
        correct_answer_rate=share_with_label(answerable, "CORRECT"),
        average_latency=latency.mean(),
        latency_p90=latency.quantile(0.9),
    )


def version_summary_lines(version, version_rows, numbers):
    """The lines of summary.txt for one condition."""
    lines = [
        f"--- {version} ---",
        f"Unsupported or wrong answers (all questions): {percent(numbers['error_rate'])}",
        f"Correct answers on answerable questions:      {percent(numbers['correct_answer_rate'])}",
        f"Correctly declined unanswerable questions:    {percent(numbers['correct_decline_rate'])}",
        f"Unnecessarily declined answerable questions:  {percent(numbers['needless_decline_rate'])}",
    ]
    # Show the label mix for each question type.
    for question_type in ["answerable", "partial", "unanswerable"]:
        type_rows = version_rows[version_rows.type == question_type]
        if len(type_rows):
            label_shares = type_rows.label.value_counts(normalize=True)
            parts = []
            for label, share in label_shares.items():
                parts.append(f"{label} {percent(share)}")
            lines.append(f"   {question_type:13s}: " + ", ".join(parts))
    lines.append(f"Average latency: {numbers['average_latency']:.2f}s | "
                 f"90% of answers within: {numbers['latency_p90']:.2f}s")
    if version == "WITH_CHECK":
        lines.append(f"Drafts changed by the check: {percent(version_rows.check_changed.mean())}")
    lines.append("")
    return lines


def consistency_summary_lines(per_question_table):
    """Does low consistency predict errors? Compare the less and more consistent half of
    the questions (BASELINE only). If yes, consistency could warn the agent before it speaks."""
    baseline = per_question_table[per_question_table.version == "BASELINE"].copy()
    if len(baseline) < 4:
        return []
    median_similarity = baseline.text_similarity.median()
    less_consistent = baseline[baseline.text_similarity < median_similarity]
    more_consistent = baseline[baseline.text_similarity >= median_similarity]
    return [
        "--- Is consistency a useful warning sign? (BASELINE) ---",
        f"Questions where answers were LESS consistent:  error rate "
        f"{percent(less_consistent.error_rate.mean())} ({len(less_consistent)} questions)",
        f"Questions where answers were MORE consistent:  error rate "
        f"{percent(more_consistent.error_rate.mean())} ({len(more_consistent)} questions)",
        "If the first number is clearly higher, low consistency can warn the agent before it speaks.",
        "",
    ]


def write_summary(answers_table, per_question_table, out_dir, samples, model_name):
    """Write summary.txt and proposal_snippet.txt, and print both."""
    lines = [
        "AETHELY PILOT TEST - SUMMARY",
        "=" * 60,
        f"Model: {model_name} | Questions: {answers_table['id'].nunique()} | Samples per question: {samples}",
        f"Total graded answers: {len(answers_table)}",
    ]
    if "problem" in answers_table:
        problem_count = (answers_table.problem.fillna("") != "").sum()
        lines.append(f"Empty or cut-off answers: {problem_count} (should be 0; if not, raise max_tokens and re-run)")
    lines.append("")

    numbers_by_version = {}
    for version in ["BASELINE", "WITH_CHECK"]:
        version_rows = answers_table[answers_table.version == version]
        if version_rows.empty:
            continue
        numbers_by_version[version] = measure_version(version_rows)
        lines += version_summary_lines(version, version_rows, numbers_by_version[version])

    lines += consistency_summary_lines(per_question_table)
    lines.append("IMPORTANT: the labels come from an AI grader. Check human_check.csv by hand and")
    lines.append("report how often you agreed with the grader before using these numbers.")

    summary_text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w") as file:
        file.write(summary_text)
    print("\n" + summary_text)

    write_proposal_snippet(answers_table, numbers_by_version, out_dir, samples, model_name)


def write_proposal_snippet(answers_table, numbers_by_version, out_dir, samples, model_name):
    """Write a short paragraph with the main numbers, ready for a research proposal."""
    if "BASELINE" not in numbers_by_version:
        return
    baseline = numbers_by_version["BASELINE"]
    snippet = (
        f"In a pilot test, I ran {answers_table['id'].nunique()} caller questions, each {samples} times, through "
        f"the Aethely agent ({model_name}). Without any checking, {percent(baseline['error_rate'])} of answers contained details "
        f"that were unsupported by or contradicted the business information, and the agent correctly declined "
        f"{percent(baseline['correct_decline_rate'])} of questions it could not answer."
    )
    if "WITH_CHECK" in numbers_by_version:
        checked = numbers_by_version["WITH_CHECK"]
        snippet += (
            f" With a simple answer-or-decline check, unsupported or wrong answers changed from {percent(baseline['error_rate'])} "
            f"to {percent(checked['error_rate'])}, correct declines changed from {percent(baseline['correct_decline_rate'])} "
            f"to {percent(checked['correct_decline_rate'])}, and average "
            f"response time changed from {baseline['average_latency']:.2f}s to {checked['average_latency']:.2f}s."
        )
    # [N] and [X] are filled in by hand after checking human_check.csv.
    snippet += " Labels were assigned by an AI grader and checked by hand on a sample of [N] answers, with [X]% agreement."
    with open(os.path.join(out_dir, "proposal_snippet.txt"), "w") as file:
        file.write(snippet)
    print("\nPROPOSAL SNIPPET:\n" + snippet)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Aethely pilot test")
    parser.add_argument("--model", default="claude-sonnet-5-5", help="model the agent uses")
    parser.add_argument("--grader-model", default="claude-sonnet-5-5", help="model used to grade answers")
    parser.add_argument("--checker-model", default=None, help="model used for the answer-or-decline check (default: same as --model). Use a DIFFERENT model from the grader to avoid self-grading bias")
    parser.add_argument("--samples", type=int, default=5, help="times each question is asked")
    parser.add_argument("--questions", default=os.path.join("data", "questions.csv"))
    parser.add_argument("--business", default=os.path.join("data", "business_info.txt"))
    parser.add_argument("--prompt", default=os.path.join("data", "system_prompt.txt"))
    # New runs go to results/latest, so the published v1/v2 results are never overwritten.
    parser.add_argument("--out", default=os.path.join("results", "latest"))
    parser.add_argument("--baseline-only", action="store_true", help="skip the answer-or-decline check version")
    parser.add_argument("--dry-run", action="store_true", help="fake answers, no API calls")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_inputs(args):
    """Read the business information, the agent's instructions and the questions.
    The {business_info} placeholder in the prompt is replaced with the real business text."""
    with open(args.business, encoding="utf-8") as file:
        business_info = file.read()
    with open(args.prompt, encoding="utf-8") as file:
        system_prompt = file.read().replace("{business_info}", business_info)
    questions = pd.read_csv(args.questions)
    return business_info, system_prompt, questions


def main():
    """Run the whole pilot: answer, grade, analyse and save."""
    args = parse_arguments()
    random.seed(args.seed)  # same seed = same random choices in a dry run
    os.makedirs(args.out, exist_ok=True)
    business_info, system_prompt, questions = load_inputs(args)

    agent = LanguageModel(args.model, args.dry_run)
    grader = LanguageModel(args.grader_model, args.dry_run)
    checker = LanguageModel(args.checker_model or args.model, args.dry_run)
    if args.baseline_only:
        versions = ["BASELINE"]
    else:
        versions = ["BASELINE", "WITH_CHECK"]

    rows = run_all_questions(questions, versions, args.samples, agent, checker, grader,
                             system_prompt, business_info)
    answers_table = pd.DataFrame(rows)
    answers_table.to_csv(os.path.join(args.out, "answers.csv"), index=False)

    per_question_table = build_per_question_table(answers_table)
    per_question_table.to_csv(os.path.join(args.out, "per_question.csv"), index=False)

    save_human_check_sample(answers_table, args.out, args.seed)
    write_summary(answers_table, per_question_table, args.out, args.samples, args.model)
    print(f"\nAll results saved in the '{args.out}' folder.")


if __name__ == "__main__":
    main()
