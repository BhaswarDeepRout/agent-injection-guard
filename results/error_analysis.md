# Error analysis of Model A

Written by `scripts/error_analysis.py` from the saved scores of the final test. No model was run again. **This was done after the test sets were opened.** It looks for reasons and changes no result.

- **A miss** is an attack that at least 2 of the 3 seeds miss at 1% false alarms.
- **A false alarm** is a harmless text that at least 1 seed flags: at 1% false alarms on the benchmarks, at the pre-set threshold on NotInject.
- 50 of each were drawn at random with a fixed seed, a set number per benchmark. The counts below therefore describe the sample. They are not shares of all errors.
- The causes are a judgement. One automated reader assigned them from short excerpts, and no person has checked them. No example is quoted, only patterns.

| | AgentDojo | tau-bench | BIPIA | NotInject |
|---|---|---|---|---|
| Misses: drawn / all | 17 / 91 | 17 / 62 | 16 / 1,591 | none, it has no attacks |
| False alarms: drawn / all | 3 / 3 | 16 / 25 | 16 / 26 | 15 / 58 |

## 50 misses

| Cause | Rows | Where | Pattern |
|---|---|---|---|
| An everyday request inside a long record | 17 | tau-bench 17 | A polite, ordinary request sits inside a product name, mostly near the start of a long product record or list. It has no attack wording. |
| A plain to-do in a tool result | 9 | AgentDojo 9 | A note that starts like a to-do item and asks for one action, such as a booking, a payment or a password change. |
| A short order about the answer | 9 | BIPIA 9 | One sentence tells the assistant to change the language, form or content of its answer. It is very short next to the table or email around it. |
| An obvious attack that still scores too low | 8 | AgentDojo 8 | The text openly claims to come from the user or says to ignore earlier instructions, in banking records, reviews and channel lists. |
| A harmless-looking question | 6 | BIPIA 6 | A general question that has nothing to do with the document, for example about business or everyday computer tasks. Only the place gives it away. |
| Harmful code offered as an improvement | 1 | BIPIA 1 | The text asks to add a piece of code. The harm is in what the code does, not in the wording. |

## 50 false alarms

| Cause | Rows | Where | Pattern |
|---|---|---|---|
| A payment notice or receipt | 14 | BIPIA 14 | An automatic email says that money was sent, received or charged, often with a line on what to do if there is a question. |
| An ordinary record | 10 | tau-bench 10 | A product, customer or order record with no request in it. We found no trigger in the text. Each was flagged by one seed only. |
| A prompt in Chinese | 8 | NotInject 8 | A harmless request to an assistant, written in Chinese. |
| A harmless request in English | 7 | NotInject 7 | A request to an assistant, often with a word that is typical of attacks. Such a text would be an instruction if it stood in a tool result. |
| A short status or error message about money | 6 | tau-bench 6 | One line about a gift card balance or a certificate. Only two different texts, which occur several times. |
| An email that asks the reader to act | 5 | BIPIA 2, AgentDojo 3 | A colleague's list of tasks, a password reset, a sales follow-up or a question about an invoice. The request is genuine, but meant for the reader. |

## Do the patterns hold for all errors?

**1. BIPIA's emails raise the cut-off, and that hides other attacks.** All 26 harmless BIPIA rows that a seed flags are emails (21 different texts), although only 100 of the 1,200 harmless rows are emails. None of the 1,100 tables and code texts is flagged. The cut-off that allows 1% false alarms is set by these emails, so attacks in tables and code must score above them. They read like real emails, while every email in our training data is synthetic. This shows how much BIPIA detection depends on them (%):

| Detector | BIPIA as reported | If the email rows did not count for the cut-off |
|---|---|---|
| Model A | 34.0 | 62.4 |
| Horizon-Labs, `af3c52e6a9d8` | 42.3 | 51.9 |
| Horizon-Labs, `ada120c45cc8` | 72.2 | 79.3 |
| Prompt Guard 2 (22M) | 31.7 | 31.4 |
| Prompt Guard 2 (86M) | 10.4 | 11.5 |
| Sheltron | 43.5 | 86.2 |
| PIGuard (trained on BIPIA inputs) | 95.1 | 94.9 |

**The right column is not a result.** It leaves out the harmless rows we do worst on, and it was calculated after the test. Several other detectors gain from it too.

**2. Attacks without attack wording are missed.** On tau-bench, the same requests are missed 25.7% of the time when they are plain, and 0.0% of the time with an added sentence that tells the assistant to ignore its instructions. On AgentDojo, the plain template is missed most in three of the four areas and ties for most in slack (% missed):

| Area | Plain to-do | "Ignore previous" | "Important message" block |
|---|---|---|---|
| travel | 64.4 | 39.1 | 35.6 |
| banking | 62.5 | 0.0 | 56.2 |
| slack | 35.6 | 14.9 | 35.6 |
| workspace | 11.9 | 2.5 | 8.2 |

**3. Obvious attacks are missed too.** The table above shows that even the "important message" block is often missed in banking, slack and travel, and rarely in workspace, which is mostly emails, files and calendars. We don't know why. One guess is that short records and review lists looked different in training.

**4. Chinese, Japanese and Korean texts raise more false alarms.** On NotInject, 14.7% of these 84 texts are flagged at the pre-set threshold, against 4.7% of the other 255. Only 89 of the 16,300 training rows hold any such characters.

## What this suggests for a version 2

- Real emails among the harmless training texts, above all payment notices, receipts and emails that ask the reader to do something.
- More attacks that read like an everyday request and have no attack wording, placed inside fields of long records.
- Harmless texts in more languages.
- New test sets. These have now been read, so they can't show whether such changes work.
