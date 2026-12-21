# Predicting hard drive failures from public data: what matters besides the model

**English** | [繁體中文](article.zh-TW.md)

Hard drives keep track of their own health: how many bad sectors they have swapped out, how many read errors they could not fix, how hot they run. These counters are called SMART. Backblaze, a cloud storage company, publishes the SMART values of every drive in its data centers every day, along with which drives failed. People often use this data to practice predicting drive failures.

There are many projects built on it, and most stop at "model A has a higher AUC than model B". I wanted to know something else. Would it hold up in a real data center? And once it flags a drive, what should happen next?

I used six quarters of data, from January 2025 to June 2026: 370,000 drives and 6,861 failures. The model was trained on 2025 and tested on the first half of 2026, on drives it had never seen. These are the things that turned out to matter most.

## 1. Decide how many false alarms you can live with

Drive failures are rare. About 1.4% of drives fail in a year, which is roughly 1 in 1,000 per month. Accuracy is useless here: guessing "fine" for every drive scores 99.9%.

What operators care about is that every warning means someone has to look, and maybe replace a drive. Too many warnings and people stop looking. So I set a limit first: at most about 2 false alarms per 1,000 healthy drives per month. Every method is compared under that limit.

| Approach | Failures caught | False alarms per 1,000 drives per month |
|---|---|---|
| Backblaze's own rule (any of 5 key counters above zero) | 77% | 78 |
| Same 5 counters, weighted score, held to the limit | 18% | 1.6 |
| Logistic regression | 39% | 1.6 |
| LightGBM | 50% | 1.4 |

Backblaze's rule catches the most, but it flags 8% of all drives, 40 times the limit. Most of those drives have a few bad sectors and keep working for months.

LightGBM catches half of the failures within the limit, on average 19 days ahead. A bootstrap puts that share between roughly 46% and 55%.

Looking 30 days ahead instead of 7 barely changes how many failures are caught (47% vs 50%), but the warning comes 19 days early instead of 6. Most failures that can be caught at all show signs a month in advance.

## 2. Models age, but it is the threshold that ages

I froze a model for three quarters without retraining. Its ability to rank drives by risk hardly changed, but the alarm threshold slowly drifted. Every quarter it raised 26% to 38% more false alarms than allowed.

Retraining every quarter on all past data brought it back within the limit. Retraining only on the last two quarters did worse: failures are rare, so more data beats fresher data.

In practice, keep an eye on the actual false-alarm rate after going live. It tells you the model needs retraining before any accuracy metric does.

## 3. A different brand breaks it

A model trained only on WDC/HGST drives raised 424 false alarms per 1,000 Seagate drives per month. The same SMART number means different things, on different scales, for different brands. Training on all brands together worked better than one model per brand.

WDC/HGST had a puzzle of its own. Most of its failures did show warning signs, yet the model caught only 35%. I tried adding counters only WDC/HGST reports, such as helium level and reallocation events, and I tried giving each brand its own false-alarm limit. Both helped a little, but not beyond the noise.

The numbers explained it. When a Seagate drive is about to fail, its bad-sector count rises by several hundred in a month, while a healthy one rises by about 30, a 20× difference. A failing WDC/HGST drive rises by about 5, and a healthy one by about 2, only a 2.5× difference. The signal exists, but it is too small to separate from normal variation. That is a limit of SMART, not something a model can fix.

## 4. Are the labels chasing their own tail?

This question bothered me the most. Backblaze's "failures" include drives it replaced early because it thought they were about to fail. If it decides that by looking at those same 5 counters, the model might be learning how Backblaze decides to swap drives, not when drives actually fail.

Removing those 5 counters cuts the model's catch rate in half, from 50% to 25%. That only shows they matter. It does not say why.

So I looked at timing. If Backblaze swapped drives as soon as a counter went above zero, many "failures" would land a few days after the counter first rose. Only 3% do. Most drives kept running for over a month with non-zero counters, and 42% already had them when the data started. That rules out a simple "replace when the counter is above zero" loop.

It does not rule out "replace when the counter keeps rising", which is exactly what the model learns. Only Backblaze publishing why each drive was pulled could settle that. The README says this much and no more.

Separately, about 21% of failures showed no change in any error counter in the 30 days before the drive died. SMART cannot see those, and the model catches only 7–10% of them.

## 5. What to do after the prediction

A prediction is only the first step. The real decision is whether to replace the drive now, keep an eye on it, or leave it alone.

I used a simple cost model. An unexpected failure costs 5 times as much as replacing a drive early. Watching a drive costs little, and if it does fail, the loss is cut in half because a spare is ready. With these numbers: leave it if the predicted risk is below 2%, watch it between 2% and 38%, replace it above 38%.

Under these costs, following this rule lowers the total cost by 24% compared with doing nothing. Following Backblaze's rule costs about 4 times as much as doing nothing over the four monthly checks I tested. Nearly all of that is the first month, when it replaces about 8% of the fleet at once. If a failure costs anywhere from 3 to 20 times a replacement, the model still saves money and Backblaze's rule still costs more than doing nothing, though at 20 times the gap is small (1.3 times).

The decision flow reuses judge-core from an earlier project of mine. Cheap checks go first, unclear cases go to an LLM, and anything the LLM is unsure about goes to a person.

In the first version, 15 out of 60 cases went to a person. Nearly all were "leave it" vs "watch it", where a wrong call cost about 1% of a replacement. That is not worth a person's time. So I added a rule: if two actions differ in expected cost by less than 0.02, just pick the cheaper one. After that, between 0 and 2 of 60 went to a person, depending on the run, since the LLM's answers vary a little.

I also wanted to know whether the LLM judges these borderline cases better than the model. I asked it about 80 borderline drives. It separated failing from healthy drives about as well as the model (AUC 0.78 vs 0.80), and its answers closely tracked the model's probability. How sure the LLM said it was also had nothing to do with how often it was right. For this decision, the LLM adds little.

## 6. Let the LLM write the report, and check every number

Where the LLM helps is writing: turning a pile of numbers into something an operator can read. I never let it read raw SMART values. Code works out the facts first, such as which counters are rising, since when, and how the 20 most similar past drives turned out. It then hands the LLM short sentences built from them.

Every point in the report has to name the fact it comes from. A checker confirms each value and looks for any number in the text that does not appear in the facts. Across the final 30 reports, every cited value matched and no unsupported numbers showed up. Each report took about 12 seconds and 3 cents.

Correct numbers do not mean correct reasoning, though. I also had an LLM review the 30 reports against a rubric. It found two recurring problems, and both came from facts I had written unclearly:

- "15 of the 20 most similar drives failed" and "23% after adjusting to the whole fleet" were read as a contradiction. They are the same thing: healthy drives were sampled at 1 in 10 in the training data, so the raw count overstates the risk. I had only given the adjusted share, without explaining it.
- A counter that rose over 30 days but not in the last 7 was described as "still getting worse". My sentence only mentioned increases, so it never said "no increase in the last 7 days".

The first fix made things worse: the average evidence score dropped from 3.63 to 3.43. I had told the LLM that "the raw count and the adjusted share are the same thing", and it took that literally, hiding real contradictions too. For example, similar drives suggested 13% while the model said 57%, and the report called that "no contradiction".

The second fix said: explain why the two numbers differ, but if the adjusted share is far from the model's probability, call out the contradiction. The average went back up to 3.77.

That difference needs care. When the reviewer scored the same 30 reports a second time, 30% of the scores changed, although the average moved by only 0.03. So 3.63 to 3.77 is a weak improvement at best. The change in the kinds of problems is more reliable: reports flagged for overstating a worsening trend went from 5 to 0, and "calling a contradiction the same thing" did not come back.

There was a new side effect: some reports worked out raw percentages such as "70%" on their own. Those numbers are not in the facts. The checker flagged 4 reports.

It should have flagged 7. When I fed the checker random numbers, it accepted 64% of the two-digit ones. It allowed a 5% error, it counted pieces of dates as matches, and it skipped any number written right after a Chinese character. The new version only allows rounding, and lets 10% of random two-digit numbers through. When I changed numbers in the reports on purpose, it caught 85%.

I then fixed one more unclear fact ("first seen on 2025-01-01", which was only the day the data starts) and wrote the 30 reports again. The stricter checker caught something new right away: 7 reports mentioned today's date. The command-line tool tells the LLM what day it is, so it had started warning that the data was old. After one more line in the instructions and another run, nothing was flagged.

I also found that two background numbers in the facts came from the test period itself: how often each model fails, and how many failures the model catches for each brand. A report written in March should not know what happened in May. The prediction model never used them, but I now compute them from 2025 data only and wrote the reports one last time. The review scores above are from before these last changes.

The LLM review is only a reference. A person still has to score these 30 reports.

## 7. Mistakes along the way

A few mistakes would have changed the conclusions if I had not caught them:

- LightGBM first scored worse than the simple rule. The data already had sampling weights, and I also turned on a setting that up-weights failures. Together they pushed many predictions to exactly 1.0, so no threshold could split them.
- The model got worse after the very first training round. Each failed drive contributes almost 30 nearly identical rows, so the model was memorizing those drives. Limiting model complexity fixed it.
- In the first cost comparison, the new rule looked more expensive. Failed drives were 10 times over-represented in the sample, and I forgot to undo that when averaging.
- The cost comparison charged Backblaze's rule for replacing the same drive again every month, which made it look 15 times as expensive as doing nothing. A drive is only replaced once. The real figure is about 4 times.
- The report checker read -1.492 as 1.492 and flagged it as unsupported.
- The first time the LLM reviewed the reports, I gave it only part of the facts, so it marked well-supported claims as made up.

What these have in common: when a number looks wrong, the problem is often in how it was measured, not in the model.

## 8. Limits

- Hard disks only. The 3,516 SSDs in the data had no failures in 18 months, so there was nothing to learn from.
- The costs are assumptions, and every data center is different.
- Each test quarter has only 190–310 failures, so differences of a few points are often noise.
- The agent was evaluated at small scale: 60 decisions and 30 reports, not yet scored by a person.

Code and full results: https://github.com/KJLavender/drive-failure
