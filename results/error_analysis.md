# Error analysis: CoT failures on GSM8K

Model: Qwen2.5-3B-Instruct, CoT mode, `max_new_tokens=512`, first 300 test problems.
42 wrong out of 300. All 42 labeled.

Labels for #7 to #46 were written by hand. Labels for #62 onward were drafted with AI
assistance and checked by hand against each response.

## Labeling rules

Each failure gets one **category**, plus two independent yes/no columns.

### Columns

- **truncated**: the response hit the 512-token limit (`hit_limit` in `cot_outputs.json`).
- **self-inconsistent**: the model's own text states the correct fact or idea, and its
  computation then contradicts it.

### Categories

Pick the first error in the response. If it's cut off before making any error, use On track.

| Category | Rule |
|---|---|
| On track | Cut off, and every step up to the cutoff is correct. |
| Misread | The model asserts something about the problem's *given facts* that the problem doesn't say or contradicts. |
| Wrong setup | Every given fact the model states matches the problem, but it combines them with the wrong operation or equation. |
| Arithmetic error | The setup is right, but a calculation is wrong (e.g. 4 − 2 − 0.5 = 1). |
| Interpretation | The question is reasonably ambiguous and the model answered a different reading of it (e.g. break-even vs. first profitable year). |
| Scorer error | The model's final answer is correct, but `extract_pred` read the wrong number. |
| Bad gold label | The GSM8K reference answer is wrong. |

Misread vs. Wrong setup comes down to one test: does the model restate a *given* fact
incorrectly? Values it derives (an age it computes, a remaining time) don't count. A wrong
derived value is Wrong setup or Arithmetic error. Silently leaving out a given fact (never
mentioning it) is also Wrong setup; stating it falsely is Misread.

## Labels

| idx | truncated | category | self-inconsistent | note |
|---|---|---|---|---|
| 7 | no | Wrong setup | yes | Says "start the download again from the beginning", then only downloads the remaining 120 GB. Correct: 40 + 20 + 100 = 160. |
| 8 | yes | Arithmetic error | no | Remaining time is 4 − 2 − 0.5 = 1.5 h; it used 1 h. Was also adding the first 180 mi into the return trip. Correct: 180 − (15 + 120) = 45. |
| 12 | no | Interpretation | no | 90 / 7.5 = 12 is break-even; "starts earning money" means year 13. |
| 13 | yes | On track | no | Was at 2x = 36. Scored "2" from "divide both sides by 2". |
| 15 | yes | On track | no | Had found $125 and was writing "Since $125 > $96,". Scored the last number, 96. |
| 20 | yes | Wrong setup | no | Removed the spilled liter from the volume but not its 2/3 L of water. Correct: 6 + 9 = 15. Scored "3" from a half-written fraction. |
| 21 | no | Wrong setup | yes | Correctly states "Raymond was born 6 years before Samantha", then computes 31 − 6 = 25. Step 3 then contradicts itself ("2 years before then" → "2 years ago"). Correct: 37 − 23 = 14. |
| 37 | no | Wrong setup | yes | Assumed all 13 sets were sold, noticed $35 ≠ $5, kept going, then said he still has all 13. Correct: (160 + 5) / 15 = 11 sold, 2 left. |
| 39 | no | Misread | no | Asserts "walking speed is the same as her skipping speed"; the problem says running is 4× walking. Correct: 2·6 + 4·1.5 = 18. |
| 46 | no | Wrong setup | yes | Says to add notes used to notes remaining, then computes 80 + 23. Correct: 220 + 23 − 80 = 163. |
| 62 | yes | Misread | no | Says she receives $50,000 every year while working and builds a $1M "pension value". Correct: 10 years × 5% = 50% of $50,000 = 25,000. |
| 75 | yes | On track | no | Had all four levels right (128, 64, 32, 16) and was summing. Scored 128. Correct: 240 / 4 = 60. |
| 80 | no | Wrong setup | no | Added the boy's 6 L instead of subtracting it. Correct: 24 − 8 − 6 = 10. |
| 85 | no | Wrong setup | no | Never uses "four vacations a year"; treats 11 years as 11 vacations. Correct: 4 × 11 = 44. |
| 87 | no | Wrong setup | no | Applied the 10% raise once instead of once per year for 3 years. Correct: (600 + 3 × 60) × 12 = 9,360. |
| 89 | no | Misread | no | Says 0.75 bags per *attending* guest; the problem says per invited guest, so the no-show discount is applied twice. Correct: 16 × 0.75 × 2 = 24. |
| 99 | no | Wrong setup | no | Never counts the 18 new plants. Correct: 18 + 80 − 40 = 58. |
| 102 | no | Misread | no | Says he drinks water with dinner on weekends; the problem says soda with dinner. Correct: 4 × 5 + 3 × 2 = 26. |
| 108 | yes | Misread | no | Says he baked twice what he intended plus 15 (x + 15 = 2x). Noticed 25 ≠ 110 and re-derived, but dropped the +15. Correct: 2L + 15 − 5 = 110, L = 50. |
| 115 | no | Misread | no | Says the problem gives no selling price, ignoring the 50% price rise. Correct: 50% of $180 = 90. |
| 119 | yes | Bad gold label | no | Model's reading is right: 30% higher means Lylah = 40,000 / 1.3, total ≈ 99,077. Gold (95,200) treats Lylah as 70% of Adrien. Cut off on the final digit. |
| 122 | no | Misread | no | Says "1 hour more than Tuesday and Wednesday combined" (13 h/day); "combined" isn't in the problem. Then also leaves Tue/Wed out of the total. Correct: 8 + 12 + 4 × 7 = 48. |
| 129 | no | Wrong setup | yes | Correctly states doctors charge the hospital $150/h, then counts that as revenue and the patients' $200/h as cost. Correct: 200 h × (200 − 150) = 10,000. |
| 143 | no | Wrong setup | no | Leaves roach traps out of the nonfood items. Correct: 15 + 10% of 10 = 16. |
| 147 | no | Misread | no | Asserts the hive started with 0 bees (not stated), reaches −45 and gives up. Correct: (30 − 15) + 60 = 75. |
| 153 | no | Misread | no | Says 5 fries were left right after the raccoon, skipping the ants' fry. Correct: (5 + 1) × 3 + 9 + 7 + 14 = 48. |
| 162 | no | Misread | no | Says each 20% rise is on the previous price; the problem says 20% of the original. Also miscomputes 1.2^18 (≈ 26.6, not 10.47). Correct: 20 + 18 × 4 = 92. |
| 186 | yes | Misread | no | Says each hamster cage holds an unknown number of hamsters; the problem says they're kept alone. Correct: (160 − 50 − 20) / 6 = 15 rats, 5 per cage. |
| 187 | no | Interpretation | no | Compounds the 2% monthly (106.12); gold uses simple interest (106). Both readings are defensible. |
| 193 | no | Wrong setup | yes | Step 2 correctly leaves 12 pink, then step 4 counts the 18 original pink. Correct: (12 + 18) − 6 = 24. |
| 203 | no | Misread | no | Says the week has 5 days; the problem says every day this week. Correct: 7 × 2 + 9 + 8 = 31. |
| 205 | yes | Wrong setup | yes | Says the lowest score is dropped (4 scores + x), then targets 93 × 6. Doesn't flag that 191 > 100. Cut off after boxing. Correct: 93 × 5 − 367 = 98. |
| 225 | no | Wrong setup | yes | States two legs (bus there, car back), then adds three: 6 + 3 + 3. Correct: 6 + 3 = 9. |
| 236 | no | Wrong setup | no | Stops after one round; the 5 new pens make 1 more. Correct: 25 + 5 + 1 = 31. |
| 241 | no | Wrong setup | yes | States Dolly has 2 books, then counts Pandora reading only 1 of them. Correct: 3 + 3 = 6. |
| 242 | no | Misread | no | Says he sends 3 letters a week of 2 pages each; the problem says 2 letters per pal, 5 pages each. Correct: 3 × 2 × 5 × 6 min = 180 min = 3 h. |
| 249 | no | Wrong setup | yes | Writes "given that she ate 13 cookies on Tuesday", then uses 13 / 5 = 2.6. Correct: (46 − 18) × 200 = 5,600. |
| 259 | yes | On track | no | All values right (52, 24, 44, 48); cut off at the final sum. Scored "7" from a step number. Correct: 168. |
| 267 | no | Misread | no | Treats 28 min as the whole time to reach 400°, dropping "then". Correct: warm 20 + 28 = 48, cook 43, total 91. |
| 272 | no | Arithmetic error | no | 4.20 + 9.45 + 1.35 computed as 14.90 (it's 15.00). Correct: 20 − 15 = 5. |
| 297 | no | Misread | no | Counts 20 crates on Saturday and 20 more on Sunday; the problem says 20 over the weekend. Correct: 120 − 65 = 55. |
| 298 | no | Wrong setup | no | Ignores the other bidders' raises and sums Carmen's bids instead of taking the winning bid. Correct: 200 + 6 × 50 = 500. |

## Totals (all 42)

| | Count |
|---|---|
| Truncated | 11 (4 On track, 7 already wrong) |
| Self-inconsistent | 10 |
| Wrong setup | 18 |
| Misread | 15 |
| On track | 4 |
| Arithmetic error | 2 |
| Interpretation | 2 |
| Bad gold label | 1 |
| Scorer error | 0 |

Another 3 responses hit the token limit but had already boxed a correct answer
(#30, #177, #184), so 14 responses in total were truncated.
