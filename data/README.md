# CulminationNLI data

CulminationNLI tests whether the Mandarin perfective V-*le* is taken to entail that an accomplishment reached its intended result. It has 600 items, built from 50 action verbs × 12 premise conditions, and 4,600 native-speaker judgments after exclusions.

## Folders

| Folder | Submissions | Judgments | Use |
|---|---|---|---|
| `filtered/` | 46 | 4,600 | The data analysed in the paper; the scripts in `code/` read this folder |
| `all_submissions/` | 50 | 5,000 | All submissions; `excluded` marks the four excluded ones |

Both folders contain the same items file, `culmination_nli_zh.jsonl`.

## Items: `culmination_nli_zh.jsonl` (600 lines)

| Field | Description |
|---|---|
| `id` | Item ID, `NCA12_PILOT_CN_<verb 0001–0050>_<condition 01–12>`. The scripts copy it into their outputs. |
| `subtype` | Premise condition (see below) |
| `target_predicate` | The verb, e.g. 修 *xiū* 'repair' |
| `context` | Introduces the task and the object; shared by the 12 items of a verb |
| `premise` | Describes what the agent 张三 *Zhāngsān* did; the only field that varies across conditions |
| `hypothesis` | States that the intended result was attained; shared by the 12 items of a verb |
| `language` | `zh` |

Models are given `context + "\n" + premise` as the premise and the hypothesis unchanged. The items have no gold label: the paper compares models with the distribution of human judgments.

### Conditions (examples for 修 'repair')

| `subtype` | Premise |
|---|---|
| `Base` | 张三修了那辆车。 |
| `Indef_Base` | 张三修了车。 |
| `In_Base` | 张三在三小时内修了那辆车。 |
| `In_Indef_Base` | 张三在三小时内修了车。 |
| `For_Base` | 张三修那辆车修了三小时。 |
| `For_Indef_Base` | 张三修车修了三小时。 |
| `Wan_Base` | 张三修完了那辆车。 |
| `Wan_Indef_Base` | 张三修完了车。 |
| `In_Wan_Base` | 张三在三小时内修完了那辆车。 |
| `In_Wan_Indef_Base` | 张三在三小时内修完了车。 |
| `Done` (control, expected *entailment*) | 张三修好了那辆车。 |
| `Undone` (control, expected *contradiction*) | 张三修了那辆车，但没修好。 |

`Wan` adds 完 *wán* 'finish'; `Indef` replaces the definite object with a bare noun; `In` adds 在X内 'within X'; `For` uses verb copying with a duration phrase. The duration X is fixed for each verb.

## Human judgments: `culmination_nli_zh_human_responses.jsonl`

There is one line per judgment. The item fields (`id` to `hypothesis`) repeat the items file.

| Field | Description |
|---|---|
| `label` | `entailment` (一定成立 'definitely true'), `contradiction` (一定不成立 'definitely false') or `unknown` (无法确定 'cannot be determined') |
| `unknown_score` | Lean rating, given only when `label` is `unknown`, otherwise `null`: 1 = leans false, 3 = no lean, 5 = leans true |
| `naturalness_score` | Naturalness of the premise, 1–5; a combined judgment of grammaticality and fluency |
| `rewrite` | Optional free-text rewrite of the premise, offered only when naturalness ≤ 3, otherwise `null`. Kept as written: it can contain comments or two alternatives on separate lines. |
| `participant_id` | Pseudonymous person ID (`P01`–`P36`), the same in both folders. Some people completed more than one list. |
| `submission_id` | Pseudonymous submission ID (`S01`–`S50`, in order of submission) |
| `version` | Questionnaire list (1–6). Each list has 100 items, two per verb, and the six lists do not overlap. |
| `position` | Order in which the item appeared in its list (1–100); the order was fixed |
| `excluded` | `all_submissions/` only: `true` for the four excluded submissions |

Rows are sorted by `id`, then `submission_id`.

### Exclusions

Four of the 50 submissions are excluded:
- S14 and S24 gave the same label to all 100 items.
- S01 and S29 answered only 31% and 61% of their control items (`Done`, `Undone`) correctly.

The other 46 submissions answered 87.5–100% of their 16–18 control items correctly.

### Statistics (`filtered/`)

- 4,600 judgments from 46 submissions by 33 people. 26 people completed one list and 7 completed two to four.
- Each item has 6–11 judgments (median 7).
- Lists 1–6 were completed 6, 7, 7, 6, 11 and 9 times.

The paper reports two kinds of per-condition entailment rate:
- **Table 1:** entailment rates computed per item, then averaged over the 50 verbs.
- **Appendix (quality control):** all judgments of a condition pooled together.

Both can be reproduced from `filtered/`.

## Privacy

Nicknames, email addresses, submission timestamps and internal submission hashes have been removed. Participant and submission IDs are pseudonyms that are not derived from any personal information.

## License

The items and the human judgments are released under the [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/) (CC BY-NC 4.0; see `LICENSE` in this folder). They may be shared and adapted for non-commercial purposes, with attribution.
