# How you ask matters as much as what you ask: what 0.5B and 4B models taught us about benchmark numbers

<!--
OUTLINE: replace each section's notes with prose.
Limit: 1,500 words ±10% (hard maximum 1,650). References and the AI disclosure do not count.
Word budget: hook 100 · setup 150 · format 300 · fine-tuning 150 · stress tests 350 · dataset 250 · takeaways 150 · limitations 50 = 1,500.
Main idea: the score measures how you asked as much as what the model can do.
Audience: an NLP 1 peer. They know tokenizers and word embeddings, not our dataset or experiments.
Style: short sentences, informal but professional, little bold, no italics in the body.
Numbers come from part1/2/3 project.ipynb (macro-F1 unless stated otherwise).
TODO markers = experiments or checks still needed before submitting.
-->

We asked a small language model to read a tweet and name its emotion, choosing from six options labelled A to F. It answered "F" for almost every tweet. Its macro-F1 was 0.018, far below random guessing.

Then we changed one thing: we asked for the emotion's name instead of a letter. Same model, same tweets. The score rose thirteenfold, to 0.24.

Nothing about the model had changed, only the question. So how much of any score reflects the model, and how much reflects the way we measured it?

<!-- Figure idea: the same tweet shown with the letter prompt (answer: F) and with the name prompt (answer: fear). Explains the setup at a glance. -->

## The setup

Our dataset is [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) (Saravia et al., 2018): 20,000 short English tweets, each labelled with one of six emotions: sadness, joy, love, anger, fear or surprise. Joy makes up a third of the data and surprise only 3%, so we report macro-F1, which weights all six classes equally.

![Pie chart of the training-set classes: joy 33.7%, sadness 29.0%, anger 13.5%, fear 11.9%, love 8.2%, surprise 3.6%.](images/class-distribution.png)
*Class distribution of the 18,000 training tweets.*

Over six weeks we built three generations of classifiers:

| Project | System | Size |
|---|---|---|
| 1 | Logistic regression on which of 1,000 words appear | 30K parameters |
| 2 | Two-layer bidirectional LSTM on Twitter GloVe embeddings (Pennington et al., 2014) | 1M parameters |
| 3 | Qwen2.5-0.5B and Qwen3-4B, prompted zero-shot (Qwen Team, 2024; 2025) | 0.5B and 4B parameters |
| 3 | Qwen2.5-0.5B fine-tuned with LoRA (Hu et al., 2022) | 0.5B parameters |

We compared the Project 3 systems on the same five cross-validation folds, and scored every system once on the same 2,000-tweet test set.

## 1. Format: the model that always answered F (~300 words)

Zero-shot macro-F1 by answer format (same prompt, texts and folds):

| Model | Letter (A–F) | Name | Δ |
|---|---|---|---|
| Qwen2.5-0.5B | 0.018 | 0.24 | +0.22 |
| Qwen3-4B | 0.39 | 0.47 | +0.07 |

Both models do better with names on all 5 folds.

![Bar charts of zero-shot macro-F1 per fold. Qwen2.5-0.5B: letters 0.018, names 0.242. Qwen3-4B: letters 0.394, names 0.466.](images/letter-vs-name.png)
*Zero-shot macro-F1 per fold, letter answers vs emotion-name answers. The dashed lines are the means.*

- **What happens:** the 0.5B model answers F almost every time. The 4B model mostly copes.
- **Why (hypothesis):** a letter answer needs an extra step. The model has to decide "fear", then find which letter fear was given in this prompt. Small models are known to fail that step (Robinson & Wingate, 2023). Models also have preferences for particular option letters (Zheng et al., 2024). The fallback is to copy the most recent valid letter, and the prompt ends with `(A/B/C/D/E/F)`.
- **Evidence:**
  - TODO: reverse the hint to `(F/E/D/C/B/A)`. If the answers switch to A, the model is copying the nearest letter.
  - TODO: read the probabilities for A–F at the answer position and calibrate them (Zhao et al., 2021). If 0.5B macro-F1 recovers from 0.018 toward 0.24, the model knew the emotion.
  - TODO: check whether the 4B model's predicted letters also lean toward F, just less.
- **Literature:** small changes to a prompt's format can change scores a lot (Sclar et al., 2024).
- **Figure:** distribution of predicted letters for 0.5B vs 4B, or raw vs calibrated macro-F1.
- **Lesson:** a low zero-shot score may mean the model can't use your answer format, not that it can't do the task.

## 2. Fine-tuning: a 0.5B model beats everything (~150 words)

- LoRA takes the same 0.5B model from 0.24 to 0.90 in cross-validation (5/5 folds). Training costs about 6 GPU-minutes per fold, and under 1% of the parameters are trained.
- Test set, same 2,000 tweets for every system:

  | System | Test macro-F1 |
  |---|---|
  | Project 1: logistic regression | 0.81 |
  | Project 2: BiLSTM | 0.85 |
  | Project 3: Qwen2.5-0.5B + LoRA | 0.88 |

- It also beats the 4B models used zero-shot (CV macro-F1 0.47–0.51).
- **Figure:** Pareto plot of macro-F1 against parameter count.

![Scatter plot of macro-F1 against parameter count (log scale). The fine-tuned 0.5B model sits at the top; the zero-shot 4B models sit near 0.47–0.51.](images/macro-f1-vs-size.png)
*Macro-F1 against model size. Circles are cross-validation scores, squares are test scores, so read the comparison between them as approximate.*
- **Transition:** it looks like the problem is solved.

## 3. Stress tests: the gain disappears (~350 words)

Keep to one sentence and one number per test. The figure does the rest.

- **Different domain:** GoEmotions Reddit comments (Demszky et al., 2020), limited to our six emotions. LoRA scores 0.450 and zero-shot 0.451, a tie (paired 95% interval −0.04 to +0.04). `love` F1 falls from 0.69 (zero-shot) to 0.20 (LoRA).
  - TODO: run the LLMs on the normalised OOD set (lowercase, no punctuation, like the training tweets). Without it, someone can say LoRA only fails on Reddit formatting.
- **Paraphrases:** 600 tweets reworded by DIPPER, a paraphrasing model (Krishna et al., 2023). Macro-F1 drops by 0.18 for LoRA and by 0.04 for zero-shot.
  - Caveat: two AI reviewers judged that about 30% of the paraphrases may change or weaken the emotion.
  - TODO: report the result on the 42 pairs both reviewers rated valid.
- **Typos:** we expected subword tokens to help, since `happpy` still shares pieces with `happy`. They didn't. At 40% typos, LoRA drops by 0.22 and the logistic regression by 0.21. The difference is not significant at any typo rate.
  - Caveat: the zero-shot model drops only 0.05 because it starts low (0.23). That's a floor effect, not robustness.

![Line chart of test macro-F1 as the typo rate rises from 0% to 40%. LoRA falls from 0.88 to 0.66, the BiLSTM from 0.85 to 0.61, logistic regression from 0.81 to 0.60, zero-shot from 0.23 to 0.17.](images/typos.png)
*Test macro-F1 as typos increase. The LoRA line runs parallel to the word-based models from Projects 1 and 2.*
- **Figure (main figure of the post):** each system's macro-F1 on test, OOD, paraphrases and 40% typos.
  - TODO: this figure doesn't exist in the notebooks yet. It needs to be made (the numbers are all in part3/project.ipynb).

## 4. Why: the dataset rewards word lookup (~250 words)

This section covers the brief's "relevance and challenges of the dataset". Keep it at full length.

- The labels were assigned automatically from emotion words. TODO: check in Saravia et al. (2018) exactly how the labels were collected, and describe it accurately.
- Project 1's most heavily weighted words are mostly emotion words themselves:

  | Class | Top words |
  |---|---|
  | sadness | lethargic, unwelcome, troubled, groggy, melancholy |
  | joy | superior, divine, sincere, valued, convinced |
  | love | sympathetic, nostalgic, horny, naughty, fond |
  | anger | offended, resentful, irritable, rushed, dangerous |
  | fear | pressured, shaken, terrified, vulnerable, apprehensive |
  | surprise | curious, impressed, amazed, dazed, surprised |

  Or use the figure instead of the table, to save words:

  ![Bar charts of the five highest-weighted words per emotion in the Project 1 logistic regression.](images/top-words.png)
  *The five words with the highest logistic-regression weight for each emotion (Project 1, averaged over 5 folds).*

- A logistic regression on 1,000 words already gets 0.81. LoRA's 0.90 looks like a better version of the same shortcut, so it fails in the same places: new domains, reworded texts, misspelled words.
- **Literature:** shortcut learning (Geirhos et al., 2020), and annotation artefacts that let models score well without solving the task (Gururangan et al., 2018).

## Takeaways (~150 words)

- Tie sections 1 and 3 together explicitly, so the post reads as one idea, not two. In one case the score was too low because of the answer format. In the other it was too high because of shortcuts in the dataset.
- Practical advice:
  - Try more than one answer format before deciding a model can't do a task.
  - Look at probabilities, not just greedy outputs.
  - Run at least one stress test before trusting a fine-tuned model's score.

## Limitations (~50 words)

- One paraphrase per text, checked by AI reviewers rather than humans. Random typos differ from real ones.
- The dataset is public, so it may have been in the LLMs' training data.

## References

<!-- TODO: check every entry (authors, year, venue) and remove any that are not cited in the final text. -->

- Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). GoEmotions: A dataset of fine-grained emotions. ACL.
- Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence.
- Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S., & Smith, N. A. (2018). Annotation artifacts in natural language inference data. NAACL.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. ICLR.
- Krishna, K., Song, Y., Karpinska, M., Wieting, J., & Iyyer, M. (2023). Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense. NeurIPS.
- Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. EMNLP.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388.
- Robinson, J., & Wingate, D. (2023). Leveraging large language models for multiple choice question answering. ICLR.
- Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). CARER: Contextualized affect representations for emotion recognition. EMNLP.
- Sclar, M., Choi, Y., Tsvetkov, Y., & Suhr, A. (2024). Quantifying language models' sensitivity to spurious features in prompt design. ICLR.
- Zhao, Z., Wallace, E., Feng, S., Klein, D., & Singh, S. (2021). Calibrate before use: Improving few-shot performance of language models. ICML.
- Zheng, C., Zhou, H., Meng, F., Zhou, J., & Huang, M. (2024). Large language models are not robust multiple choice selectors. ICLR.

## Use of AI tools

<!-- Required by the brief; does not count toward the word limit. TODO: fill in what each group member actually used. -->

- Coding assistants or agents used for the experiment code, and for what.
- AI help with planning, outlining or editing this post.
- The paraphrase quality check used two AI reviewers (an OpenAI model and Claude) instead of human annotators.

---

## TODO before submitting (delete this section)

Most important first. Items 1–4 cover every claim in the post (about a day of work).

### Needed for the main claims

- [ ] **1. Letter probabilities with calibration** (0.5B, and 4B if possible). One forward pass per text with the letter prompt: store the probabilities for A–F, subtract each letter's mean log-probability, recompute macro-F1. Supports section 1: the model knows the emotion and fails only at the letter step. Without it, section 1 only describes the result and guesses at the cause.
- [ ] **2. Reversed and removed letter hint** (0.5B). Rerun with `(F/E/D/C/B/A)` and with no hint. If the answers switch from F to A, the model is copying the nearest letter. Can share a script with item 1.
- [ ] **3. LLMs on the normalised OOD set** (0.5B LoRA and 0.5B zero-shot). The commands are in part3/project.ipynb ("Earlier models under domain shift"). Supports section 3: LoRA fails out of distribution because of the task, not Reddit formatting.

### Cheap analysis of results that already exist

- [ ] **4. Paraphrase drop on the 42 valid pairs.** Recompute LoRA's and zero-shot's macro-F1 drop on the pairs both reviewers accepted. The notebook cell skips this because it thinks the review is unfinished.
- [ ] **5. Predicted-letter distribution for the 4B model.** Does it lean toward F too, just less?

### Optional

- [ ] 6. Qwen3-4B zero-shot on OOD and paraphrases: does a larger untuned model hold up better than LoRA?
- [ ] 7. More LoRA seeds on fold 0 (low priority: the spread across folds already covers most of it).
- [ ] 8. Probes by layer or activation patching (only if items 1–2 confirm the effect and there's time).

### Not experiments

- [ ] Make the combined stress-test figure (each system on test, OOD, paraphrases and 40% typos). The numbers are in part3/project.ipynb.
- [ ] Check how `dair-ai/emotion` was labelled in Saravia et al. (2018) before writing section 4.
- [ ] Verify every reference (authors, year, venue) and remove any that aren't cited.
- [ ] Fill in the "Use of AI tools" section.
- [ ] Write the prose for sections 1–4, the takeaways and the limitations, keeping to the word budget.
- [ ] Proofread, spell-check and count words (1,650 at most, excluding references and the AI disclosure).
