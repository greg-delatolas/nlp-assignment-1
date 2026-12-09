# How you ask matters as much as what you ask: what 0.5B and 4B models taught us about benchmark numbers

<!--
DRAFT: all sections written. Remaining gaps are marked TODO in comments and listed at the end.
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

![A single bar split into the share of training tweets per emotion: joy 33.7%, sadness 29.0%, anger 13.5%, fear 11.9%, love 8.2%, surprise 3.6%.](images/class-distribution.png)

*Class distribution of the 18,000 training tweets.*

Over six weeks we built three generations of classifiers:

| Project | System | Size |
|---|---|---|
| 1 | Logistic regression on which of 1,000 words appear | 30K parameters |
| 2 | Two-layer bidirectional LSTM on Twitter GloVe embeddings (Pennington et al., 2014) | 1M parameters |
| 3 | Qwen2.5-0.5B and Qwen3-4B, prompted zero-shot (Qwen Team, 2024; 2025) | 0.5B and 4B parameters |
| 3 | Qwen2.5-0.5B fine-tuned with LoRA (Hu et al., 2022) | 0.5B parameters |

We compared the Project 3 systems on the same five cross-validation folds, and scored every system once on the same 2,000-tweet test set.

## The model that always answered F

Both models saw the same instructions and tweets; only the answer format changed.

![Bar charts of zero-shot macro-F1 per fold. Qwen2.5-0.5B: letters 0.018, names 0.242. Qwen3-4B: letters 0.394, names 0.466.](images/letter-vs-name.png)
*Zero-shot macro-F1 by answer format. Bars are means over the five folds, dots are single folds.*

F stands for surprise, which labels only 3% of the tweets. The 4B model coped much better: names beat letters by only 0.07.

Why would a letter be so much harder than a word? Answering "fear" takes one step: read the tweet, name the feeling. Answering "E" takes two: decide it's fear, then find which letter fear was given in this prompt. Robinson et al. (2023) call this second step multiple-choice symbol binding, and show that models vary widely at it.

Our first guess: the model copies the last letter it sees, since the prompt ends with "(A/B/C/D/E/F)". So we reversed the hint to "(F/E/D/C/B/A)". A copying model would switch to A. Almost no answers did, and without any hint, F still won for about 90% of tweets. The pull towards F comes from the option list itself, where "(F) surprise" comes last.

Our second guess was kinder: maybe the model knows the emotion and the F bias drowns it out. We took the probability of each letter as the first answer token (the six letters get 84% of it) and subtracted each letter's average log-probability, a simple calibration (Zhao et al., 2021). The F bias vanished and macro-F1 rose to 0.14. But random guessing scores 0.15 here. Under the bias there was nothing: the letter probabilities carried no information about the emotion.

![Horizontal bar chart of macro-F1 for Qwen2.5-0.5B. Generated letters: original hint 0.018, no hint 0.044, reversed hint 0.111. Letter probabilities: raw 0.037, calibrated 0.140. Generated emotion names: 0.242. A dashed line marks random guessing at 0.15.](images/letter-variants.png)
*Every way of getting a letter out of Qwen2.5-0.5B stays below random guessing. Only emotion names beat it.*

The 4B model has a bias too, just a different one: it rarely answers F, but picks A (sadness, the first option) for about half of the tweets, against a true share of 29%. With names it picks sadness 39% of the time, so letters amplify an existing lean. Zheng et al. (2024) found that models generally prefer certain option letters, whatever the content.

Wording matters too, though far less. We tried four instructions on Qwen3-4B (name answers, reasoning mode off):

| Instruction | Macro-F1 | Unparseable answers |
|---|---|---|
| Original | 0.467 | 0.8% |
| Reworded | 0.470 | 2.1% |
| Reworded, without "You are a bot that…" | 0.467 | 3.6% |
| Reworded, written twice | 0.479 | 1.4% |

The best version simply repeated the instruction: compared with the same text written once, macro-F1 rose on all five folds and fewer answers broke the format. Recent work finds the same for models that answer without reasoning (Xu et al., 2024; Leviathan et al., 2025). In a decoder-only model each token sees only what came before it, so a second copy can attend to all of the first. Our gain is small, though (+0.009), and we repeated only the instruction, not the tweet.

The lesson goes beyond letters. Sclar et al. (2024) show that formatting choices which shouldn't matter can shift accuracy by tens of points. A low zero-shot score may mean the model can't use your answer format, not that it can't do the task.

## Fine-tuning: problem solved?

Fine-tuning skips the instructions entirely: the model learns the task from labelled examples. We trained LoRA adapters (Hu et al., 2022) on Qwen2.5-0.5B, updating under 1% of its weights, in about six GPU-minutes per fold.

Cross-validation macro-F1 jumped from 0.24 to 0.90. On the test set the fine-tuned model scored 0.88, ahead of everything we had built before: the logistic regression (0.81), the BiLSTM (0.85), and 4B models prompted zero-shot (0.47 to 0.51 in cross-validation).

![Scatter plot of macro-F1 against parameter count (log scale). The fine-tuned 0.5B model sits at the top; the zero-shot 4B models sit near 0.47–0.51.](images/macro-f1-vs-size.png)
*Macro-F1 against model size. Test scores where available; the 4B models and few-shot prompting were only scored with cross-validation. The dashed line joins the models that no smaller model beats.*

The smallest LLM, six minutes of training, the best score of the course. Case closed? Not quite.

## Three ways to break it

A test set drawn from the same tweets as the training data only shows how a model handles more of the same. So we tried three changes it never saw.

![Three slope charts of macro-F1 before and after each stress test. Reddit: LoRA 0.88 to 0.45, zero-shot 0.23 to 0.45, BiLSTM 0.85 to 0.41, logistic regression 0.81 to 0.33. Paraphrases: LoRA 0.90 to 0.72, zero-shot 0.28 to 0.24. Typos: LoRA 0.88 to 0.66, BiLSTM 0.85 to 0.61, logistic regression 0.81 to 0.59, zero-shot 0.23 to 0.17.](images/stress-tests.png)
*Macro-F1 before and after each stress test. The paraphrase test used a balanced 600-tweet subset and only the LLM systems.*

**A different platform.** We took 638 Reddit comments from GoEmotions (Demszky et al., 2020) labelled with one of our six emotions. They differ from our tweets in topic, style and formatting. Every trained system dropped sharply, and LoRA landed exactly where the untuned model was: 0.450 against 0.451 (paired 95% interval −0.04 to +0.04). On love, zero-shot reached an F1 of 0.69 and LoRA 0.20.

**Paraphrases.** We reworded 600 tweets with DIPPER, a paraphrasing model (Krishna et al., 2023). LoRA's macro-F1 fell from 0.90 to 0.72, and a fifth of the tweets it had right became wrong. The zero-shot model fell less, but it started at 0.28 with little to lose. Some of the drop is the paraphraser's fault: two AI reviewers judged that about 30% of a 60-pair sample weakened or changed the emotion. On the 42 pairs both reviewers accepted, LoRA still dropped more (0.11 against 0.07), but the gap was much smaller, and 42 tweets are too few to be sure.

**Typos.** This was the test we expected the LLM to win. Our earlier models look up whole words, so "happpy" is simply unknown to them. The LLM's tokenizer splits it into subword pieces, some shared with "happy". We added a typo to 10%, 20% and 40% of words. At 40%, LoRA lost 0.22 macro-F1 and the logistic regression 0.21. At no rate was the difference significant. The subword advantage never showed up.

In each test, the fine-tuned LLM behaved less like a language model and more like our week-one bag of words.

## The dataset is a word-lookup test

The explanation lies in how the dataset was made. Saravia et al. (2018) collected tweets by emotion hashtag and used the hashtag as the label, a technique called distant supervision. They replaced the hashtags with a placeholder so models couldn't read off the answer. But the tweets are still full of emotion words, and many follow the template "i feel ___".

Our week-one logistic regression shows how much that matters. Its most heavily weighted words are close synonyms of the labels:

![Bar charts of the five highest-weighted words per emotion in the Project 1 logistic regression, for example lethargic and melancholy for sadness, terrified and apprehensive for fear, amazed and surprised for surprise.](images/top-words.png)
*The five words with the highest logistic-regression weight for each emotion (Project 1, averaged over 5 folds).*

Knowing only which of 1,000 words appear, it reached 0.81 macro-F1. The dataset rewards one strategy: find the emotion word, map it to a label. Geirhos et al. (2020) call this a shortcut, a rule that works on the benchmark but not in the setting the benchmark stands for. Natural language inference datasets had the same problem: models scored well by spotting telltale words (Gururangan et al., 2018).

Our reading is that LoRA learned a sharper version of the same rule, and breaks where the rule breaks: on Reddit, where people express emotions differently; under paraphrase, which swaps out the cue words; and under typos, which hide them.

## What to take away

The two halves of this post arrive at the same point from opposite directions. With letter answers, the score made a model look far worse than it was: the same model beats chance once it can answer in words. After fine-tuning, the score made a model look far better than it was. Both times, the number described our measurement as much as the model.

Three habits would have caught both:

- Try more than one answer format before deciding a model can't do a task.
- Compare every score with random guessing, especially after correcting for a bias: removing a bias is not the same as finding a skill.
- Before trusting a fine-tuned model, test it on inputs unlike its training data: another source, a rewording, or noise.

On this dataset, the expensive model and the cheap one turned out to be doing much the same thing. The test set alone would never have told us.

## Limitations

We used one paraphrase per tweet, checked by AI reviewers rather than people, and random typos rather than real ones. The Reddit test mixes changes in topic and formatting, which we can't separate. The datasets are public, so the LLMs may have seen them during pre-training.

## References

<!-- TODO: check every entry (authors, year, venue) and remove any that are not cited in the final text. -->

- Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). GoEmotions: A dataset of fine-grained emotions. ACL.
- Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence.
- Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S., & Smith, N. A. (2018). Annotation artifacts in natural language inference data. NAACL.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. ICLR.
- Krishna, K., Song, Y., Karpinska, M., Wieting, J., & Iyyer, M. (2023). Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense. NeurIPS.
- Leviathan, Y., Kalman, M., & Matias, Y. (2025). Prompt repetition improves non-reasoning LLMs. arXiv:2512.14982.
- Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global vectors for word representation. EMNLP.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388.
- Robinson, J., Rytting, C. M., & Wingate, D. (2023). Leveraging large language models for multiple choice question answering. ICLR.
- Saravia, E., Liu, H.-C. T., Huang, Y.-H., Wu, J., & Chen, Y.-S. (2018). CARER: Contextualized affect representations for emotion recognition. EMNLP.
- Sclar, M., Choi, Y., Tsvetkov, Y., & Suhr, A. (2024). Quantifying language models' sensitivity to spurious features in prompt design. ICLR.
- Xu, X., et al. (2024). Re-reading improves reasoning in large language models. EMNLP.
- Zhao, Z., Wallace, E., Feng, S., Klein, D., & Singh, S. (2021). Calibrate before use: Improving few-shot performance of language models. ICML.
- Zheng, C., Zhou, H., Meng, F., Zhou, J., & Huang, M. (2024). Large language models are not robust multiple choice selectors. ICLR.

## Use of AI tools

<!-- Required by the brief; does not count toward the word limit. TODO: check this matches what each group member actually used, and add any other tools. -->

We used AI tools in three ways:

- Experiment code: we used AI coding assistants (including Claude Code) to help write and debug parts of the experiment code. We reviewed and ran all code ourselves. <!-- TODO: name the tools each member used and what for. -->
- This post: Claude Code helped us choose the focus, draft the outline and prose, check the references and make the stress-test figure. We checked the numbers against our notebooks and edited the text.
- Paraphrase check: the 60-pair quality check of the paraphrases was done by two AI reviewers (an OpenAI model and Claude) instead of human annotators, as stated in the post.

---

## TODO before submitting (delete this section)

Most important first. Items 1, 2 and 4 cover every claim in the post.

### Needed for the main claims

- [x] **1. Letter probabilities with calibration** (0.5B, and 4B if possible). One forward pass per text with the letter prompt: store the probabilities for A–F, subtract each letter's mean log-probability, recompute macro-F1. Supports section 1: the model knows the emotion and fails only at the letter step. Without it, section 1 only describes the result and guesses at the cause.
- [x] **2. Reversed and removed letter hint** (0.5B). Rerun with `(F/E/D/C/B/A)` and with no hint. If the answers switch from F to A, the model is copying the nearest letter. Can share a script with item 1.

### Cheap analysis of results that already exist

- [x] **4. Paraphrase drop on the 42 valid pairs.** Recompute LoRA's and zero-shot's macro-F1 drop on the pairs both reviewers accepted. The notebook cell skips this because it thinks the review is unfinished.
- [x] **5. Predicted-letter distribution for the 4B model.** Does it lean toward F too, just less?

### Optional

- [ ] 3. LLMs on the normalised OOD set (0.5B LoRA and zero-shot): would show whether LoRA's OOD drop comes from formatting or topic. Out of scope; the claim is worded to avoid needing it.
- [ ] 6. Qwen3-4B zero-shot on OOD and paraphrases: does a larger untuned model hold up better than LoRA?
- [ ] 7. More LoRA seeds on fold 0 (low priority: the spread across folds already covers most of it).
- [ ] 8. Probes by layer or activation patching (only if items 1–2 confirm the effect and there's time).

### Not experiments

- [x] Make the combined stress-test figure. All figures are made by blog/make_figures.py.
- [x] Check how `dair-ai/emotion` was labelled: hashtags as labels (distant supervision), hashtags replaced by a placeholder (Saravia et al., 2018).
- [ ] Verify the references. Checked online: Saravia, Robinson (author list fixed), Zheng, Sclar, both Qwen reports, Leviathan, Xu (fill in Xu's full author list). Still to check by hand: Demszky, Geirhos, Gururangan, Hu, Krishna, Pennington, Zhao. Zhao et al. is only cited once experiment 1 is in.
- [ ] Check the drafted "Use of AI tools" section against what each member used.
- [x] Write the prose for all sections. Slots for the experiment results are marked with TODO comments in the text.
- [ ] Proofread, spell-check and count words (1,650 at most, excluding references and the AI disclosure).
