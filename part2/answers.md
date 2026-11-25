# Official questions

## Tutorial questions

1. The pmf for `('good', 'day')` clearly changed, as did the pmf for `('day', 'good')`. Why is that?
2. Not only those two pmfs changed, but also other pmfs changed. Which and why did they change?
3. Do you think an embedding space for English might contain information about, for example, parts of speech (i.e., syntactic word categories like _noun_, _verb_, _adjective_ and _adverb_)? Use your knowledge about how pretrained embeddings are typically trained to justify your answer.
4. Do you think your answer might change depending on the _language_ of the corpus used for training? Again, use your knowledge about how pretrained embeddings are typically trained to justify your answer.
5. Can you think of an alternative definition of co-occurrence capable of having a decisive impact on the kind(s) of information pretrained embeddings are likely to capture? Explain the rationale for your answer. For this question, you can imagine access to additional levels of linguistic information for the texts in your training corpus.
6. Reflect on your observations in exercises (1; cosine), (2; top-k), and (3; analogies). Can you explain what aspect of the model's training procedure might justify the observations you made?
7. Accepting that a certain embedding space contains information that is coherent with human assessment of lexical similarity, why should _cosine_ between two vectors in this space, as opposed to some other way to map two vectors to a single real number, happen to be useful?
8. Do you think the fact that the embeddings were pretrained actually made a difference for performance? Articulate reasons for and/or against.
9. Nothing stops us from representing words in a continuous space without using the specific GloVe parameters that we downloaded. We can randomly initialise a matrix with as many rows as words in our vocabulary and as many columns as we want for our representations, and then let our training algorithm update those parameters end-to-end. Do you expect this to work? Articulate reasons for and/or against.
10. Generally, when do you expect the _knowledge_ from pretraining to make a difference? If you want to collect experimental data to shape your thoughts, consider subsetting your training data. As you reduce the amount of available data, you might see that the recurrent model struggles, and this also depends on the kinds of word embeddings you use.
11. Coming up with a list of features to test is not necessarily obvious, and it is not really the job of statistical analysis. That is the job of the scientist. You need to formulate plausible ideas. Error analysis, intuition, and prior knowledge from the literature are the main tools. Once you have some thoughts, you can turn to statistical analysis to look for empirical support. What features would you like to test? Discuss some, explain why, and find ways to code them. It is okay to rely on external resources.
12. Now try to analyse performance differences in terms of these features. Do the empirical data support your intuitions? Sometimes you will want to iterate between this and the previous question. Did you find anything worth discussing? Does it open paths for future investigations?

## Project questions: Get to work

1. Find a word embedding model that is appropriate for your dataset. Think about the language and the kind of text you are working with. Find evidence that your choice is a good one.

   - Can you tokenize your texts in a way coherent with the definition of a token in the embedding model?
   - Does the model's vocabulary give enough coverage to the words in your texts?

2. Explore what your chosen word embedding model captures.

   - Is it good at representing similarities that are interesting for your chosen task?
   - Have you found task-specific evidence that it is better than another reasonable alternative?
   - Do you know about the limitations of this model?
   - Are any of its limitations particularly troubling for your task?

3. Experiment with the embed-and-pool approach.

   - What design choices have a meaningful impact on classification performance—for example, embedding size, architecture design, or optimisation parameters—if any?
   - Is this better than what you could achieve in Project 1? In other words, did pretrained embeddings add to your design?

4. Experiment with a recurrent encoder (GRU or LSTM).

   - What design choices have a meaningful impact on classification performance, if any?
   - Did you investigate the impact of data size and embedding parameters, such as whether the embeddings are pretrained, randomly initialized, fixed, or trainable?
   - Did you struggle with overfitting?
   - How far can this approach go? Are you able to improve meaningfully on embed-and-pool?

5. We make decisions under uncertainty all the time. Are you gathering enough information to substantiate your choices? Various things can lead to small differences in results, and these differences are not always consistent.

   - How did you structure your hyperparameter search?
   - Are you keeping an eye on experimental variance?

6. Experiment with error analysis and try to discover what characteristics of input texts predict performance differences across major design choices.

   - What analysis features did you come up with?
   - Which ones did you manage to test, and how did that go?
   - What would you prioritize in the future to improve your systems?

---

# Tutorial answers

> **Labeling convention:** **Official tutorial question** marks a question explicitly listed in `tutorial.ipynb`. **Official project task/question** marks a task or question explicitly asked in `project.ipynb`. Suggested exercises and explanatory prompts without an official label are not part of the formal question lists.

### Questions

1. **Official tutorial question 1: The pmf for `('good', 'day')` clearly changed, as did the pmf for `('day', 'good')`. Why is that?**

   The model was trained for ten SGD steps on the positive example `('good', 'day', 1)`. Each step updated both the `good` and `day` embeddings to increase their dot product, which raised the predicted co-occurrence probability from about 0.09 to 0.96. The reversed pair changed in exactly the same way because the dot product is symmetric:

   `embedding(good) · embedding(day) = embedding(day) · embedding(good)`

   Consequently, this model assigns the same PMF to both word orders.

2. **Official tutorial question 2: Not only those two pmfs changed, but also other pmfs changed. Which and why did they change?**

   Every displayed pair containing either `good` or `day` could change because those were the two embeddings updated during training:

   - `('good', 'bad')`: its positive probability changed slightly from about 0.03 to 0.04.
   - `('bad', 'day')`: its positive probability decreased from about 0.78 to 0.63.
   - `('day', 'another')`: its positive probability increased from about 0.57 to 0.86. 

   A pair's prediction depends on the dot product of its two embeddings, so changing one embedding changes its relationship with every other word vector. The probability may increase or decrease depending on the direction of the update. `('another', 'regular')` remained unchanged at about 0.93 because neither of its embeddings was updated.


3. **Official tutorial question 3: Do you think an embedding space for English might contain information about, for example, parts of speech (i.e., syntactic word categories like _noun_, _verb_, _adjective_ and _adverb_)? Use your knowledge about how pretrained embeddings are typically trained to justify your answer.**

   Yes. During training, the model learns from **target–context word pairs**.

   For example, from:

   > “The beautiful city attracts tourists.”

   The model may create pairs such as:

   ```scss
   (beautiful, city)
   (city, the)
   (city, attracts)
   (attracts, tourists)
   ```

   Other adjectives such as `large`, `modern`, and `old` also frequently occur before nouns. They therefore have similar training pairs and receive similar embeddings.

   The model is not explicitly told that a word is a noun, verb, or adjective. Part-of-speech information emerges because words with the same grammatical role tend to appear in similar contexts.

4. **Official tutorial question 4: Do you think your answer might change depending on the _language_ of the corpus used for training? Again, use your knowledge about how pretrained embeddings are typically trained to justify your answer.**

   Yes. Languages express grammatical information differently.

   English relies strongly on word order. For example:

   - “The dog bites the man.”
   - “The man bites the dog.”

   Changing the order changes the meaning and also changes the target–context pairs used during training.

   Other languages may use word endings or case markers to indicate grammatical roles, allowing more **flexible word order**. In those languages, embeddings may learn more grammatical information from word forms and less from word position.

5. **Official tutorial question 5: Can you think of an alternative definition of co-ocurrence capable of having a decisive impact on the kind(s) of information pretained embeddings are likely to capture? Explain the rationale for your answer. For this question you can imagine access to additional levels of linguistic information to be available for the texts in your training corpus.**

   Yes. Instead of defining co-occurrence as words appearing close together, we could define it using grammatical relationships.

   For example, in:

   > “The student reads a book.”

   A dependency-based model could create relationships such as:

   ```scss
   (student, subject-of-reads)
   (book, object-of-reads)
   ```


6. **Official tutorial question 6: Reflect on your observations in exercises (1; cosine), (2; top-k) and (3; analogies). Can you explain what aspect of the model's training procedure might justify the observations you made?**

   GloVe is trained from word–context co-occurrence statistics collected from a large corpus. Its objective makes dot products between word and context vectors reflect how often the corresponding words occur together. Consequently, words with similar co-occurrence profiles tend to be represented by vectors pointing in similar directions. This explains why semantically similar words such as `person` and `human` have high cosine similarity, and why a word such as `town` can appear among the nearest neighbours of `city`.

   The neighbours need not be synonyms. The training signal records **similarity of usage**, so it can place topical associates, grammatical variants, and even antonyms close together. For example, `hot` and `cold` can occur in almost identical contexts, while `burger` can be close to `king` because the phrase “Burger King” is frequent. Static embeddings also combine all meanings of a word into one vector, which can produce surprising neighbours for polysemous words.

   Some recurring relations in the corpus can be represented by approximately parallel offsets in the embedding space. This can make an analogy such as

   ```text
   king − man + woman ≈ queen
   ```

   work: the vector difference for one gender-related pair may resemble the difference for another pair. This structure is an emergent consequence of repeated co-occurrence patterns, however, rather than an explicitly learned logical rule, so analogies are approximate and do not always succeed.

   Finally, the model learns every regularity present in its corpus, including undesirable ones. Gendered results for words such as `professor` or `nurse` can therefore expose social stereotypes in the training text. Such results describe corpus associations, not objective facts.

7. **Official tutorial question 7: Accepting that a certain embedding space contains information that's coherent with human assessment of lexical similarity, why should _cosine_ between two vectors in this space, as opposed to some other way to map two vectors to a single real number, happen to be useful?**

   GloVe is trained with a dot-product-based objective, so its geometry is organized around dot products that encode co-occurrence information. Words with similar context profiles therefore tend to point in similar directions. Cosine similarity is the normalized dot product,

   $$
   \cos(\mathbf u,\mathbf v)=\frac{\mathbf u^\top\mathbf v}{\lVert\mathbf u\rVert\lVert\mathbf v\rVert},
   $$

   so it measures this directional alignment while removing the effect of vector magnitude. That normalization is helpful because vector norms can be influenced by factors such as word frequency and the amount of evidence available for a word, which are not necessarily the kind of lexical similarity we want to measure.

   For example, `u = [1, 2]` and `v = [10, 20]` have very different lengths but encode exactly the same direction, so their cosine similarity is `1`. Euclidean distance would treat them as far apart, while cosine regards their relative feature patterns as identical.

   Cosine is therefore a natural and empirically effective choice for these embeddings, but it is not guaranteed to be the only or universally best similarity measure. GloVe does not directly optimize human similarity judgments or cosine itself; another metric may work better for a different embedding model or downstream task. Its usefulness follows from the learned geometry and should ultimately be checked empirically.

# Text Classification Revisited

This section does not contain a formal **Questions** subsection. It contains one inline conceptual question and three explicitly marked suggested exercises.

## Inline conceptual question (not official): what bag-of-words limitation remains?

Dense pretrained embeddings improve the representation of individual words, but embed-and-pool still ignores word order and compositional structure. It gives “dog bites man” and “man bites dog” the same representation because both sentences contain the same word embeddings and addition or averaging is independent of order. Pretrained embeddings therefore improve **word representation**, but pooling does not solve the problem of combining words into a representation of sentence meaning.

## Suggested exercise 1: Embed and pool

The point of this exercise is to understand the complete embed-and-pool process:

- The tokenizer converts a text into token IDs.
- The embedding layer replaces every ID with its pretrained word vector.
- Sum or mean pooling combines the variable number of word vectors into one fixed-size text vector.
- Padding makes different-length sequences fit in one batch, but padding must not contribute to the sum or token count.
- Mean pooling divides by the number of real tokens, whereas sum pooling is more affected by document length.
- Pooling is simple and efficient, but it discards word order.

## Suggested exercise 2: Recurrent encoder

The point of this exercise is to understand how a recurrent encoder composes a sequence:

- It reads word embeddings one at a time and combines each one with a hidden state containing information from earlier positions.
- The same trainable update parameters are reused at every step, so the number of parameters does not depend on sentence length.
- The final hidden state is used as the fixed-size representation of the complete text.
- Because the computation is sequential, changing word order generally changes the representation. An RNN can therefore distinguish “dog bites man” from “man bites dog”.
- Padding positions must not update the hidden state; otherwise the result would depend on the amount of padding in the batch.
- A basic RNN demonstrates recurrence, but LSTMs and GRUs are normally preferred because ordinary RNNs suffer more from vanishing and exploding gradients.

## Suggested exercise 3: Bidirectional recurrent encoder

The point of this exercise is to understand bidirectionality:

- A normal recurrent encoder reads the sequence from left to right.
- A bidirectional encoder uses one recurrent network from left to right and another from right to left.
- Its text representation combines the final states from both directions, so it contains information gathered from both preceding and following context.
- Concatenating the two states makes the encoder output twice the size of a single directional state.
- Bidirectionality can provide a richer representation when the entire text is available, but it also increases the number of parameters and computation.

# Experiment

## Data

The Data subsection contains no explicit questions or suggested exercises. The main point is to understand the separation between training, validation, devtest, and test data. Training data is used to estimate parameters, validation folds are used to compare designs, devtest data is used for analysis, and the final test data should remain unseen until final evaluation. This separation prevents information from the test set from influencing model development.

## Training and cross-validation questions

1. **Official tutorial question 8: Do you think the fact that the embeddings were pretrained actually made a difference for performance? Articulate reasons for and/or against.**

   Pretraining probably helps because the embeddings already contain semantic and syntactic information learned from a much larger corpus. This is especially valuable for rare words and when the labeled classification dataset is small. It also reduces the amount of information that must be learned from the task labels alone.

   However, the tutorial's comparison between embed-and-pool and LSTM does not prove that pretraining caused the difference, because both models use pretrained embeddings. A fair test would compare the same architecture with pretrained and randomly initialized embeddings while keeping the embedding size, data, optimizer, and other settings fixed. The comparison should use multiple folds and random seeds so that random variation is not mistaken for an effect of pretraining.

2. **Official tutorial question 9: Can randomly initialized continuous word embeddings be learned end-to-end, and do you expect this to work?**

   Yes. Every word can begin with a random vector, and classification gradients can update those vectors along with the rest of the model. With enough labeled data, the embeddings can learn task-specific distinctions. For example, words that frequently occur in business articles can develop representations useful for predicting the business class.

   The disadvantage is that the embeddings begin without linguistic knowledge. Rare words receive few useful updates, the large trainable embedding matrix can overfit, and substantially more labeled data may be required. Pretrained embeddings provide a useful starting point; randomly initialized embeddings are most plausible when a large amount of representative, in-domain training data is available.

3. **Official tutorial question 10: When do you expect the knowledge from pretraining to make a difference?**

   Pretraining should matter most when labeled data is limited, many task words are rare, the pretrained vocabulary has good coverage, and the pretraining corpus resembles the task domain. It can also reduce overfitting because useful word representations do not have to be estimated entirely from the task data.

   It may matter less when there is abundant in-domain labeled data, the task depends on a small set of obvious keywords, or the pretrained corpus and vocabulary are poorly matched to the target data. A badly matched tokenizer can also remove much of the benefit by mapping many task words to the unknown token.

## Suggested exercise: study pretraining empirically

The point of the exercise is to test these claims rather than assume them. Compare pretrained and random embeddings while progressively reducing the amount of training data. It is also useful to compare frozen and trainable embeddings. Use the same architecture and evaluation procedure, and repeat the experiment across folds or random seeds. The expected pattern is that pretrained embeddings provide their largest advantage with less data, while randomly initialized embeddings may improve and possibly catch up as more task data becomes available.

The broader lesson from cross-validation is that model comparisons should include uncertainty. Individual folds and random initializations can produce different results, so distributions of scores are more informative than a single run or a single average.

# Analysis questions

1. **Official tutorial question 11: What features would you like to test, why would they be useful, and how could they be measured?**

   Useful features for AG News include:

   - **Text length:** The number of words or characters. Longer texts may provide more class evidence, but they may also be harder for a recurrent encoder to summarize.
   - **Unknown-word rate:** The proportion of words absent from the embedding vocabulary. A high rate means that potentially useful lexical information has been lost.
   - **Rare-word rate:** The proportion of words that occur infrequently in the training set. This can help determine where pretrained representations are most valuable.
   - **Named entities:** Counts of people, locations, organizations, teams, and products. These are useful because AG News categories are often indicated by particular kinds of entities.
   - **Numbers and symbols:** Counts of numbers, percentages, currency symbols, and score-like patterns. These can distinguish business figures, sports scores, and technology product versions.
   - **Readability or syntactic complexity:** Sentence length, reading-grade measures, or parse-based complexity. These features can test whether structurally complex inputs are more difficult for either encoder.
   - **Lexical diversity:** The number of distinct words relative to text length. Greater diversity may provide more evidence but can also introduce rare vocabulary.
   - **Predicted class:** This reveals whether a system performs better on some news categories than on others.
   - **Class ambiguity:** The presence of indicators associated with multiple classes. For example, an article about a technology company's finances may be difficult to distinguish as business or technology.

   The important lesson is that statistical analysis does not invent meaningful features. The researcher first proposes a plausible hypothesis using error inspection, linguistic knowledge, or prior work, and then tests whether the data supports it.

2. **Official tutorial question 12: Do the empirical data support your intuitions? Did you find anything worth discussing, and does it suggest future investigations?**

   This question cannot yet be answered empirically from the saved notebook because the complete analysis results are not present. It would be misleading to claim a finding without the fitted feature weights and their uncertainty intervals.

   Once the analysis has run, a feature weight near zero means there is little evidence that the feature predicts correctness. A positive weight means accuracy tends to increase as the feature increases, while a negative weight means the system tends to struggle as it increases. Wide intervals, or intervals that substantially overlap zero, indicate that the conclusion is uncertain. The same feature should also be compared across systems because it may affect embed-and-pool and LSTM differently.

   The results should lead to concrete follow-up hypotheses. If unknown-word rate predicts errors, investigate domain-specific or subword embeddings. If long texts particularly hurt the LSTM, investigate sequence length, regularization, hidden-state capacity, or alternative encoders. If one class is consistently difficult, inspect its confusion patterns and collect more class-specific evidence. If a proposed feature shows no reliable relationship, deprioritize it or replace it with a more task-relevant measurement.

   These relationships should not automatically be interpreted as causal. For example, longer texts might be easier because they contain more class-specific words, not because length itself causes correct predictions. Error analysis is therefore iterative: inspect errors, propose a feature, test it, examine uncertainty and confounders, and use the result to motivate the next experiment.

# Project 2: Get to work

## Official project task 1: Choosing a pretrained embedding model

### Official project question 1a: Can the texts be tokenized coherently with the embedding model?

Yes. The dataset is English and contains short, informal, first-person texts. Both candidate GloVe models use word-level vocabularies, so the texts are lowercased and split with a basic English word tokenizer. Punctuation is removed, but stopwords are retained because negation and other function words can be important for emotion. This procedure is coherent with the word-level units represented by GloVe.

### Official project question 1b: Does the vocabulary cover the dataset sufficiently?

Yes. Twitter GloVe covers 99.69% of training-token occurrences and 93.79% of distinct training word types. GloVe 6B covers 99.58% of token occurrences and 93.28% of word types. Twitter GloVe also has slightly better coverage on devtest and test: test-token coverage is 99.70%, compared with 99.57% for GloVe 6B. Almost 95% of test documents are completely covered by Twitter GloVe.

Most uncovered word types are extremely rare, so the lower type coverage is less concerning than it initially appears. Twitter GloVe also covers informal contractions and web-style vocabulary better than GloVe 6B. Of the word types appearing in test but never in training, 800 still have a Twitter-GloVe vector. This illustrates a major benefit of pretraining: unseen task words can still receive meaningful representations.

### Official project question 1c: Which embedding model was selected, and why?

Twitter GloVe was selected as the leading model because its Twitter training domain is closer to the informal emotion texts and its vocabulary coverage is slightly better. The selection is not based on a strong downstream performance difference: the controlled comparisons between Twitter GloVe and GloVe 6B were inconclusive. The choice is therefore supported mainly by domain fit and coverage, while downstream results show that both are reasonable alternatives.

## Official project task 2: What the embedding model captures

### Official project question 2a: Does the embedding space represent emotion-related similarity?

Partly. The cosine analysis used the same 30 emotion cue words in both embedding spaces. Similarities were moderate rather than close to one, showing that words associated with the same emotion do not form perfectly compact groups.

In Twitter GloVe, sadness and surprise were clearly cohesive, while anger and love were not more internally similar than they were to other emotions. GloVe 6B showed clearer cohesion for surprise, joy, fear, and love, while anger again lacked cohesion. The average within-versus-between class margin was almost identical for the two spaces, so this analysis did not establish that either embedding model represented the six emotions better overall.

The between-class structure was plausible. Anger and fear were highly similar in both spaces, while sadness and joy were the least similar pair. This is consistent with the distributional nature of GloVe: related or contrasting emotions can occur in similar situations and therefore receive similar vectors.

### Official project question 2b: Is Twitter GloVe better than a reasonable alternative?

There is no strong performance evidence that it is better than GloVe 6B. With frozen mean-pooled embeddings, Twitter's macro-F1 advantage was about 0.010, but the corrected 95% interval ranged from approximately -0.010 to 0.030. With trainable embeddings, the difference was about 0.009, with an interval from approximately -0.012 to 0.030. Both intervals include zero. Twitter won most individual folds, but the uncertainty is too large for a confident performance claim.

Twitter GloVe remains the preferred practical choice because of its domain match and slightly stronger coverage, not because the experiment proved that it has better emotion geometry or classification performance.

### Official project question 2c: What are its limitations, and are they troubling for this task?

Twitter GloVe is a static, word-level representation. Every occurrence of a word receives the same vector, so it cannot distinguish different meanings or context-dependent emotion. It cannot construct a useful vector from the spelling of an unseen word, so genuinely uncovered misspellings, creative forms, and rare words share the unknown representation. Its training corpus can also contain noise, stereotypes, and harmful associations.

These limitations are particularly relevant to emotion classification. Negation and contrast can reverse or shift an emotion, but an isolated static word vector does not represent this composition. Emotion words with opposite meanings can also be close because they occur in similar contexts. Finally, rare informal forms are common in user-written text, making the lack of subword modeling important even though overall vocabulary coverage is high.

## Official project task 3: Embed-and-pool experiments

### Official project question 3a: Which design choices affected performance?

Fine-tuning the embeddings had by far the largest measured effect. Trainable Twitter embeddings improved mean macro-F1 over frozen Twitter embeddings by approximately 0.409. The corrected interval, from about 0.385 to 0.434, excluded zero, and the trainable model won all nine paired folds. Frozen embeddings performed poorly, with mean macro-F1 around 0.35, whereas the trainable version reached approximately 0.76.

The following preliminary differences were inconclusive because their corrected intervals included zero:

- Twitter versus GloVe 6B, with either frozen or trainable embeddings.
- Mean versus sum pooling.
- Pretrained versus random trainable embeddings. Pretraining had an observed advantage of about 0.019 macro-F1 and won eight of nine folds, but its interval ranged from about -0.006 to 0.044.

The class-weighted and unweighted systems currently have exactly identical cached predictions. These are legacy cached results created before the current diagnostics, so this comparison should not be interpreted. It must be rerun under the current protocol before drawing a conclusion about class weighting.

Hyperparameter optimization did make a reliable difference. The selected configuration used two hidden layers of width 64, dropout 0.4, a learning rate of approximately 0.0015, batch size 64, 200-dimensional Twitter GloVe, and weight decay of 0.0001. On fresh split seeds, it improved macro-F1 over the untuned trainable-Twitter baseline by approximately 0.036, with a corrected interval from 0.030 to 0.042. It won all 15 paired measurements. The experiment did not isolate embedding dimension by itself, because the 200-dimensional embeddings were fixed during the search while other settings were optimized.

### Official project question 3b: Did embed-and-pool improve on Project 1?

Not meaningfully. The tuned embed-and-pool system obtained mean test macro-F1 of approximately 0.8101, compared with 0.8095 for the best Project 1 word-indicator logistic model. The difference of roughly 0.0006 is negligible, especially because the two projects used somewhat different training and evaluation protocols. The untuned embed-and-pool systems were worse, at approximately 0.77 macro-F1.

Therefore, pretrained embeddings alone did not clearly improve on the strong sparse Project 1 baseline. Their benefit became much clearer when combined with a compositional recurrent encoder.

## Official project task 4: Recurrent encoder experiments

The notebook contains an inconsistency about the primary LSTM. The written experimental plan declares the one-layer bidirectional LSTM as primary, while later code changes the primary variable to the two-layer bidirectional LSTM. The answers below distinguish the predeclared one-layer model from the best observed validation model rather than treating them as the same system.

### Official project question 4a: Which architecture choices mattered?

Bidirectionality did not produce a reliable improvement at one layer. The one-layer bidirectional model differed from the unidirectional model by approximately -0.0002 macro-F1, with a corrected interval from -0.018 to 0.018.

Adding a second bidirectional layer produced an observed improvement of approximately 0.0078, but its interval ranged from about -0.012 to 0.028. This difference is also inconclusive. The two-layer bidirectional model had the highest observed validation mean, approximately 0.855, but the evidence does not establish that depth itself caused a reliable improvement.

Fine-tuning the embeddings mattered substantially. The one-layer bidirectional LSTM improved over its frozen-embedding version by approximately 0.062 macro-F1. The interval, from about 0.040 to 0.084, excluded zero, and the trainable model won all nine folds.

### Official project question 4b: What was the effect of training-data size and pretrained embeddings?

The data-size experiment suggests that the LSTM needs enough labeled data before its additional capacity becomes useful. With only 580 training examples, embed-and-pool performed better. From 1,160 examples onward, the selected LSTM was better in this particular fold, and its advantage grew with data size. At 11,600 training examples, the LSTM reached approximately 0.856 macro-F1, compared with 0.771 for embed-and-pool.

This experiment used only one seed and fold, so the exact crossover point is uncertain. It supports a trend, not a precise threshold.

### Official project question 4c: Was overfitting a problem?

Yes. In the learning-curve experiment, training loss continued to decrease while validation loss eventually increased. Without word dropout, the final training loss fell to approximately 0.023 while validation loss rose to approximately 0.779, showing a large generalization gap. With word dropout, the final training loss was approximately 0.157 and validation loss approximately 0.592. Word dropout therefore reduced the severity of overfitting, although it did not eliminate it.

The best validation macro-F1 with word dropout occurred around epoch 16. Without word dropout, macro-F1 continued fluctuating and reached a similar maximum at the final epoch even though its validation loss had already worsened. This illustrates why the selected metric and early stopping rule matter.

### Official project question 4d: How far did the LSTM get, and did it improve meaningfully over embed-and-pool and Project 1?

Yes. The predeclared one-layer bidirectional LSTM improved validation macro-F1 over the equally untuned embed-and-pool reference by approximately 0.064, with an interval from about 0.051 to 0.077, and won all nine folds. On the test set it reached mean macro-F1 of approximately 0.840, compared with 0.770 for the embed-and-pool reference.

The validation-selected two-layer bidirectional LSTM reached mean test macro-F1 of approximately 0.849 and accuracy of 0.892. It was the strongest observed model, although its selection and the notebook's conflicting primary-model declarations must be reported transparently.

Compared with Project 1's test macro-F1 of 0.8095, the one-layer bidirectional LSTM improved by about 0.031. The improvement is large enough to be meaningful despite the protocol differences between projects. The recurrent model is substantially slower and more expensive, but its ability to model word order and composition appears valuable for emotion classification.

## Official project task 5: Decisions under uncertainty

### Official project question 5a: How was the hyperparameter search structured?

The experiment first used controlled comparisons to choose the broad embed-and-pool family: pooling method, embedding source, frozen versus trainable embeddings, random versus pretrained initialization, and loss weighting. A bounded Optuna search then optimized hidden width, dropout, learning rate, and batch size for trainable mean-pooled Twitter GloVe. Each trial was evaluated across all three folds of one tuning split rather than on a single fold.

The selected configuration was then tested on fresh three-fold splits from five unseen split seeds, producing 15 paired measurements. This confirmation step separated performance on the folds used for optimization from performance on new splits. The original test set was evaluated only after the design decisions were complete.

The LSTM study likewise used matched three-fold splits across three seeds, giving nine paired measurements for each architecture. Controlled pairs changed one major factor at a time, such as direction, depth, or embedding freezing.

### Official project question 5b: Was enough information gathered to account for experimental variance and uncertainty?

Yes. Results were reported as distributions over folds and seeds rather than as a single run. Paired comparisons aligned systems on the same seed and fold. Corrected resampled intervals and tests were used because cross-validation training sets overlap and ordinary independent-sample tests would be overconfident.

The strongest confirmed effects were:

- Fine-tuning versus freezing embeddings.
- The optimized embed-and-pool configuration versus its untuned baseline.
- Trainable LSTM embeddings versus frozen embeddings.
- The LSTM versus the matched embed-and-pool reference.

Differences involving Twitter versus GloVe 6B, mean versus sum pooling, pretraining versus random initialization, bidirectionality, and LSTM depth remained uncertain because their intervals included zero. These should be described as inconclusive rather than as evidence of no effect.

## Official project task 6: Error analysis

### Official project question 6a: Which features were tested, and how were they chosen and measured?

The analysis considered text length, log length, negation, contrast words, intensifiers, unknown-word rate, rare-word rate, the number of lexical cues for the gold class, cues for other classes, cue conflict, whether any cue was present, and whether the first cue occurred early. Predicted-class indicators were also included to expose class-specific performance differences.

The cue lexicon was derived only from the current training data, preventing devtest labels from influencing feature construction. Length and log length were highly correlated, so only one should be retained in the same regression. Presence of a cue was also highly correlated with the number of gold cues. Cue conflict occurred in only six of 600 items, and only 25 texts contained an unknown word, so effects for those features are weakly identified and should be interpreted cautiously.

### Official project question 6b: What differed between systems, and did the hypotheses hold?

The clearest system-specific result was that the two-layer LSTM's advantage over embed-and-pool was larger on texts containing negation and contrast. The paired interaction was approximately 0.079 for negation and 0.097 for contrast, and both bootstrap intervals excluded zero. The LSTM advantage was also larger when an explicit lexical cue was present. Intensification and early cues showed suggestive but uncertain differences because their intervals touched or crossed zero.

The hypothesis that bidirectionality would particularly help with early cues was not convincingly supported. The bidirectional-minus-unidirectional interaction was positive, approximately 0.021, but its interval essentially touched zero. None of the other bidirectional feature interactions gave a clear separation.

Rare-word rate was negatively associated with correctness for all major systems in the BDA model. Cues from non-gold classes were also strongly negatively associated with correctness, which is consistent with misleading emotional evidence causing errors. Gold-class cues generally helped the LSTMs, while the embed-and-pool reference showed a negative gold-cue weight after controlling for the other variables. Longer texts tended to hurt the pooled models more strongly; the selected LSTM showed a relative advantage on long texts in the separate item-bootstrap analysis.

The analysis did not show that unknown words hurt Twitter GloVe more than GloVe 6B. Unknown words were very rare, producing wide uncertainty. Likewise, the Twitter-versus-GloVe feature interactions were generally inconclusive.

The weighted-versus-unweighted feature analysis is not interpretable because the two cached systems currently make identical predictions. That experiment must be rerun before discussing class-specific effects of loss weighting.

The BDA sampler produced zero divergences, but its maximum R-hat was 1.0106, just above the notebook's warning threshold. The posterior patterns are useful diagnostics, but this slight convergence concern and the repeated observations per item mean that the intervals should not be treated as perfectly calibrated.

### Official project question 6c: What did shared-error inspection reveal about ambiguity and possible label noise?

Only three devtest items were misclassified by every analyzed system. Item 440, “no description,” has the gold label anger but contains almost no usable evidence and is the strongest candidate for a noisy or unusable example. Item 314 contains love, hate, and devastated in a contrastive sentence; its love label is plausible, but the text contains strong evidence for multiple emotions. Item 276 is labeled joy but has no direct emotional cue, so the label is difficult to recover from the remaining text. The latter two look more ambiguous than clearly mislabeled.

### Official project question 6d: What should be prioritized in future work?

The first priority is to make the experimental record internally consistent: rerun the legacy weighted-loss comparison, choose one primary LSTM policy, and execute the notebook cleanly from top to bottom.

For modeling, useful future directions are:

- Subword-aware representations for rare, misspelled, and unseen forms.
- Attention or pooling over all LSTM states so emotion evidence distributed through a text is not compressed into only the final state.
- Contextual embeddings that distinguish different meanings and uses of the same word.
- More systematic handling of ambiguous or noisy labels, including manual audits and robust training objectives.
- A larger repeated data-size study to determine more reliably when the recurrent encoder begins to outperform pooling.

The devtest analysis is diagnostic. These observations should motivate future experiments, not be used to change the already evaluated systems and then report performance on the same devtest set.
