# DISCRETA — Final investigation of the Moroccan performance gap

## Executive summary

**The evidence points primarily to limitations in how the word-level BiLSTM generalizes to unfamiliar names and contexts.** The CRF achieved a Moroccan micro F1 of **0.7805**, compared with **0.4162** for the BiLSTM. The same BiLSTM reached **0.8326** on WikiNEuRal test.

The investigation found no evidence of Moroccan-specific CRF training, evaluation leakage, unequal Moroccan reference data or an implementation error that explains the gap. The strongest evidence comes from comparing the models on the same unfamiliar names.

| Finding | Result |
|---|---:|
| Training sentences in the documented shared partition | 100,000 |
| Moroccan sentences overlapping training | 0 |
| WikiNEuRal test token OOV rate | 3.21% |
| Moroccan token OOV rate | 11.43% |
| Moroccan entity-token OOV rate | 41.08% |
| Moroccan person-token OOV rate | 63.16% |
| Moroccan PER mentions containing unknown tokens | 34/36 |
| BiLSTM recall on these mentions | 6/34 (17.65%) |
| CRF recall on the same mentions | 33/34 (97.06%) |
| BiLSTM recall on completely unknown person names | 0/12 |
| CRF recall on completely unknown person names | 11/12 |

**Evidence boundary.** The original CRF weights and prediction JSONL were unavailable. The saved outputs of the [Moroccan evaluation notebook](../../notebooks/03_jeu_marocain.ipynb) made it possible to reconstruct entity spans and independently confirm the recorded scores. The original CRF was not run again. Throughout this report, *unknown* means absent from the official BiLSTM vocabulary, even in comparisons involving the CRF.

The selected model was `random_d05`, dropout 0.5, epoch 7, from `20261227T163913Z-699c25bc`. Selection used validation micro F1 alone, with **0.8226** versus **0.8209** for dropout 0.3. See the [comparison and reproduction instructions](comparaison_crf.md).

## 1. Training partition fairness

### 1.1 Shared training data

The available implementation, configuration and dataset artifacts support the conclusion that both models trained exclusively on the same fixed bilingual WikiNEuRal selection.

| Property | CRF | BiLSTM |
|---|---|---|
| Corpus | WikiNEuRal | WikiNEuRal |
| French sentences | 50,000 | 50,000 |
| English sentences | 50,000 | 50,000 |
| Total sentences | 100,000 | 100,000 |
| Fixed indices | `data/indices_train.json` | Same file |
| Shared preprocessing | Yes | Yes |
| Moroccan training records | None identified | None |
| Hyperparameter selection | Validation | Validation |

The [CRF training script](../../crf/entrainer_crf.py#L45-L66) calls `charger_partition("train")` and passes each sentence's features and tags to the trainer. The [saved CRF configuration](../crf/c2_0.1_config.json) records `phrases_train = 100000`, `sous_ensemble = 0`, `c1 = 0.1` and `c2 = 0.1`.

The BiLSTM [training record loader](../../discreta/training/prepare.py#L53-L67) checks the fixed indices and source order. Its [partition adapter](../../discreta/data/partitions.py#L20-L46) calls the same [shared loader](../../discreta/donnees.py#L101-L126). The [trainer](../../discreta/training/trainer.py#L111-L145) uses separate training and validation loaders.

The ordered training records were reconstructed in memory from the local corpus. The SHA-256 fingerprint of their IDs, language codes, tokens and annotations exactly matched the Colab training record.

```text
1f2d3006581526e043e163aff9749ceac53776037bb557fcf8b6ed6802c400d3
```

The Git object for the fixed indices is identical between the original CRF commit and the investigated repository. The current corpus checksums, vocabulary fingerprint and ordered validation fingerprint also matched the recorded artifacts.

### 1.2 Remaining uncertainty

The historical CRF download mechanism referenced WikiNEuRal's `master` branch. The BiLSTM recorded the pinned revision `d2e28c770cba2b285e742529ae18ed849e336c65`. The original CRF run did not supply raw corpus checksums or an ordered training fingerprint. The common selection is well supported, but byte-for-byte identity of the historical CRF training data cannot be independently established.

## 2. Did the CRF receive Moroccan-specific advantages?

### 2.1 Training data and resources

The training script, feature implementation, saved configuration, experiment reports and Git history show no evidence of additional Moroccan training sentences, fine-tuning, local name or city dictionaries, organization lists, hard-coded Moroccan names, special training tokenization, prediction corrections or regex-assisted CRF predictions.

The [CRF evaluation loop](../../crf/entrainer_crf.py#L68-L81) handles Morocco separately from training. The CRF baseline was committed in `ba1601c`, before the Moroccan dataset was introduced in `6a285bb`. The feature implementation remained unchanged between those commits and the investigated repository.

### 2.2 General-purpose lexical features

The [CRF feature extractor](../../crf/caracteristiques.py#L11-L66) supplies information that the current BiLSTM does not explicitly receive.

| Information | CRF | Word-level BiLSTM |
|---|---|---|
| Word identity | Lowercase lexical feature | Case-sensitive word ID |
| Initial capital and all-uppercase flags | Yes | No explicit flags |
| Word shape and length | Yes | No explicit features |
| Two- and three-character prefixes and suffixes | Yes | No |
| Digit, hyphen and apostrophe indicators | Yes | No |
| Neighboring words | Explicit features at distances 1 and 2 | Recurrent context |
| Neighboring capitalization | Yes | No explicit feature |
| Learned BIO transitions | Yes | No explicit transition layer |

For example, the CRF computes `"mot=" + bas`, `"suf3=" + bas[-3:]`, `"pre3=" + bas[:3]` and `"forme=" + forme(mot)`. It adds `majuscule_initiale` when `mot[:1].isupper()` is true. These features remain available for unseen words. This is a legitimate architectural difference. It does not require privileged access to the Moroccan evaluation data.

## 3. Moroccan evaluation data leakage

### 3.1 Sentence-level checks

| Comparison | Exact sentence matches | Normalized matches |
|---|---:|---:|
| Morocco vs training | 0 | 0 |
| Morocco vs validation | 0 | 0 |
| Morocco vs test | 0 | 0 |

The normalized comparison used [`forme_simple()`](../../discreta/donnees.py#L77-L79), which removes differences involving case, punctuation and digits. No complete Moroccan sentence appeared as a contiguous, case-insensitive token subsequence inside a longer training sentence either. These checks cannot exclude arbitrary semantic paraphrases.

### 3.2 Entity-level overlap

For each gold mention, the check looked for a complete training entity with identical tokens and the same type.

| Type | Moroccan occurrences | Previously observed as the same entity type |
|---|---:|---:|
| PER | 36 | 0 |
| LOC | 34 | 22 |
| ORG | 32 | 0 |
| MISC | 1 | 1 |
| **Total** | **103** | **23** |

Individual words naturally occur in Wikipedia. For example, `Mehdi` occurs three times in training as part of person names. It was never observed as a standalone PER span. Lexical overlap of this kind does not establish leakage.

### 3.3 Vocabulary leakage

| Property | Verified value |
|---|---:|
| Training token occurrences | 2,475,920 |
| Unique ordinary training tokens | 138,111 |
| Special tokens | 2 |
| Official vocabulary size | 138,113 |
| Minimum frequency | 1 |
| Training tokens encoded as UNK | 0 |

The stored frequency table matched the independently counted training frequencies exactly. Ordinary IDs followed descending frequency and alphabetical order for ties. The checks found no indication of vocabulary contamination. See [vocabulary construction](../../discreta/data/vocabulary.py#L44-L94) and [training-only preparation](../../discreta/training/prepare.py#L70-L105).

## 4. Evaluation record and protocol equivalence

### 4.1 Recovery of CRF predictions

The original `resultats/crf/c2_0.1_maroc_predictions.jsonl` was unavailable. The **Phrase par phrase** section of [notebook 03](../../notebooks/03_jeu_marocain.ipynb) displays all references and, for sentences with errors, the CRF's predicted entity spans. For sentences marked `juste`, the displayed evaluation establishes that the extracted spans matched the reference. These outputs were parsed in memory.

| Check | Result |
|---|---:|
| Moroccan sentences recovered | 70/70 |
| French sentences | 35/35 |
| English sentences | 35/35 |
| Reference token sequences match | 70/70 |
| Reference annotation sequences match | 70/70 |
| Sentence order matches | 70/70 |
| Reconstructed scores match saved global and per-language dictionaries | Yes |

The reconstructed entity spans reproduce the complete [CRF score file](../crf/c2_0.1_maroc_scores.json). This verifies the recorded entity-level results. The display cannot recover every original raw BIO tag, including invalid tags that produced no span.

### 4.2 Strict IOB2 protocol

The evaluator at commit `6a285bb` used `OPTS = {"mode": "strict", "scheme": IOB2}` on raw predictions. The [BiLSTM evaluation](../../discreta/training/evaluate.py#L50-L54) explicitly calls `scores_par_langue(examples, predictions, reparer=False)`. The [current shared evaluator](../../analyse/metriques.py#L14-L49) defaults to repair, so reproducing the historical protocol requires the explicit flag.

Enabling or disabling shared gold-label repair produced identical Moroccan annotations. The two models' reported results are comparable at entity level.

## 5. BiLSTM out-of-vocabulary analysis

A token is out of vocabulary (OOV) when its official vocabulary lookup returns `UNK_ID = 1`. Rates count token occurrences, preserving case, punctuation and shared preprocessing. Each gold entity category combines its `B-` and `I-` tokens. Padding is excluded.

### 5.1 Global OOV rates

| Dataset | Total tokens | Unknown tokens | OOV rate |
|---|---:|---:|---:|
| WikiNEuRal test | 572,655 | 18,364 | 3.21% |
| Morocco | 901 | 103 | **11.43%** |

The Moroccan global OOV rate is about **3.56 times** the WikiNEuRal test rate.

### 5.2 OOV rates by language

| Dataset | Language | Total tokens | Unknown | OOV rate |
|---|---|---:|---:|---:|
| WikiNEuRal test | French | 305,500 | 8,680 | 2.84% |
| WikiNEuRal test | English | 267,155 | 9,684 | 3.62% |
| Morocco | French | 464 | 52 | 11.21% |
| Morocco | English | 437 | 51 | 11.67% |

### 5.3 OOV rates by gold entity type

| Gold token category | WikiNEuRal test | Morocco |
|---|---:|---:|
| Outside entities (`O`) | 9,335/499,201 (1.87%) | 27/716 (3.77%) |
| PER | 4,115/21,650 (19.01%) | 48/76 (63.16%) |
| LOC | 2,355/20,706 (11.37%) | 10/36 (27.78%) |
| ORG | 988/14,994 (6.59%) | 18/72 (25.00%) |
| MISC | 1,571/16,104 (9.76%) | 0/1 (0.00%) |
| **All entity tokens** | **9,029/73,454 (12.29%)** | **76/185 (41.08%)** |

Unknown words concentrate in the tokens needed to identify sensitive information. The Moroccan MISC category has only one occurrence, so its OOV rate conveys little about generalization.

### 5.4 OOV rates by language and entity type

| Dataset | Language | PER | LOC | ORG | MISC |
|---|---|---:|---:|---:|---:|
| WikiNEuRal test | FR | 18.26% | 9.47% | 4.17% | 7.34% |
| WikiNEuRal test | EN | 20.02% | 14.38% | 7.90% | 11.48% |
| Morocco | FR | 63.16% | 11.11% | 27.78% | — |
| Morocco | EN | 63.16% | 44.44% | 22.22% | 0.00% |

The dash denotes no gold tokens. English spellings such as `Tetouan`, `Fez` and `Meknes` illustrate why surface-form coverage may matter for English location recall.

## 6. Moroccan PER recall

### 6.1 Known and unknown person mentions

A fully known mention contains only vocabulary tokens. A partially unknown mention mixes known and unknown tokens. Every token of a fully unknown mention maps to `<UNK>`. The same grouping, based on the BiLSTM vocabulary, applies to both models.

| Vocabulary coverage | Mentions | Correct BiLSTM | BiLSTM recall | Correct CRF | CRF recall |
|---|---:|---:|---:|---:|---:|
| Fully known | 2 | 2 | 100.00% | 2 | 100.00% |
| Partially unknown | 22 | 6 | 27.27% | 22 | 100.00% |
| Fully unknown | 12 | 0 | 0.00% | 11 | 91.67% |
| **At least one unknown token** | **34** | **6** | **17.65%** | **33** | **97.06%** |
| **All PER mentions** | **36** | **8** | **22.22%** | **35** | **97.22%** |

The fourth row combines the partially and fully unknown groups. **94.44%** of Moroccan person mentions contain an unknown token. Every one of the 34 multi-token mentions has an unknown final token. The two fully known mentions both refer to `Mehdi`, once in each language. Their 100% recall should be interpreted cautiously.

### 6.2 Comparison with WikiNEuRal test

| PER vocabulary coverage | BiLSTM recall on WikiNEuRal test | BiLSTM recall on Morocco |
|---|---:|---:|
| Fully known | 7,039/7,840 (89.78%) | 100.00% |
| Partially unknown | 2,224/2,610 (85.21%) | 27.27% |
| Fully unknown | 246/983 (25.03%) | 0.00% |
| At least one unknown | 2,470/3,593 (68.74%) | 17.65% |
| Overall | 9,509/11,433 (83.17%) | 22.22% |

The BiLSTM already struggles with completely unknown names on WikiNEuRal. The Moroccan dataset exposes this weakness much more frequently. OOV frequency alone does not explain the full decline.

### 6.3 Comparison at the same name structure

The analysis restricted both datasets to two-token person names in which the first token is known, the second unknown and both have the CRF's typical capitalized `Xx Xx` shape.

| Dataset | Correct | Total | Recall |
|---|---:|---:|---:|
| WikiNEuRal test | 1,669 | 1,822 | 91.60% |
| Morocco | 4 | 18 | 22.22% |

Even with the same broad name structure and unknown-token pattern, performance differs substantially. In Morocco, 16 of these 18 mentions begin with a token that appeared at most ten times during training. First-name frequency, surrounding vocabulary, sentence structure and the shift from encyclopedic to professional language may all contribute. This comparison does not isolate their individual effects.

## 7. Why the CRF may generalize better to unfamiliar names

### 7.1 Information lost at the unknown-token lookup

The [vocabulary lookup](../../discreta/data/vocabulary.py#L116-L126) returns `self._token_to_id.get(token, UNK_ID)`.

| Original name | BiLSTM input representation |
|---|---|
| Salma Idrissi | `Salma <UNK>` |
| Youssef Benjelloun | `Youssef <UNK>` |
| Imane Chraibi | `<UNK> <UNK>` |
| Khadija Alaoui | `<UNK> <UNK>` |
| Sanae Belkadi | `<UNK> <UNK>` |
| Ayoub Sbai | `<UNK> <UNK>` |

A shared unknown-token embedding cannot directly distinguish capitalization, character composition, affixes, word length or surname-like spelling. The BiLSTM must infer the label from the remaining context. The CRF retains surface features for unseen words.

### 7.2 Training exposure of the unknown-token embedding

The vocabulary uses `min_freq=1`, so every ordinary training word has its own ID. Of **2,475,920 training token occurrences, zero mapped to UNK**. The [dataset](../../discreta/data/dataset.py#L110-L120) encodes the original tokens. The [model](../../discreta/models/bilstm.py#L29-L57) applies dropout after the encoder. There is no word dropout replacing training inputs with `<UNK>`.

The randomly initialized UNK embedding therefore received no direct training examples through ordinary token lookup. Of the 138,113 embedding rows in the two final checkpoints, exactly two were identical across both runs.

- Row 0 is `<PAD>`.
- Row 1 is `<UNK>`.

This is consistent with the absence of updates to the unknown-token row. The original Colab initialization tensors were not saved separately, so a byte-for-byte comparison against the original UNK row was unavailable. The absence of UNK inputs is directly verified independently of that comparison.

### 7.3 Transferable structure learned by the CRF

The [saved CRF weight inspection](../crf/c2_0.1_inspection.md) reports `B-PER → I-PER` as the strongest favorable transition, with weight **+11.17**.

| Type | Two-token training entities with shape `Xx Xx` |
|---|---:|
| PER | 33,071 |
| LOC | 7,590 |
| ORG | 4,053 |
| MISC | 4,017 |

Approximately **67.86%** of these annotated two-token entities are people. The Moroccan dataset contains 30 person mentions of this shape. Capitalization features and learned label transitions plausibly help the CRF recover unfamiliar names. The same bias could also explain some organizations being classified as people. The counts do not measure the causal effect of a specific feature.

## 8. Moroccan prediction errors

### 8.1 Strict entity counts

| Metric | CRF | BiLSTM |
|---|---:|---:|
| Gold entities | 103 | 103 |
| Predicted entities | 102 | 94 |
| True positives | 80 | 41 |
| False positives | 22 | 53 |
| False negatives | 23 | 62 |
| Precision | 0.7843 | 0.4362 |
| Recall | 0.7767 | 0.3981 |
| Micro F1 | **0.7805** | **0.4162** |

The BiLSTM loses both precision and recall. Strict scoring requires exact boundaries and type.

### 8.2 Error categories

The [shared error classifier](../../analyse/erreurs_par_langue.py#L23-L60) assigns each gold entity its closest overlapping prediction, favoring identical boundaries and then identical types. It also separately counts predictions overlapping no gold entity.

| Error category | CRF | BiLSTM |
|---|---:|---:|
| Exactly correct entity | 80 | 41 |
| Completely missed entity | 0 | 23 |
| Incorrect type, correct boundaries | 15 | 10 |
| Incorrect boundaries, correct type | 4 | 15 |
| Incorrect type and boundaries | 4 | 14 |
| Spurious detection with no gold overlap | 2 | 16 |

The first five rows partition the 103 gold mentions. A wrong type or boundary can contribute both a false positive and a false negative in strict scoring. This explains why the final row differs from the overall false-positive counts. Every Moroccan gold entity had some overlap with a CRF prediction. The BiLSTM completely missed 23.

### 8.3 BiLSTM errors by gold type

| Type | Gold | Correct | Missed | Wrong type | Boundary error | Type + boundary |
|---|---:|---:|---:|---:|---:|---:|
| PER | 36 | 8 | 11 | 1 | 9 | 7 |
| LOC | 34 | 23 | 9 | 0 | 2 | 0 |
| ORG | 32 | 10 | 2 | 9 | 4 | 7 |
| MISC | 1 | 0 | 1 | 0 | 0 | 0 |
| **Total** | **103** | **41** | **23** | **10** | **15** | **14** |

| Entity type | CRF recall | BiLSTM recall | Additional correct CRF entities |
|---|---:|---:|---:|
| PER | 97.22% | 22.22% | 27 |
| LOC | 91.18% | 67.65% | 8 |
| ORG | 40.62% | 31.25% | 3 |
| MISC | 100.00% | 0.00% | 1 |

The CRF recovers 39 more entities overall. **Person recognition accounts for 27/39, or 69.23%, of the difference in true-positive counts.**

### 8.4 Examples from the recorded predictions

| Gold entity | BiLSTM prediction | CRF prediction |
|---|---|---|
| Salma Idrissi — PER | Salma — PER | Salma Idrissi — PER |
| Youssef Benjelloun — PER | Youssef — PER | Youssef Benjelloun — PER |
| Imane Chraibi — PER | Missed | Imane Chraibi — PER |
| Sanae Belkadi — PER | Missed | Sanae Belkadi — PER |
| Ayoub Sbai — PER | Missed | Ayoub Sbai — PER |
| Nadia Berrada — PER | Correct | Correct |
| Leila Bennani — PER | Correct | Correct |
| Atlas Conseil — ORG, French | Correct | Atlas Conseil — PER |

The BiLSTM frequently recognizes the known first name and fails to extend its prediction to the unknown surname. That surname remains visible after masking.

### 8.5 Paired comparison

| Exact outcome on each gold mention | Occurrences |
|---|---:|
| Both correct | 38 |
| Only CRF correct | 42 |
| Only BiLSTM correct | 3 |
| Neither correct | 20 |

| BiLSTM vocabulary coverage | CRF correct / total | CRF recall | BiLSTM correct / total | BiLSTM recall |
|---|---:|---:|---:|---:|
| At least one unknown token | 48/57 | 84.21% | 14/57 | 24.56% |
| Fully known | 32/46 | 69.57% | 27/46 | 58.70% |

Of the 39 additional true positives for the CRF, **34 occur among entities containing unknown tokens (87.18%)**. This is a descriptive breakdown of the difference in counts. It does not establish what fraction of the F1 difference a particular change to the model would remove.

## 9. Invalid BIO transitions

### 9.1 Observed transitions

The BiLSTM uses an independent linear classifier at each token position. It can produce invalid IOB2 sequences.

| Invalid transition in Morocco | Occurrences |
|---|---:|
| `B-ORG → I-PER` | 4 |
| `B-LOC → I-PER` | 2 |
| `B-PER → I-LOC` | 1 |
| `O → I-ORG` | 1 |
| `O → I-PER` | 1 |
| **Total** | **9** |

| Dataset | Invalid predicted transitions | Sentences affected |
|---|---:|---:|
| WikiNEuRal test | 1,434 | 1,285/24,275 (5.29%) |
| Morocco | 9 | 9/70 (12.86%) |

For the French mention `Karim Ouazzani`, the reference is `B-PER I-PER`. The prediction is `B-PER I-LOC`. Strict IOB2 extraction keeps only the initial PER segment.

### 9.2 In-memory repair diagnostic

| Protocol | Micro F1 | PER recall |
|---|---:|---:|
| Official raw predictions | **0.4162** | 0.2222 |
| Diagnostic BIO repair | 0.3981 | 0.2222 |

Applying the existing repair function in memory reduced micro F1 and left person recall unchanged. The official predictions and evaluation files were preserved. Invalid transitions contribute to errors, but simple repair does not explain or recover the principal gap. Keep `reparer=False` for the official comparison.

## 10. Domain shift beyond vocabulary coverage

| Property | WikiNEuRal test | Moroccan dataset |
|---|---|---|
| Domain | Wikipedia | Professional correspondence and reports |
| Sentences | 24,275 | 70 |
| Entity occurrences | 41,846 | 103 |
| Sentences without entities | 0 | 28 |
| Percentage without entities | 0% | 40% |
| Token OOV rate | 3.21% | 11.43% |
| PER mentions containing OOV tokens | 31.43% | 94.44% |

Every one of the 100,000 training sentences contains at least one entity. In contrast, 28 Moroccan sentences contain none. See the [dataset construction report](../../rapport/04_generalisation_maroc.md#L3-L21).

| Model | Entity-free sentences with a false detection | Rate |
|---|---:|---:|
| CRF | 2/28 | 7.14% |
| BiLSTM | 9/28 | 32.14% |

BiLSTM false detections include `Merci` as ORG, `demain` as LOC, `Please` as MISC, `tomorrow` as LOC and `courriel` as MISC. These findings suggest that contextual associations learned from Wikipedia transfer poorly to ordinary correspondence. The specific contribution of training without entity-free sentences remains unmeasured.

## 11. BiLSTM implementation audit

### 11.1 Architecture

The selected model uses 138,113 vocabulary entries, trainable randomly initialized 100-dimensional embeddings, one bidirectional LSTM layer with 128 units per direction, output dropout of 0.5 during training and a linear classifier from 256 features to 9 raw BIO logits.

The [model](../../discreta/models/bilstm.py#L29-L57), [packed encoder](../../discreta/models/encoder.py#L17-L58) and [embedding builder](../../discreta/models/embeddings.py#L47-L50) match the approved configuration. This variant has no character encoder, subword input, external pretrained embedding or structured CRF decoder.

### 11.2 Pipeline checks

| Check | Finding |
|---|---|
| Vocabulary fingerprint and token IDs | Match the official mapping and training frequency order |
| BIO mapping | Matches the nine recorded label IDs |
| Padding and unknown tokens | Distinct IDs, PAD = 0 and UNK = 1. The PAD vector has zero norm |
| Selected checkpoint and deployment | Selected epoch and checksums verified. Every deployed tensor matches the checkpoint |
| Dropout during inference | Disabled in evaluation mode |
| Padding, batch ordering and packed lengths | No discrepancies in independent inference checks |
| Token and prediction alignment | One prediction per source token in order |
| Vocabulary mutation during evaluation | No evidence detected |
| Automatic prediction repair | Disabled for official scoring |
| Retokenization during scoring | None. The shared loader supplies prepared tokens |
| Training-only evaluator imports at inference | None detected |

Relevant code includes [label mapping](../../discreta/data/labels.py), [loss and decoding](../../discreta/training/epochs.py#L29-L96), [inference and safe weight loading](../../discreta/inference.py#L24-L79) and [partition evaluation](../../discreta/training/evaluate.py#L16-L63).

### 11.3 Independent inference checks

| Batch size | Moroccan prediction sequences identical to saved results |
|---|---:|
| 1 | 70/70 |
| 7 | 70/70 |
| 32 | 70/70 |
| 70 | 70/70 |

A separate forward pass used the selected checkpoint's embedding, LSTM and classifier directly on individual unpadded sentences, bypassing the packing and prediction wrappers. **All 70/70 sequences matched.** These checks weigh against an implementation error in packing, padding, ordering or the prediction wrapper.

### 11.4 API tokenizer differences

| Language | Sentences with different tokenization |
|---|---:|
| French | 11/35 |
| English | 4/35 |
| Total | 15/70 |

The [API tokenizer](../../discreta/tokenizer.py) and the [Moroccan dataset construction script](../../scripts/construire_jeu_maroc.py#L17-L23) handle some apostrophes, contractions and compounds differently. This matters for application behavior. Both official evaluations used prepared corpus tokens directly, so these differences do not explain the reported gap.

### 11.5 Reproducibility observation

The Colab experiments record identical initial-weight fingerprints. A fresh local CPU initialization with seed 42 produced a different full initialization fingerprint from Colab. This limits exact cross-environment reproduction of initialization. The deployed tensors still match the selected checkpoint, and inference reproduces the saved predictions. The initialization difference provides no evidence of a defect in the deployed model.

## 12. Implications for anonymization

A type error can still leave an entire name covered when the application masks PER, ORG and LOC together. A partial name prediction can expose identifying information. The following diagnostic measures token coverage of gold person mentions by those three predicted categories before any regex processing.

| Coverage of gold PER mentions | Count | Percentage |
|---|---:|---:|
| Fully covered | 9 | 25.00% |
| Partially covered | 16 | 44.44% |
| Completely uncovered | 11 | 30.56% |

For example, the original sentence was `Salma Idrissi travaille chez Atlas Conseil à Tétouan.` The observed BiLSTM-based masking produced `[PER] Idrissi travaille chez [ORG] à Tétouan.` Both the surname and city remain visible.

Human verification is necessary for assisted anonymization, particularly on Moroccan professional documents. The coverage diagnostic is distinct from an end-to-end evaluation of the application.

## 13. Evidence, explanations and remaining uncertainties

### 13.1 Verified findings

- The documented training pipelines use the same fixed WikiNEuRal indices. No Moroccan-specific training mechanism or sentence overlap was detected.
- All 70 displayed Moroccan references agree in tokens, annotations and order. Rescoring the reconstructed CRF spans reproduces its recorded strict entity scores.
- The training vocabulary includes every observed training token. No training occurrence mapped to UNK.
- Of 36 Moroccan person mentions, 34 contain unknown tokens. The BiLSTM recovered none of the 12 fully unknown mentions. The CRF recovered 11 of them.
- The BiLSTM has more boundary errors and completely missed entities. Simple BIO repair did not improve person recall.
- Independent inference reproduced all saved Moroccan sequences.

### 13.2 Plausible explanations

| Explanation | Strength of observational support |
|---|---|
| Inadequate representation of unseen words | Very strong |
| Absence of character and subword information | Very strong |
| CRF capitalization and word-shape features | Strong |
| Training-to-evaluation domain shift | Strong |
| Limited exposure to unfamiliar Moroccan names | Strong |
| Learned CRF label transitions | Strong |
| Absence of entity-free training sentences | Strong |
| Invalid BIO transitions from independent token classification | Secondary contributor |

These judgments describe the available evidence. Controlled experiments would be needed to estimate each mechanism's causal contribution.

### 13.3 What remains unverified

- The historical CRF training corpus checksum, independent CRF training or model execution, and every original raw CRF BIO transition.
- Whether anyone conducted undocumented experiments outside the repository.
- The individual effect of each CRF feature and the potential gains from fastText or a BiLSTM-CRF.
- Transfer to the wider population of Moroccan documents. The 70 sentences form 35 bilingual pairs. The 36 person mentions correspond to 18 distinct names repeated across languages. Treating these as 36 independent names would overstate the evidence.

## 14. Final verdict

| Hypothesis | Assessment |
|---|---|
| Additional Moroccan training data or special dictionaries and rules for the CRF | No supporting evidence |
| Moroccan evaluation leakage | None detected |
| Different Moroccan evaluation records | Ruled out for the displayed references |
| Different scoring protocols | Ruled out at the entity level |
| Incorrect vocabulary construction | No implementation defect detected |
| Incorrect checkpoint restoration | Ruled out by tensor and prediction checks |
| BiLSTM inference error | No evidence detected |
| Invalid BIO transitions as the primary cause | Unsupported by the repair diagnostic |
| Weak representation of unknown words | Strongly supported |
| Domain generalization limitations | Strongly supported |
| CRF architectural advantages for unfamiliar names | Strongly supported |

**The gap is credible and predominantly reflects the generalization limitations of the random-embedding BiLSTM.** On the same 34 person mentions containing unknown tokens, the CRF recovered 33 and the BiLSTM recovered 6. The BiLSTM's WikiNEuRal performance shows that it learned useful in-domain representations. Its Moroccan results expose difficulty transferring them to unfamiliar names and professional writing.

The evidence supports retaining the official experiment and reporting the gap. Future controlled comparisons could evaluate fastText subword embeddings, character features, training-time exposure to UNK, structured decoding and entity-free training examples. Any future selection should use independent validation data. No gains from these changes have been measured here.

### Investigation integrity

The original investigation was read-only. It changed no files, models, datasets, vocabulary or checkpoints, installed no dependencies and performed no staging, commits or pushes. Existing working-tree changes were preserved. This document records that investigation separately.
