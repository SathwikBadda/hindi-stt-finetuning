# Decision log

What we chose, why, and the evidence.
Unless stated otherwise, counts come from the 28 IndicVoices files we used (152,006 clips, 279.5 h).

| # | Decision | Options considered | Evidence | Reason |
|---|---|---|---|---|
| 1 | Base model: Whisper Small | Base, Large v3 Turbo, IndicConformer | Unchanged model scores 78.2% WER on FLEURS (417 clips, local run) | Fits a free GPU with room to improve; allows several controlled runs |
| 2 | Question: read vs natural speech | Repeat LoRA on FLEURS | A public project already did that (80.7% → 27.8% reported) | A new, product-relevant question |
| 3 | Train on IndicVoices only | FLEURS; Kathbath + IndicVoices | It contains both speech styles | Comparing styles inside one dataset avoids mixing up style and source |
| 4 | FLEURS and Kathbath are test-only | Use them for training too | n/a | Tests on sources the model never saw |
| 5 | Remove all test speakers from training | Trust the official split | 496 of 514 IndicVoices test speakers also appear in these training files | The official split leaks speakers |
| 6 | Remove "Keywords Spotting" | Keep all "Read" clips | 4,741 clips but only 88 different texts, mostly single words | It would fill the read set with repeated single words |
| 7 | Remove clips with `<unintelligible>` | Delete only the tag | 5,648 clips | The rest of the transcript would not match the audio |
| 8 | Keep noisy clips; remove background voices and low volume | Remove all noise | Persistent noise: 24% of read clips, 23% of natural | Noise is realistic and balanced; background voices are not transcribed |
| 9 | Match clip length, not only total hours | Equal hours only | 15-30 s clips are 41% of read hours but 20% of natural hours | Otherwise the runs would differ in length as well as style |
| 10 | Train on `normalized` transcripts | `verbatim` | They differ in 51% of clips | Closer to the standard spelling in the outside tests. Known cost: it sometimes corrects grammar as well |
| 11 | Limit each speaker to 3 minutes per training set | No limit | 781 read and 1,085 natural speakers remain | No single voice dominates |
| 12 | Choose fixed test samples now | Choose later | 1,679 IndicVoices, 1,000 Kathbath, 417 FLEURS | They cannot be picked to flatter a result |
| 13 | Keep vowel signs when scoring | Whisper-style cleaning | Same predictions: 78.2% vs 57.9% WER | The usual cleaning deletes Hindi vowel signs and splits words apart, so WER no longer measures real word errors |

| 14 | Learning rate chosen by a short pilot on mixed data | Copy a published value | Published Hindi work disagrees (1e-5 to 1e-3) | Half read, half natural, so it favours neither run; judged on dev only |
| 15 | Greedy decoding, up to 440 new tokens, same for all models | Shorter limits, beam search | 12 FLEURS and 191 IndicVoices test clips need more than 225 tokens | Shorter limits cut off long sentences |
| 16 | Repeat both runs with a second seed if time allows | One seed | n/a | Confidence intervals do not cover training luck |
| 17 | Bootstrap by speaker, not by clip | Resample clips | Clips from one speaker are related | Clip-level intervals would look too certain |

| 18 | Two identical full runs were started; the saved Kaggle Version 4 is the official one, and the editor run is used only if Version 4 fails | Pick after seeing both | Decided 27 Dec, 14:30, before any test result was seen | Version 4 keeps a public, complete log; choosing afterwards would be cherry-picking |
| 19 | Batch 8 x 2 with gradient checkpointing | Batch 16 | Batch 16 ran out of memory in the pilot on a T4 | Same number of clips per update, and the same setting for E1 and E2 |

## Known limitations
- **Natural clips contain more words:** 96,629 vs 70,526 in the same hours, because people speak faster. E2 therefore sees about 37% more text.
- **Topics differ:** read clips are mostly service commands, payment requests and Wikipedia sentences.
- **"Read" is not perfectly read:** some prompts include hesitations and repeated words.
- **Speakers differ:** 596 speakers are in both training sets; the rest are in only one.
- **Numbers:** IndicVoices writes numbers as words, while 64 usable FLEURS clips contain digits. Report FLEURS with and without them.
- **Duplicate check is exact:** near-identical sentences could remain.
- **Regions:** speakers come mainly from Uttar Pradesh, Madhya Pradesh, Bihar and Rajasthan.

## After the run
- **Transcript choice:** kept `normalized`. Scoring against `verbatim` references changes WER by about 1 to 2 points and does not change which model wins.
- **Learning rate:** 0.001 won the pilot (dev WER 40.2 vs 569.1). It was the highest value tried, so a higher one might do better.
- **Training length:** E2's best checkpoint was its last one, so it may still have been improving slightly.
- **Repeat check:** a second complete run of the same notebook gave the same pattern (E1 52.8, E2 33.0 WER on natural speech).
