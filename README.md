# Hindi speech-to-text: does natural speech train a better model than read speech?

I fine-tuned [Whisper Small](https://huggingface.co/openai/whisper-small) on Hindi twice, with the same number of hours and the same settings. The planned difference was the training speech: people **reading** prompts, or people **speaking naturally**.

**Answer: train on the kind of speech you expect to hear.** The model trained on natural speech made far fewer errors on natural speech. The one trained on read speech won on read prompts. On two outside datasets they tied.

**Notebook:** [Kaggle, Version 4](https://www.kaggle.com/code/sathwik2704/hindi-stt-finetuning) · **Hardware:** free Kaggle 2 × T4, 4.1 hours

## Results

Word error rate (WER) and character error rate (CER), in %. Lower is better.

| Test set | Clips | E0: unchanged | E1: read | E2: natural | E1 − E2 WER, 95% interval |
|---|---|---|---|---|---|
| | | WER / CER | WER / CER | WER / CER | |
| **IndicVoices natural** (main test) | 1,500 | 199.7 / 145.0 | 49.9 / 23.7 | **31.6 / 14.6** | **+18.3** (16.6 to 20.3) |
| IndicVoices read | 179 | 157.3 / 99.8 | **21.1 / 7.6** | 35.0 / 13.2 | −14.0 (−16.1 to −11.7) |
| Kathbath | 1,000 | 87.6 / 53.2 | 38.4 / 13.3 | 38.5 / 13.6 | −0.1 (−1.4 to 1.1) |
| FLEURS | 417 | 79.2 / 46.3 | 34.8 / 13.7 | 34.9 / 14.7 | 0.0 (−1.0 to 1.0) |

![Word error rate on the four tests](figures/test_wer.png)

**Why is the unchanged model above 100%?** It often gets stuck repeating a word or syllable, and every extra word counts as an error. This happened on 457 of the 1,500 natural clips, and on 4 with E2. If errors are capped at 100% per clip, the scores on natural speech are 77.8 (E0), 48.1 (E1) and 31.3 (E2), so the main result doesn't depend on those loops.

### Is it luck?
| Natural-speech WER | E1: read | E2: natural | Gap |
|---|---|---|---|
| Seed 42 (main result) | 49.9 | 31.6 | 18.3 |
| Seed 43 | 54.2 | 32.2 | 22.0 |

![Dev WER during training](figures/dev_curves.png)

### Compared with an existing Hindi model
[vasista22/whisper-hindi-small](https://huggingface.co/vasista22/whisper-hindi-small) is the same size, trained by others on several Hindi datasets. It was scored on the same clips.

| WER | Existing model | E2 |
|---|---|---|
| IndicVoices natural | 35.7 | **31.6** |
| IndicVoices read | **30.6** | 35.0 |
| Kathbath | **16.9** | 38.5 |
| FLEURS (it trained on FLEURS train and dev data) | **15.2** | 34.9 |

It is much better on clean read speech. E2 does better on natural speech after only 10 hours of training data.

## What I found along the way
- **The official split leaks speakers.** 496 of 514 IndicVoices Hindi test speakers also appear in the training files I used. I removed them all from training.
- **Some "read speech" is not sentences.** One task has 4,741 clips but only 88 different texts, mostly single words. I removed it.
- **Equal hours are not enough.** Clip lengths differ between the two styles, so I matched hours within each length group.
- **Common Whisper-style text cleaning breaks Hindi scoring.** It deletes vowel signs. On E2's natural-speech output it reports 21.4% WER instead of 31.6%.

![Matching clip lengths](figures/length_matching.png)

## Method
| | |
|---|---|
| Training data | IndicVoices Hindi: 10.0 h read (3,520 clips), 10.0 h natural (3,636 clips) |
| Dev set | 300 clips from separate speakers, used to choose the learning rate and checkpoint |
| Training | LoRA (r=32) on 1.4% of the weights, learning rate 0.001, 1,000 steps, 16 clips per update |
| Decoding | Same for every model: greedy, Hindi, up to 440 new tokens |
| Intervals | Paired bootstrap over speakers (over sentences for FLEURS) |

The training sets share no speaker with the dev set or the IndicVoices test, and no exact sentence with the dev set or any test. All choices were [frozen](results/frozen_choices.json) before the first test clip was transcribed. Reasons for each choice are in [decisions.md](decisions.md).

## Limitations
- The two styles also differ in **topic and vocabulary**, so speaking style may not explain the whole gap. The tie on the outside datasets points the same way.
- People speak faster than they read: E2 saw about 37% more words in the same hours.
- The learning rate chosen was the highest one tried, and E2 was still improving slightly at the last step.
- No separate test of Hindi-English mixed speech.
- Clips must be 30 seconds or shorter.

## Files
| Path | Contents |
|---|---|
| [notebooks/](notebooks/) | The full notebook: data, training, testing |
| [logs/](logs/) | [Full Kaggle log](logs/kaggle_version4_full_run.txt), one log per job, and [loss and dev WER over time](logs/training_history.csv) |
| [results/](results/) | Scores, intervals and every model's transcript of every test clip |
| [manifests/](manifests/) | IDs of the clips used, and how many each cleaning step removed |
| [models/](models/) | Trained LoRA adapters for E1 and E2 (14 MB each) |
| [demo/](demo/) | Side-by-side comparison app |

## Try it
```bash
pip install "gradio>=5,<6" torch transformers==4.57.6 peft==0.17.1 jiwer scipy soundfile
python demo/app.py          # record or upload Hindi audio; add --share for a public link
```

## Credits
[IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) and [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) by AI4Bharat, [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google; all tagged CC BY 4.0. A [similar public project](https://github.com/adi13apr/indic-asr-bench) fine-tuned Whisper Small on FLEURS Hindi; this one asks a different question.
