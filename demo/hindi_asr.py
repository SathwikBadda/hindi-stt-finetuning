"""Shared code: text normaliser, dataset, LoRA training and batched transcription.

The notebook runs this file as a separate process per GPU:
    python hindi_asr.py train --train a.parquet --dev dev.parquet --out runs/E1 --lr 1e-3 --steps 1000
    python hindi_asr.py infer --data test.parquet --out preds.csv [--adapter runs/E1/adapter]
"""
import argparse, io, json, re, time, unicodedata
from pathlib import Path

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))
SAMPLE_RATE = 16_000
MAX_NEW_TOKENS = 440          # plus Whisper's 4 prefix tokens = 444, under its limit of 448
BASE_MODEL = "openai/whisper-small"


def normalize_hi(text):
    """For scoring and duplicate detection. Removes punctuation but keeps every Hindi vowel sign."""
    text = unicodedata.normalize("NFKC", text).lower().translate(DEVANAGARI_DIGITS).translate(ZERO_WIDTH)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def whisper_style(text):
    """What Whisper-style cleaning does: it also deletes marks (M). Only used to show the problem."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c)[0] in "MPS" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def clean_label(text):
    """For training labels: consistent Unicode and spacing only. Words are never changed."""
    text = unicodedata.normalize("NFC", text).translate(ZERO_WIDTH)
    return re.sub(r"\s+", " ", text).strip()


def load_rows(paths, limit_each=None, core_only=False):
    import pyarrow.parquet as pq
    rows = []
    for path in paths:
        part = pq.read_table(path).to_pylist()
        if core_only:
            part = [r for r in part if r["core"]]
        if limit_each and limit_each < len(part):
            import numpy as np
            keep = np.random.default_rng(42).permutation(len(part))[:limit_each]
            part = [part[i] for i in sorted(keep)]
        rows += part
    return rows


def decode_audio(row):
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
    assert sr == SAMPLE_RATE and x.ndim == 1
    return x


class SpeechDataset:
    """Computes features on demand, so 20 hours of audio never sits in memory as spectrograms."""
    def __init__(self, rows, processor):
        self.rows, self.processor = rows, processor
        self.start = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        features = self.processor.feature_extractor(decode_audio(r), sampling_rate=SAMPLE_RATE, return_tensors="np")
        labels = self.processor.tokenizer(r["text"]).input_ids
        assert labels[0] == self.start and len(labels) <= 448
        # The model adds the start token itself; leaving it here would teach it to predict it twice.
        return {"input_features": features.input_features[0], "labels": labels[1:]}


def collate(batch):
    import numpy as np, torch
    longest = max(len(b["labels"]) for b in batch)
    labels = [b["labels"] + [-100] * (longest - len(b["labels"])) for b in batch]      # -100 = ignored by the loss
    return {"input_features": torch.from_numpy(np.stack([b["input_features"] for b in batch])),
            "labels": torch.tensor(labels)}


def pick_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_whisper(name, dtype):
    from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=dtype)
    # Every model, including outside ones, uses the same tokenizer and decoding rules as our base family.
    family = name if name.startswith("openai/") else BASE_MODEL
    processor = WhisperProcessor.from_pretrained(family, language="hindi", task="transcribe")
    model.generation_config = GenerationConfig.from_pretrained(family)
    model.generation_config.language, model.generation_config.task = "hi", "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    return model, processor


def train(a):
    import jiwer, numpy as np, torch
    from peft import LoraConfig, get_peft_model
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback, set_seed

    set_seed(a.seed)
    device, out = pick_device(), Path(a.out)
    model, processor = load_whisper(a.model, torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "v_proj"]))
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)", flush=True)

    train_rows, dev_rows = load_rows(a.train, a.limit_each), load_rows([a.dev])
    style = np.array([r["style"] for r in dev_rows])
    pad = processor.tokenizer.pad_token_id

    def compute_metrics(p):
        decode = lambda ids: [normalize_hi(t) for t in processor.batch_decode(np.where(ids < 0, pad, ids), skip_special_tokens=True)]
        hyp, ref = decode(p.predictions), decode(p.label_ids)
        pick = lambda xs, keep: [x for x, k in zip(xs, keep) if k]
        scores = {"wer": 100 * jiwer.wer(ref, hyp), "cer": 100 * jiwer.cer(ref, hyp)}
        for s in sorted(set(style)):
            scores[f"wer_{s}"] = 100 * jiwer.wer(pick(ref, style == s), pick(hyp, style == s))
        return scores

    class StepTimer(TrainerCallback):
        def __init__(self): self.times = []
        def on_step_begin(self, *_, **__): self.t = time.perf_counter()
        def on_step_end(self, *_, **__): self.times.append(time.perf_counter() - self.t)

    timer = StepTimer()
    on_gpu = device == "cuda"
    evaluate = not a.no_eval
    args = Seq2SeqTrainingArguments(
        output_dir=str(out / "checkpoints"), max_steps=a.steps, learning_rate=a.lr, lr_scheduler_type="linear",
        warmup_steps=max(1, a.steps // 10), weight_decay=0.01, max_grad_norm=1.0,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accumulate, per_device_eval_batch_size=a.batch,
        gradient_checkpointing=a.checkpointing, gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=on_gpu, dataloader_num_workers=2 if on_gpu else 0, dataloader_pin_memory=on_gpu, use_cpu=device == "cpu",
        eval_strategy="steps" if evaluate else "no", eval_steps=a.eval_steps,
        save_strategy="steps" if evaluate else "no", save_steps=a.eval_steps, save_total_limit=1,
        load_best_model_at_end=evaluate, metric_for_best_model="wer", greater_is_better=False,
        predict_with_generate=True, generation_max_length=MAX_NEW_TOKENS + 4, logging_steps=min(25, a.eval_steps),
        remove_unused_columns=False, label_names=["labels"], report_to="none", seed=a.seed, data_seed=a.seed, disable_tqdm=True)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=SpeechDataset(train_rows, processor),
                             eval_dataset=SpeechDataset(dev_rows, processor), data_collator=collate,
                             compute_metrics=compute_metrics, callbacks=[timer])
    t0 = time.time()
    trainer.train()
    model.save_pretrained(out / "adapter")                       # best dev checkpoint, reloaded by the trainer
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    result = {"name": out.name, "model": a.model, "train_files": [Path(p).name for p in a.train], "train_clips": len(train_rows),
              "lr": a.lr, "steps": a.steps, "seed": a.seed, "batch": a.batch, "accumulate": a.accumulate,
              "checkpointing": a.checkpointing, "epochs": round(trainer.state.epoch, 2),
              "best_step": int(str(trainer.state.best_model_checkpoint).rsplit("-", 1)[-1]) if evaluate else None,
              "best_dev_wer": trainer.state.best_metric, "first_loss": losses[0], "last_loss": losses[-1],
              "seconds_per_step": float(np.median(timer.times)), "minutes": (time.time() - t0) / 60,
              "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if on_gpu else None,
              "history": trainer.state.log_history}
    (out / "done.json").write_text(json.dumps(result, indent=1))   # written last: its presence means success
    print("finished", out.name, "best dev WER", result["best_dev_wer"], flush=True)


def infer(a):
    import pandas as pd, torch
    device, out = pick_device(), Path(a.out)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model, processor = load_whisper(a.model, dtype)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model = model.to(device, dtype).eval()

    def transcribe(rows):
        f = processor.feature_extractor([decode_audio(r) for r in rows], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(f.input_features.to(device, dtype), language="hi", task="transcribe",
                                 num_beams=1, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        return processor.batch_decode(ids, skip_special_tokens=True)

    records, t0 = [], time.time()
    for path in a.data:
        rows = sorted(load_rows([path], a.limit_each, a.core), key=lambda r: -r["duration"])
        i, batch = 0, a.batch
        while i < len(rows):
            try:
                texts = transcribe(rows[i:i + batch])
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                torch.cuda.empty_cache()
                batch //= 2
                print("out of memory: batch size is now", batch, flush=True)
                continue
            records += [{"clip_id": r["clip_id"], "split": Path(path).stem, "prediction": t} for r, t in zip(rows[i:i + batch], texts)]
            i += batch
            if len(records) % 160 < batch:
                print(f"{Path(path).stem}: {i}/{len(rows)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
    tmp = out.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(tmp, index=False)
    tmp.replace(out)
    print(f"finished {out.name}: {len(records)} clips in {(time.time() - t0) / 60:.1f} min", flush=True)


def export(a):
    """Merge the adapter into Whisper, giving one ordinary model folder that needs no extra code to load."""
    import torch
    from peft import PeftModel
    model, processor = load_whisper(a.model, torch.float32)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.config.use_cache = True
    model.save_pretrained(a.out)                     # full precision: 16-bit gave wrong text on Mac GPUs
    processor.save_pretrained(a.out)
    print("finished export to", a.out, flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", required=True); t.add_argument("--dev", required=True); t.add_argument("--out", required=True)
    t.add_argument("--lr", type=float, required=True); t.add_argument("--steps", type=int, required=True)
    t.add_argument("--eval_steps", type=int, default=250); t.add_argument("--seed", type=int, default=42)
    t.add_argument("--batch", type=int, default=16); t.add_argument("--accumulate", type=int, default=1)
    t.add_argument("--limit_each", type=int); t.add_argument("--model", default=BASE_MODEL)
    t.add_argument("--no_eval", action="store_true"); t.add_argument("--checkpointing", action="store_true")
    t.set_defaults(run=train)
    i = sub.add_parser("infer")
    i.add_argument("--data", nargs="+", required=True); i.add_argument("--out", required=True)
    i.add_argument("--model", default=BASE_MODEL); i.add_argument("--adapter"); i.add_argument("--core", action="store_true")
    i.add_argument("--batch", type=int, default=16); i.add_argument("--limit_each", type=int)
    i.set_defaults(run=infer)
    e = sub.add_parser("export")
    e.add_argument("--model", default=BASE_MODEL); e.add_argument("--adapter", required=True); e.add_argument("--out", required=True)
    e.set_defaults(run=export)
    a = p.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
