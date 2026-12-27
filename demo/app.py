"""Side-by-side demo: unchanged Whisper Small vs our fine-tuned adapter.

    pip install "gradio>=5,<6" torch transformers==4.57.6 peft==0.17.1 jiwer scipy soundfile
    python demo/app.py                                  (add --share for a temporary public link)
"""
import argparse, difflib, html, time

import numpy as np
import torch
from pathlib import Path

from peft import PeftModel

from hindi_asr import BASE_MODEL, MAX_NEW_TOKENS, SAMPLE_RATE, load_whisper, normalize_hi, pick_device


def to_16k_mono(audio):
    """Gradio gives (sample_rate, integers or floats, possibly stereo)."""
    from math import gcd
    from scipy.signal import resample_poly
    sr, x = audio
    x = x.astype("float32") / np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else x.astype("float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    g = gcd(sr, SAMPLE_RATE)
    return x if sr == SAMPLE_RATE else resample_poly(x, SAMPLE_RATE // g, sr // g).astype("float32")


class Models:
    def __init__(self, base, adapter):
        self.device = pick_device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        model, self.processor = load_whisper(base, self.dtype)
        self.model = PeftModel.from_pretrained(model, adapter).to(self.device, self.dtype).eval()

    @torch.no_grad()
    def transcribe(self, x, fine_tuned):
        f = self.processor.feature_extractor(x, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        options = dict(language="hi", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        start = time.time()
        if fine_tuned:
            ids = self.model.generate(f.to(self.device, self.dtype), **options)
        else:
            with self.model.disable_adapter():                 # the same weights without our changes
                ids = self.model.generate(f.to(self.device, self.dtype), **options)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip(), time.time() - start


def mark_changes(base, tuned):
    a, b = base.split(), tuned.split()
    words = []
    for kind, _, _, start, end in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        text = html.escape(" ".join(b[start:end]))
        if text:
            words.append(text if kind == "equal" else f"<mark>{text}</mark>")
    return " ".join(words)


def compare(models, audio, reference):
    if audio is None:
        return "Record or upload a clip first.", "", "", ""
    x = to_16k_mono(audio)
    seconds = len(x) / SAMPLE_RATE
    if not 0.5 <= seconds <= 30:
        return f"Clip is {seconds:.1f} s. Use 0.5 to 30 seconds.", "", "", ""
    base, t_base = models.transcribe(x, False)
    tuned, t_tuned = models.transcribe(x, True)
    info = f"Audio {seconds:.1f} s | base {t_base:.1f} s | fine-tuned {t_tuned:.1f} s"
    ref = normalize_hi(reference or "")
    if ref:
        import jiwer
        info += "".join(f"\n{n}: WER {100 * jiwer.wer(ref, normalize_hi(t)):.0f}%  CER {100 * jiwer.cer(ref, normalize_hi(t)):.0f}%"
                        for n, t in (("Base", base), ("Fine-tuned", tuned)))
    return base, tuned, mark_changes(base, tuned), info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=str(Path(__file__).resolve().parent.parent / "models" / "E2")); p.add_argument("--base", default=BASE_MODEL); p.add_argument("--share", action="store_true")
    a = p.parse_args()
    import gradio as gr
    models = Models(a.base, a.adapter)
    with gr.Blocks(title="Hindi speech-to-text comparison") as app:
        gr.Markdown("# Hindi speech-to-text: before and after fine-tuning\n"
                    "Record or upload up to 30 seconds of Hindi, then press **Transcribe**. "
                    "The fine-tuned model learned from 10 hours of natural speech.")
        audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak Hindi or Hinglish (up to 30 seconds)")
        reference = gr.Textbox(label="Optional: type exactly what was said, to get WER and CER")
        button = gr.Button("Transcribe", variant="primary")
        with gr.Row():
            base = gr.Textbox(label="Whisper Small (unchanged)", lines=4)
            tuned = gr.Textbox(label="Fine-tuned", lines=4)
        changes = gr.HTML(label="What changed")
        info = gr.Textbox(label="Details", lines=3)
        button.click(lambda x, r: compare(models, x, r), [audio, reference], [base, tuned, changes, info])
    app.launch(share=a.share, inbrowser=False)


if __name__ == "__main__":
    main()
