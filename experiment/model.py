"""Character-level tokenizer + small GPT-2 model builder (HuggingFace Transformers).

Model: GPT-2 architecture (HF GPT2LMHeadModel), 3 layers / 3 heads / 192 dim,
~1.36M params, character-level vocab.

This is a deliberate, documented deviation from the brief's "GPT-2-small / Pythia-160M".
Reasons (HARD RULE: "if something fails, simplify"):
  - Hardware is an 8 GB Apple-silicon laptop. MPS stalled pathologically on this
    workload (10 min wall for ~1.5 min compute), so training runs CPU-only.
  - At CPU speed, a 125M model is ~hours/run; 9 runs is infeasible.
  - The closest prior work (Lee et al. 2307.03381) uses a ~10M NanoGPT; for our
    char-level 2-3 digit task a 1.36M model is sufficient to compare formats.
  - All three models use the IDENTICAL architecture, so the A/B/C comparison
    (the actual scientific question) is unaffected by absolute scale.
"""
import json
import torch
from transformers import GPT2Config, GPT2LMHeadModel

PAD_ID = 0


class CharTokenizer:
    def __init__(self, chars):
        self.chars = sorted(set(chars))
        assert "\n" in self.chars, "newline (EOS) must be in the char set"
        self.stoi = {c: i + 1 for i, c in enumerate(self.chars)}  # 0 reserved for PAD
        self.itos = {i + 1: c for i, c in enumerate(self.chars)}
        self.pad_id = PAD_ID
        self.eos_id = self.stoi["\n"]
        self.vocab_size = len(self.chars) + 1

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids if i in self.itos)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"chars": self.chars}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["chars"])


def build_tokenizer_from_files(paths):
    chars = set()
    for p in paths:
        with open(p) as f:
            chars |= set(f.read())
    return CharTokenizer(chars)


def build_model(vocab_size, block_size, seed,
                n_embd=192, n_layer=3, n_head=3):
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=block_size,
        n_ctx=block_size,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        bos_token_id=PAD_ID,
        eos_token_id=PAD_ID,
        resid_pdrop=0.1,
        embd_pdrop=0.1,
        attn_pdrop=0.1,
    )
    torch.manual_seed(seed)
    model = GPT2LMHeadModel(config)
    return model


def param_count(model):
    return sum(p.numel() for p in model.parameters())
