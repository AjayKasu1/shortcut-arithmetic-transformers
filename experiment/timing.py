"""CPU-only timing sweep for small models (MPS stalls badly on this machine)."""
import time, torch, os
from transformers import GPT2Config, GPT2LMHeadModel

torch.set_num_threads(8)
device = torch.device("cpu")

def mk(n_layer, n_embd, n_head, block, vocab=30):
    return GPT2LMHeadModel(GPT2Config(
        vocab_size=vocab, n_positions=block, n_ctx=block,
        n_embd=n_embd, n_layer=n_layer, n_head=n_head))

def bench(n_layer, n_embd, n_head, block, batch):
    model = mk(n_layer, n_embd, n_head, block).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    x = torch.randint(1, 30, (batch, block), device=device)
    for _ in range(2):
        out = model(input_ids=x, labels=x)
        opt.zero_grad(); out.loss.backward(); opt.step()
    t0 = time.time(); K = 20
    for _ in range(K):
        out = model(input_ids=x, labels=x)
        opt.zero_grad(); out.loss.backward(); opt.step()
    sps = K / (time.time() - t0)
    print(f"L{n_layer} d{n_embd} h{n_head} blk{block} bs{batch} "
          f"({nparams/1e6:.2f}M): {sps:.2f} steps/s  "
          f"-> {batch*sps:.0f} examples/s", flush=True)

bench(4, 256, 4, 80, 64)
bench(3, 192, 3, 80, 64)
bench(3, 128, 4, 80, 64)
bench(2, 128, 4, 80, 64)
bench(3, 128, 4, 80, 128)
bench(2, 128, 4, 64, 128)
