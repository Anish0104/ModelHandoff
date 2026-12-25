"""Fine-tune a small classifier and use it to predict intents."""

import math
import time
from dataclasses import dataclass

import torch
from transformers import (
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup,
)


@dataclass
class Trained:
    model: torch.nn.Module
    steps: int
    skipped_steps: int  # half-precision overflows, where the optimizer did not move
    seconds: float
    first_loss: float
    last_loss: float
    diverged: bool


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(model: dict):
    return AutoTokenizer.from_pretrained(model["name"], revision=model["revision"])


def new_model(model: dict, labels: list[str]) -> torch.nn.Module:
    config = AutoConfig.from_pretrained(
        model["name"],
        revision=model["revision"],
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    )
    if hasattr(config, "reference_compile"):
        config.reference_compile = False  # compiling costs more time than these short runs save
    loaded = AutoModelForSequenceClassification.from_pretrained(
        model["name"], revision=model["revision"], config=config
    )
    return loaded.float()


def encode(tokenizer, texts: list[str], max_tokens: int, device: str) -> dict:
    batch = tokenizer(texts, truncation=True, max_length=max_tokens, padding=True, return_tensors="pt")
    return batch.to(device)


def train(
    model_settings: dict,
    tokenizer,
    texts: list[str],
    targets: list[str],
    labels: list[str],
    learning_rate: float,
    settings: dict,
    seed: int,
    device: str,
) -> Trained:
    """Train for a fixed number of epochs. No early stopping, so every arm is treated alike."""
    torch.manual_seed(seed)  # fixes the new output layer and dropout
    model = new_model(model_settings, labels).to(device).train()
    target_ids = torch.tensor([labels.index(t) for t in targets])

    batch_size = settings["batch_size"]
    total = settings["epochs"] * math.ceil(len(texts) / batch_size)
    if settings["max_steps"]:
        total = min(total, settings["max_steps"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=settings["weight_decay"]
    )
    schedule = get_linear_schedule_with_warmup(
        optimizer, int(total * settings["warmup_fraction"]), total
    )
    # Half precision roughly doubles GPU speed. The scaler guards against rounding to zero.
    use_half = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=use_half)

    order_rng = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    skipped = 0
    started = time.time()
    while len(losses) < total and all(map(math.isfinite, losses[-1:])):
        order = torch.randperm(len(texts), generator=order_rng)
        for picked in order.split(batch_size):
            if len(losses) == total:
                break
            batch = encode(tokenizer, [texts[i] for i in picked], settings["max_tokens"], device)
            with torch.autocast(device, dtype=torch.float16, enabled=use_half):
                logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), target_ids[picked].to(device))
            losses.append(loss.item())
            if not math.isfinite(losses[-1]):
                break
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < scale  # the scaler lowers its scale after an overflow
            optimizer.zero_grad(set_to_none=True)
            schedule.step()

    return Trained(
        model=model.eval(),
        steps=len(losses),
        skipped_steps=skipped,
        seconds=time.time() - started,
        first_loss=losses[0],
        last_loss=losses[-1],
        diverged=not math.isfinite(losses[-1]),
    )


@torch.inference_mode()
def predict(
    model, tokenizer, texts: list[str], labels: list[str], max_tokens: int, device: str
) -> list[str]:
    """Predict one intent per text. Similar lengths are batched together for speed."""
    model.eval()
    by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    answers = [""] * len(texts)
    for start in range(0, len(texts), 64):
        picked = by_length[start : start + 64]
        batch = encode(tokenizer, [texts[i] for i in picked], max_tokens, device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            best = model(**batch).logits.argmax(dim=-1).tolist()
        for i, label_id in zip(picked, best):
            answers[i] = labels[label_id]
    return answers
