import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

from src.data import read_pairs, ConversationDataset, make_collate
from src.model import EncoderDecoderTransformer


def build_tokenizer(texts, vocab_size, save_path):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save(str(save_path))
    return tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/conversations.jsonl")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()

    pairs = read_pairs(args.data)
    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)
    tokenizer_path = artifacts / "tokenizer.json"
    tokenizer = build_tokenizer(
        [text for pair in pairs for text in pair],
        args.vocab_size, tokenizer_path
    )

    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    if None in (pad_id, bos_id, eos_id):
        raise RuntimeError("Tokenizer special tokens were not created.")

    dataset = ConversationDataset(pairs, tokenizer, args.max_length)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=make_collate(pad_id)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EncoderDecoderTransformer(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128, n_heads=4, num_encoder_layers=2,
        num_decoder_layers=2, dim_feedforward=512,
        max_seq_len=args.max_length
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for source, target, labels in loader:
            source, target, labels = source.to(device), target.to(device), labels.to(device)
            src_pad_mask = source.eq(pad_id)
            tgt_pad_mask = target.eq(pad_id)

            optimizer.zero_grad(set_to_none=True)
            logits = model(source, target, src_pad_mask, tgt_pad_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}/{args.epochs} | loss={total_loss / max(1, len(loader)):.4f}")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab_size": tokenizer.get_vocab_size(),
        "max_length": args.max_length,
        "config": {"d_model": 128, "n_heads": 4, "num_encoder_layers": 2,
                   "num_decoder_layers": 2, "dim_feedforward": 512}
    }
    torch.save(checkpoint, artifacts / "chatbot_model.pt")
    print(f"Training finished on {device}. Saved to {artifacts}/")


if __name__ == "__main__":
    main()
