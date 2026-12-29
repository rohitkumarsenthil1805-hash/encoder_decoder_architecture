import torch
from tokenizers import Tokenizer
from src.model import EncoderDecoderTransformer


def main():
    checkpoint_path = "artifacts/chatbot_model.pt"
    tokenizer_path = "artifacts/tokenizer.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    tokenizer = Tokenizer.from_file(tokenizer_path)
    config = checkpoint["config"]
    model = EncoderDecoderTransformer(
        vocab_size=checkpoint["vocab_size"],
        d_model=config["d_model"], n_heads=config["n_heads"],
        num_encoder_layers=config["num_encoder_layers"],
        num_decoder_layers=config["num_decoder_layers"],
        dim_feedforward=config["dim_feedforward"],
        max_seq_len=checkpoint["max_length"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")
    max_length = checkpoint["max_length"]

    print("Chatbot ready. Type 'exit' to quit.")
    while True:
        message = input("You: ").strip()
        if message.lower() in {"exit", "quit"}:
            break
        if not message:
            continue

        source_ids = tokenizer.encode(message).ids[:max_length]
        if not source_ids:
            print("Bot: I couldn't read that message.")
            continue
        source = torch.tensor([source_ids], dtype=torch.long, device=device)
        src_mask = source.eq(pad_id)
        generated = [bos_id]

        with torch.no_grad():
            memory = model.encoder(source, src_mask)
            for _ in range(max_length - 1):
                target = torch.tensor([generated], dtype=torch.long, device=device)
                target_mask = target.eq(pad_id)
                hidden = model.decoder(target, memory, target_mask, src_mask)
                next_logits = model.output_projection(hidden[:, -1, :])
                next_id = int(next_logits.argmax(dim=-1).item())
                if next_id in (eos_id, pad_id):
                    break
                generated.append(next_id)

        answer = tokenizer.decode(generated[1:]).strip()
        print("Bot:", answer or "I don't know how to answer that yet.")


if __name__ == "__main__":
    main()
