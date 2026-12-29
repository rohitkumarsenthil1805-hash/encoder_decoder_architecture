import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


def read_pairs(path):
    pairs = []
    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt, response = row.get("prompt"), row.get("response")
            if isinstance(prompt, str) and isinstance(response, str) and prompt.strip() and response.strip():
                pairs.append((prompt.strip(), response.strip()))
            else:
                raise ValueError(f"Line {line_number}: expected non-empty prompt and response strings")
    if not pairs:
        raise ValueError("Dataset is empty.")
    return pairs


class ConversationDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_length):
        self.items = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        for prompt, response in pairs:
            src = tokenizer.encode(prompt).ids[:max_length]
            tgt = tokenizer.encode(response).ids[:max_length - 1]
            if src and tgt:
                self.items.append((src, [tokenizer.token_to_id("[BOS]")] + tgt,
                                   tgt + [tokenizer.token_to_id("[EOS]")]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def make_collate(pad_id):
    def collate(batch):
        srcs, dec_inputs, labels = zip(*batch)
        max_src = max(map(len, srcs))
        max_tgt = max(map(len, dec_inputs))
        source = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
        target = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
        target_labels = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
        for i, (src, dec, lab) in enumerate(zip(srcs, dec_inputs, labels)):
            source[i, :len(src)] = torch.tensor(src)
            target[i, :len(dec)] = torch.tensor(dec)
            target_labels[i, :len(lab)] = torch.tensor(lab)
        return source, target, target_labels
    return collate
