# Conversational Transformer Chatbot (PyTorch)

This project extends a Transformer encoder–decoder into a small conversational chatbot.

## Important
- This is a model architecture and training pipeline, not a pretrained chatbot.
- It learns only from the conversation pairs in `data/conversations.jsonl` (or another JSONL file you provide).
- The included sample file is tiny and only verifies that the pipeline runs. It will **not** produce useful or intelligent conversation.
- Training a capable chatbot from scratch requires a large, clean, licensed dataset and substantial compute. A free Colab GPU is suitable for small experiments, not training a GPT-class model.

## 1. Install

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows CMD:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

For GPU training, install the PyTorch build appropriate for your CUDA version from https://pytorch.org/get-started/locally/.

## 2. Prepare data

Each line in the JSONL file must be one JSON object with `prompt` and `response` strings:

```json
{"prompt": "Hello!", "response": "Hi! How can I help you?"}
{"prompt": "What is Python?", "response": "Python is a programming language."}
```

Add many high-quality examples. Keep validation/test data separate for serious evaluation.

Optional: download/convert the public DailyDialog dataset (requires internet):

```bash
pip install datasets
python download_daily_dialog.py
```

This writes `data/daily_dialog.jsonl`. Review dataset terms and suitability before use.

## 3. Train

```bash
python train.py --data data/daily_dialog.jsonl --epochs 10 --batch-size 16
```

Or use your own data:

```bash
python train.py --data data/conversations.jsonl --epochs 10 --batch-size 8
```

The tokenizer and weights are saved under `artifacts/`.

## 4. Chat

```bash
python chat.py
```

Type `exit` to stop.

## Model
- Transformer encoder: reads the user's message.
- Transformer decoder: generates the assistant response token by token, using causal self-attention and cross-attention.
- Cross-entropy loss: trains the next response token prediction.
- AdamW: optimizer.

The included configuration is intentionally small for experimentation. It is not an instruction-tuned or safety-aligned production assistant.
"# encoder_decoder_architecture" 
