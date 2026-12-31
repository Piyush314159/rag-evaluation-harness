"""Score document passages with MiniLM."""
import torch

MAX_TOKENS = 512
BATCH_SIZE = 16
PASSAGE_TOKENS = 256
PASSAGE_OVERLAP = 64


def encode_passages(tokenizer, question, documents):
    """Fit an overlong question before generating overlapping document windows."""
    special_tokens = tokenizer.num_special_tokens_to_add(pair=True)
    question_budget = MAX_TOKENS - PASSAGE_TOKENS - special_tokens
    query = tokenizer(question, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    original_question_tokens = len(query["input_ids"])
    question_tokens = original_question_tokens
    if question_tokens > question_budget:
        # Slice the source text at a token boundary so the paired tokenizer receives text.
        end = query["offset_mapping"][question_budget - 1][1]
        question = question[:end]
        question_tokens = len(tokenizer(question, add_special_tokens=False, verbose=False)["input_ids"])

    pair_overhead = question_tokens + special_tokens
    window_size = min(PASSAGE_TOKENS, MAX_TOKENS - pair_overhead)
    if window_size < 1:
        raise ValueError("The shortened question leaves no room for a passage.")
    windows = tokenizer(
        [question] * len(documents), documents,
        truncation="only_second", max_length=pair_overhead + window_size,
        stride=min(PASSAGE_OVERLAP, window_size - 1), return_overflowing_tokens=True,
    )
    owners = windows.pop("overflow_to_sample_mapping")
    return windows, owners, original_question_tokens, question_tokens


@torch.inference_mode()
def score_passages(model, question, documents):
    """Score every window and keep the highest score for each source document."""
    tokenizer = model.tokenizer
    windows, owners, original_question_tokens, question_tokens = encode_passages(tokenizer, question, documents)
    order = sorted(range(len(owners)), key=lambda i: -len(windows["input_ids"][i]))
    best = [float("-inf")] * len(documents)
    model.eval()
    for start in range(0, len(order), BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        batch = {name: [values[i] for i in indices] for name, values in windows.items()}
        features = tokenizer.pad(batch, padding=True, return_tensors="pt").to(model.device)
        scores = model.activation_fn(model(features)["scores"].float()).flatten().tolist()
        for index, score in zip(indices, scores, strict=True):
            owner = owners[index]
            best[owner] = max(best[owner], score)
    return best, len(owners), original_question_tokens, question_tokens

def rerank_documents(model, question, documents, *, passages=False):
    """Rank a mapping of filenames to document text by relevance."""
    filenames = list(documents)
    texts = list(documents.values())
    passage_details = {}

    if passages:
        scores, scored_pairs, original_tokens, used_tokens = score_passages(
            model, question, texts
        )
        passage_details = {
            "question_tokens_original": original_tokens,
            "question_tokens_used": used_tokens,
        }
    else:
        pairs = [(question, text) for text in texts]
        scores = model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
        scored_pairs = len(pairs)

    ranked = sorted(
        zip(filenames, scores, strict=True),
        key=lambda item: (-item[1], item[0]),
    )
    return [filename for filename, _ in ranked], scored_pairs, passage_details
