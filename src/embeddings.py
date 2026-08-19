import re
import random
import torch


def get_embedding(sentence, target_word, tokenizer, model):
    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )

    target_tokens = tokenizer.tokenize(target_word)

    tokens_lower = [token.lower() for token in tokens]
    target_tokens_lower = [token.lower() for token in target_tokens]

    for i in range(len(tokens_lower) - len(target_tokens_lower) + 1):
        if tokens_lower[i:i + len(target_tokens_lower)] == target_tokens_lower:
            return outputs.last_hidden_state[
                0,
                i:i + len(target_tokens_lower)
            ].mean(dim=0)

    return None

def get_word_sentences(corpus, word):
    pattern = rf"\b{re.escape(word.lower())}\b"

    return [
        sentence
        for sentence in corpus
        if re.search(pattern, sentence.lower())
    ]


def sample_contexts(sentences, n=100, seed=42):
    random.seed(seed)

    return random.sample(
        sentences,
        min(n, len(sentences))
    )


def extract_embeddings(sentences, target_word, tokenizer, model):
    embeddings = []
    valid_sentences = []

    for sentence in sentences:
        embedding = get_embedding(
            sentence,
            target_word,
            tokenizer,
            model
        )

        if embedding is not None:
            embeddings.append(embedding)
            valid_sentences.append(sentence)

    return torch.stack(embeddings), valid_sentences