"""Load the chit-chat corpus and turn it into padded integer sequences."""
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "qna_chitchat_professional.qna"

PAD, UNK, START, END = 0, 1, 2, 3
SPECIAL_TOKENS = ["<pad>", "<unk>", "<start>", "<end>"]

# Crisis messages must not be answered by a generative model, so they are excluded.
EXCLUDED_ANSWER = "Teléfono de la Esperanza"


# --- Text ---------------------------------------------------------------

def tokenize_question(text):
    """Lowercase and drop accents and punctuation: '¿Cómo estás?' -> ['como', 'estas']."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z0-9]+", text)


def tokenize_answer(text):
    """Keep case, accents and punctuation: 'Vale, adiós.' -> ['Vale', ',', 'adiós', '.']."""
    return re.findall(r"\w+|[^\w\s]", text)


def join_answer(tokens):
    """Inverse of tokenize_answer."""
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,:;!?])", r"\1", text)
    return re.sub(r"([¿¡])\s+", r"\1", text)


# --- Corpus -------------------------------------------------------------

def read_blocks(path=CORPUS):
    """Yield (list of tokenized questions, answer) for every block of the corpus."""
    text = Path(path).read_text(encoding="utf-8-sig")
    for block in re.split(r"(?m)^# \? ", text)[1:]:
        header, answer = re.search(r"(.*?)```markdown\n(.*?)```", block, re.S).groups()
        lines = header.split("**Filters:**")[0].splitlines()
        questions = [tokenize_question(line) for line in lines]
        yield [q for q in questions if q], answer.strip()


def load_pairs(path=CORPUS):
    """Return a list of (question tokens, answer tokens) without repeated questions."""
    answers = {}
    for questions, answer in read_blocks(path):
        if EXCLUDED_ANSWER in answer:
            continue
        if answer[-1] not in ".!?":
            answer += "."  # the corpus has both 'Hola' and 'Hola.'
        for question in questions:
            # If a question appears twice, keep its last answer ('hola' -> 'Hola.').
            answers[tuple(question)] = tokenize_answer(answer)
    return [(list(question), answer) for question, answer in answers.items()]


def load_crisis_questions(path=CORPUS):
    """Return the excluded questions, used by the crisis filter in chat.py."""
    return [q for questions, answer in read_blocks(path)
            if EXCLUDED_ANSWER in answer for q in questions]


def split_pairs(pairs, seed=42):
    """Shuffle and split into train (80%), validation (10%) and test (10%)."""
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    a, b = int(0.8 * len(pairs)), int(0.9 * len(pairs))
    return pairs[:a], pairs[a:b], pairs[b:]


# --- Vocabulary ---------------------------------------------------------

class Vocabulary:
    """Two-way mapping between tokens and integer ids."""

    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.ids = {token: i for i, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, sentences, min_count=1):
        """Use sorted tokens so that the ids are the same in every run."""
        counts = {}
        for sentence in sentences:
            for token in sentence:
                counts[token] = counts.get(token, 0) + 1
        kept = sorted(token for token, n in counts.items() if n >= min_count)
        return cls(SPECIAL_TOKENS + kept)

    def __len__(self):
        return len(self.tokens)

    def encode(self, sentence):
        return [self.ids.get(token, UNK) for token in sentence]

    def decode(self, ids):
        """Convert ids to tokens, stopping at <end>."""
        tokens = []
        for i in ids:
            if i == END:
                break
            if i not in (PAD, START):
                tokens.append(self.tokens[i])
        return tokens

    def save(self, path):
        Path(path).write_text(json.dumps(self.tokens, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


# --- Sequences ----------------------------------------------------------

def pad(sequences, length):
    """Fill with PAD on the right (or cut) so that every row has the same length."""
    matrix = np.full((len(sequences), length), PAD, dtype="int32")
    for row, sequence in zip(matrix, sequences):
        sequence = sequence[:length]
        row[:len(sequence)] = sequence
    return matrix


def make_arrays(pairs, question_vocab, answer_vocab, question_len, answer_len):
    """Return encoder input, decoder input and decoder target (shifted one step)."""
    questions = [question_vocab.encode(q) for q, _ in pairs]
    answers = [answer_vocab.encode(a) for _, a in pairs]
    encoder_input = pad(questions, question_len)
    decoder_input = pad([[START] + a for a in answers], answer_len)
    decoder_target = pad([a + [END] for a in answers], answer_len)
    return encoder_input, decoder_input, decoder_target


if __name__ == "__main__":
    train, val, test = split_pairs(load_pairs())
    question_vocab = Vocabulary.build([q for q, _ in train], min_count=2)
    answer_vocab = Vocabulary.build([a for _, a in train])
    question_len = max(len(q) for q, _ in train)
    answer_len = max(len(a) for _, a in train) + 1  # +1 for <start>/<end>

    print("train / val / test:", len(train), len(val), len(test))
    print("question vocab:", len(question_vocab), "| answer vocab:", len(answer_vocab))
    print("question length:", question_len, "| answer length:", answer_len)

    x, y_in, y_out = make_arrays(train[:1], question_vocab, answer_vocab, question_len, answer_len)
    print("\nquestion:", train[0][0], "\nanswer:  ", join_answer(train[0][1]))
    print("encoder input: ", x[0])
    print("decoder input: ", y_in[0])
    print("decoder target:", y_out[0])