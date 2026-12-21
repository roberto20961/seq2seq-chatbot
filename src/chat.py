"""Talk to the trained chatbot from the terminal."""
import argparse
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", message=".*does not support masking.*")

import keras
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import (UNK, Vocabulary, join_answer, load_crisis_questions, load_pairs, pad,
                  split_pairs, tokenize_question)
from model import generate
from train import CHECKPOINTS

NOT_UNDERSTOOD = "No te he entendido, ¿me lo dices de otra forma?"
CRISIS_ANSWER = ("Siento mucho que estés pasando por esto. Solo soy un programa y no puedo "
                 "ayudarte como mereces, pero hay personas que sí: llama al 024, es gratuito, "
                 "confidencial y atiende las 24 horas. Si hay una emergencia, llama al 112.")
CRISIS_THRESHOLD = 0.3  # low on purpose: a false alarm is better than a miss


def train_crisis_filter(pairs):
    """Detect messages similar to the crisis questions removed from the corpus."""
    crisis = [" ".join(q) for q in load_crisis_questions()]
    normal = [" ".join(q) for q, _ in pairs]
    crisis_filter = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                                  LogisticRegression(class_weight="balanced", max_iter=500))
    return crisis_filter.fit(crisis + normal, [1] * len(crisis) + [0] * len(normal))


class Chatbot:
    def __init__(self, model_name):
        pairs = load_pairs()
        train_pairs, _, _ = split_pairs(pairs)
        self.question_len = max(len(q) for q, _ in train_pairs)
        self.answer_len = max(len(a) for _, a in train_pairs) + 1
        self.question_vocab = Vocabulary.load(CHECKPOINTS / "question_vocab.json")
        self.answer_vocab = Vocabulary.load(CHECKPOINTS / "answer_vocab.json")
        self.model = keras.saving.load_model(CHECKPOINTS / f"{model_name}.keras")
        self.crisis_filter = train_crisis_filter(pairs)

    def reply(self, text):
        tokens = tokenize_question(text)
        # The model never answers crisis messages: a fixed text does.
        if self.crisis_filter.predict_proba([" ".join(tokens)])[0, 1] >= CRISIS_THRESHOLD:
            return CRISIS_ANSWER

        ids = self.question_vocab.encode(tokens)
        if all(i == UNK for i in ids):
            return NOT_UNDERSTOOD
        output = generate(self.model, pad([ids], self.question_len), self.answer_len)
        return join_answer(self.answer_vocab.decode(output[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="baseline_42", help="checkpoint name")
    chatbot = Chatbot(parser.parse_args().model)

    print("Escribe un mensaje, o 'salir' para terminar.")
    while True:
        try:
            text = input("\nTú:  ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() == "salir":
            break
        if text:
            print("Bot:", chatbot.reply(text))