"""Compare the trained models with a simple classifier on the test questions."""
import json

import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import Vocabulary, join_answer, load_pairs, make_arrays, split_pairs
from model import generate
from train import CHECKPOINTS, MODELS, RESULTS


def classifier_answers(train_pairs, test_pairs):
    """Choose one of the known answers with TF-IDF and logistic regression."""
    classifier = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"\S+"),
                               LogisticRegression(alpha=0.05, max_iter=500))
    classifier.fit([" ".join(q) for q, _ in train_pairs],
                   [join_answer(a) for _, a in train_pairs])
    return list(classifier.predict([" ".join(q) for q, _ in test_pairs]))


def plot_validation_loss(histories, path):
    """Plot the validation loss of both models, averaged over the seeds."""
    styles = {"baseline": ("Without attention", "#257de0"), "attention": ("With attention", "#f47230")}
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, (label, color) in styles.items():
        runs = [h["val_loss"] for key, h in histories.items() if key.startswith(name)]
        epochs = min(len(run) for run in runs)
        mean = np.mean([run[:epochs] for run in runs], axis=0)
        ax.plot(range(1, epochs + 1), mean, label=label, color=color, linewidth=2)
    ax.set_yscale("log")
    ax.set_yticks([1, 0.3, 0.1, 0.03], ["1", "0.3", "0.1", "0.03"])
    ax.minorticks_off()
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss (log scale)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    train_pairs, _, test_pairs = split_pairs(load_pairs())
    question_vocab = Vocabulary.load(CHECKPOINTS / "question_vocab.json")
    answer_vocab = Vocabulary.load(CHECKPOINTS / "answer_vocab.json")
    question_len = max(len(q) for q, _ in train_pairs)
    answer_len = max(len(a) for _, a in train_pairs) + 1
    questions, _, _ = make_arrays(test_pairs, question_vocab, answer_vocab, question_len, answer_len)
    expected = [join_answer(a) for _, a in test_pairs]

    # Exact answer: the whole generated sentence must match the expected one.
    metrics, errors = {}, []
    for name in MODELS:
        scores = {}
        for path in sorted(CHECKPOINTS.glob(f"{name}_*.keras")):
            output = generate(keras.saving.load_model(path), questions, answer_len)
            answers = [join_answer(answer_vocab.decode(ids)) for ids in output]
            scores[path.stem] = float(np.mean([a == e for a, e in zip(answers, expected)]))
            if not errors and name == "attention":
                errors = [{"question": " ".join(q), "expected": e, "generated": a}
                          for (q, _), e, a in zip(test_pairs, expected, answers) if a != e]
        values = list(scores.values())
        metrics[name] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "runs": scores}
        print(f"{name:10s} {100 * np.mean(values):.1f}% ± {100 * np.std(values):.1f}  "
              f"({len(values)} seeds)")

    answers = classifier_answers(train_pairs, test_pairs)
    metrics["classifier"] = {"mean": float(np.mean([a == e for a, e in zip(answers, expected)]))}
    print(f"classifier {100 * metrics['classifier']['mean']:.1f}%")

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "errors.json").write_text(json.dumps(errors, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    histories = json.loads((RESULTS / "history.json").read_text())
    plot_validation_loss(histories, RESULTS / "validation_loss.png")