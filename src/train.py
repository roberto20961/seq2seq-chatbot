"""Train the model with and without attention, once per seed, and save the results."""
import argparse
import json

import keras

from data import PAD, ROOT, Vocabulary, load_pairs, make_arrays, split_pairs
from model import build_model

CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
MODELS = {"baseline": False, "attention": True}


def train(name, seed, train_data, val_data, vocab_sizes, args):
    keras.utils.set_random_seed(seed)
    model = build_model(*vocab_sizes, attention=MODELS[name])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  weighted_metrics=["accuracy"])

    # A weight of 0 leaves the padding out of the loss and the accuracy.
    x, x_answer, y = train_data
    x_val, x_answer_val, y_val = val_data
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True)
    history = model.fit(
        [x, x_answer], y, sample_weight=(y != PAD).astype("float32"),
        validation_data=([x_val, x_answer_val], y_val, (y_val != PAD).astype("float32")),
        batch_size=args.batch_size, epochs=args.epochs, callbacks=[stop], verbose=2)
    model.save(CHECKPOINTS / f"{name}_{seed}.keras")
    return history.history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    CHECKPOINTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    train_pairs, val_pairs, _ = split_pairs(load_pairs())
    question_vocab = Vocabulary.build([q for q, _ in train_pairs], min_count=2)
    answer_vocab = Vocabulary.build([a for _, a in train_pairs])
    question_len = max(len(q) for q, _ in train_pairs)
    answer_len = max(len(a) for _, a in train_pairs) + 1
    question_vocab.save(CHECKPOINTS / "question_vocab.json")
    answer_vocab.save(CHECKPOINTS / "answer_vocab.json")

    sizes = (len(question_vocab), len(answer_vocab))
    train_data = make_arrays(train_pairs, question_vocab, answer_vocab, question_len, answer_len)
    val_data = make_arrays(val_pairs, question_vocab, answer_vocab, question_len, answer_len)

    histories = {}
    for seed in args.seeds:
        for name in MODELS:
            print(f"\n=== {name}, seed {seed} ===")
            histories[f"{name}_{seed}"] = train(name, seed, train_data, val_data, sizes, args)
    (RESULTS / "history.json").write_text(json.dumps(histories, indent=2))