"""LSTM encoder-decoder for question answering, with optional attention."""
import keras
import numpy as np
from keras import layers

from data import END, PAD, START


def build_model(question_vocab_size, answer_vocab_size, attention, embedding_dim=64, latent_dim=128):
    """Return a model that predicts the next answer token at every position."""
    # Encoder: reads the question. The mask makes it skip the padding.
    question = layers.Input((None,), dtype="int32", name="question")
    question_mask = keras.ops.not_equal(question, PAD)
    x = layers.Embedding(question_vocab_size, embedding_dim, name="question_embedding")(question)
    encoder_outputs, h, c = layers.LSTM(latent_dim, return_sequences=True, return_state=True,
                                        name="encoder")(x, mask=question_mask)

    # Decoder: writes the answer, starting from the encoder memory.
    answer = layers.Input((None,), dtype="int32", name="answer")
    x = layers.Embedding(answer_vocab_size, embedding_dim, name="answer_embedding")(answer)
    x = layers.LSTM(latent_dim, return_sequences=True, name="decoder")(x, initial_state=[h, c])

    # Attention: each step also looks at every word of the question.
    if attention:
        context = layers.Attention(name="attention")([x, encoder_outputs], mask=[None, question_mask])
        x = layers.Concatenate(name="decoder_and_context")([x, context])

    next_token = layers.Dense(answer_vocab_size, activation="softmax", name="next_token")(x)
    
    return keras.Model([question, answer], next_token)


def generate(model, encoder_input, answer_len):
    """Write the answers token by token, always taking the most likely one."""
    n = len(encoder_input)
    decoder_input = np.full((n, answer_len + 1), PAD, dtype="int32")
    decoder_input[:, 0] = START
    finished = np.zeros(n, dtype=bool)

    for step in range(answer_len):
        probabilities = model.predict([encoder_input, decoder_input[:, :step + 1]], batch_size=256, verbose=0)
        token = probabilities[:, -1].argmax(axis=-1)
        decoder_input[:, step + 1] = np.where(finished, PAD, token)
        finished |= token == END

        if finished.all():
            break

    return decoder_input[:, 1:]