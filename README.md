# Seq2seq chatbot in Spanish

A small-talk chatbot in Spanish built on an LSTM encoder-decoder and trained from scratch with Keras, without pretrained models or external APIs.

The project also asks two questions: **does attention help here**, and **does a neural model beat a much simpler classifier?** On this dataset, the answer to both is no. The [results](#results) explain why.

## What it does

- Reads a message in Spanish and writes the answer token by token.
- Handles words it has never seen instead of crashing.
- Trains the same model with and without attention, using three random seeds each.
- Compares both with a TF-IDF and logistic regression classifier.
- Detects crisis messages and answers them with a fixed text and a helpline number instead of the model.

## Demo

A real conversation, including its mistakes:

```
Tú:  hola
Bot: Hola.

Tú:  cuantos años tienes?
Bot: No tengo edad, los bots no cumplimos años.

Tú:  como te llamas
Bot: No tengo nombre.

Tú:  eres una ia?
Bot: El mundo de la tecnología es fascinante.

Tú:  que es data augmentation?
Bot: Disculpa.
```

## How it works

```mermaid
flowchart LR
    Q["Message"] --> F{"Crisis?"}
    F -- "yes" --> H["Fixed help text"]
    F -- "no" --> E["Encoder LSTM"]
    E -- "final memory" --> D["Decoder LSTM"]
    E -. "one output per word" .-> A["Attention (optional)"]
    D -.-> A
    A -.-> S["Softmax"]
    D --> S
    S -- "next token" --> D
    S --> R["Answer"]
```

1. **Encoder.** An LSTM reads the question and summarizes it in its final memory.
2. **Decoder.** A second LSTM starts from that memory and predicts one token at a time. Each token becomes the input of the next step, until the model predicts the end of the answer.
3. **Attention (optional).** At each step, the decoder also looks at every word of the question instead of relying only on the summary.

During training the decoder receives the correct previous token (teacher forcing). When chatting, it receives its own prediction.

**Data.** The [Microsoft personality chat dataset](https://github.com/microsoft/botframework-cli/blob/main/packages/qnamaker/docs/chit-chat-dataset.md), in Spanish and with the "professional" personality. After cleaning, it has 18,343 different questions and 82 possible answers, split into 14,674 for training, 1,834 for validation and 1,835 for testing.

## Design decisions

- **Padding does not count.** It is left out of the loss, the accuracy, the encoder and the attention. In the first version of this project, a model that predicted nothing but padding already reached 57.5% validation accuracy.
- **The whole answer must match.** Accuracy per token is about 99%, but it is measured with the correct previous token as input. The results below count an answer as correct only if the full generated sentence is right.
- **The vocabulary comes only from the training set.** Words that appear once become `<unk>`, so the model learns what to do with unknown words.
- **Questions are normalized, answers are not.** Questions lose accents, case and punctuation. Answers keep them, so the bot writes properly.
- **The chat uses the model without attention.** Both reach the same accuracy, so the simpler one wins.
- **Crisis messages are kept away from the model.** A model that can be wrong should not improvise there. The 240 questions of this kind in the dataset were removed from training and are used to build a filter that returns a fixed text instead.

## Results

Exact answers on the 1,835 test questions, none of which appear in the training set:

| Model | Parameters | Exact answers |
|---|---|---|
| LSTM encoder-decoder | 368k | 95.1% ± 0.2 |
| LSTM encoder-decoder with attention | 396k | 95.0% ± 0.2 |
| TF-IDF + logistic regression | – | **96.4%** |

Mean and standard deviation over three seeds. The classifier has no random component.

![Validation loss with and without attention](results/validation_loss.png)

- **Attention does not improve accuracy.** It learns slightly faster during the first epochs, but both models end up in the same place. Questions have 14 words at most, so the encoder summary is enough.
- **The classifier wins.** With only 82 possible answers, the task is choosing an answer rather than writing one. A seq2seq model makes sense when the output cannot be picked from a list, as in translation or summarization.

## How to run it

Tested with Python 3.12 on Ubuntu, without a GPU.

```bash
git clone https://github.com/roberto20961/seq2seq-chatbot.git
cd seq2seq-chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/train.py      # trains the six models, about 8 minutes on a laptop CPU
python src/evaluate.py   # prints the table above and writes the results/ folder
python src/chat.py       # talk to the chatbot
```

To chat with the attention model, use `python src/chat.py --model attention_42`.

## Structure

```
├── data/              dataset and its license
├── results/           metrics, training history, errors and plot
└── src/
    ├── data.py        cleaning, split, vocabulary and sequences
    ├── model.py       encoder, decoder, attention and generation
    ├── train.py       training with several seeds
    ├── evaluate.py    test accuracy, comparison and plot
    └── chat.py        chat in the terminal and crisis filter
```

## Limitations

- **It only knows 82 answers.** Outside small talk, it replies with something unrelated.
- **The test is easier than a real conversation.** Many test questions are variations of training questions, so 95% does not carry over to free chat.
- **It has no memory.** Each message is answered on its own.
- **Generation is not optimized.** The whole model runs again for every new token. This is fine for short answers, but storing the decoder state would be faster.
- **The crisis filter is a precaution, not a safety system.** It is a simple classifier and can miss messages.

## Origin and credits

This project started as an optional assignment for the Machine Learning course at the University of Granada, developed with Izan Morales Castelar. That version was a notebook trained on 16 sentence pairs. This one keeps the encoder-decoder idea and replaces the data, the preprocessing, the training and the evaluation.

The dataset belongs to Microsoft and is distributed under the MIT license, included in `data/LICENSE-microsoft.txt`.
