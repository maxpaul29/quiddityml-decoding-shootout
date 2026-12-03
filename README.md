# Decoding shootout

[![Built on QuiddityML](https://img.shields.io/badge/Built%20on-QuiddityML-e8b44a)](https://quiddityml.com)

The same trained model can write a loop of repeated words or a stream of made-up ones, depending only on how you pick each next token. Write five decoders from greedy search to beam search, and measure what each one trades.

![Decoding shootout](images/step-2.png)
![Decoding shootout](images/step-6.png)
![Decoding shootout](images/step-9.png)

## What I found

Greedy decoding and beam search fell into loops because they repeatedly favored the most probable next characters or sequences, often reinforcing repetitive patterns. Temperature controls the randomness of the predictions, higher values make them more diverse, while lower values make them more deterministic. Top-k restricts sampling to the k most likely tokens, whereas top-p considers the smallest set of tokens whose cumulative probability reaches a given threshold.

I would choose Top-k sampling (k=5) for this model because it provides a good balance between repetition (0.30) and real-word rate (0.59). Temperature 0.6 achieves a slightly higher real-word rate (0.61), but produces more repetitions (0.38). Top-p 0.9 reduces repetition further but generates fewer real words (0.39).

The most likely text produces poor reading because choosing the locally most probable next character repeatedly does not guarantee coherent sentences.

## What I built

Your generation loop decodes one model with five decoders from greedy search to beam search. Your two measures show the trade between repeating and making words up.

## Skills

- Decoding
- Sampling
- Beam search
- Text generation

## Run it

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb
```

---

Built step by step on [QuiddityML](https://quiddityml.com), the ML course where you learn by building. Natural Language Processing, Unit 5: Language Modeling.
