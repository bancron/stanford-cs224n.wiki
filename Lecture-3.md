Lecture video: [link](https://www.youtube.com/watch?v=X0Jw4kgaFlg&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=3)

This lecture covers math details of doing neural net learning, starting with doing gradients by hand using matrix calculus, then algorithmically using the backpropagation algorithm.

## Named Entity Recognition

Named Entity Recognition (NER) is the task of finding and classifying names in text. For example,

```
Paris Hilton was arrested in the Hilton Hotel in Paris in April 1989.
PER   PER                        LOC    LOC      LOC      DATE  DATE
```

There are advanced ways of doing this, but one simple way of doing this with a simple neural network is to take word vectors, classify each word within its **context window** of neighboring words, and put those through a neural network layer and feed it through a logistic classifier.

For example, if Paris is the center word and we have a window of size 2:
```
the museums in [Paris] are amazing to see
    1       2  3       4   5
```
We concatenate the vectors for these 5 words into a column vector x ∈ ℝ^5d.