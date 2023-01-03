Lecture video: [link](https://www.youtube.com/watch?v=j9AcEI98C0o&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=10)

Transformers and pretraining.

## Subword modeling
So far we've made an assumption about the language's vocabulary. We assume there is a fixed vocabulary of tens of thousands of words, and any *novel* word seen at test time are mapped to a single UNK token. We can't interpret unseen words such as variations ("taaaasty"), misspellings ("laern"), or novel items ("Transformerify").

Finite vocabulary assumptions make even less sense in languages with complex **morphology**. Swahili verbs can have hundreds of conjugations, each encoding a wide variety of information (tense, mood, definiteness, negation, information about the object, ...).

### The byte-pair encoding algorithm

Subword modeling in NLP encompasses a wide range of methods for reasoning about structure below the word level - parts of words, characters, bytes. The dominant modern paradigm is to learn a vocabulary of **parts of words (subword tokens)**. At training and testing time, each word is split into a sequence of known subwords.

## Motivating model pretraining from word embeddings

## Model pretraining three ways
### Decoders
### Encoders
### Encoder-Decoders

## What do we think pretraining is teaching?

## Very large models and in-context learning

7m32s