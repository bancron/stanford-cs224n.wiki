Lecture video: [link](https://www.youtube.com/watch?v=rmVRLeJRkl4&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=1)

This lecture is about the surprising result that word meaning can be represented really well by a large vector of real numbers.

#### Human language and word meaning

Language is a social system, constructed and interpreted by people. Human languages are great as an adaptive system for human beings, but difficult for computers to understand.

In the last decade, machine translation has gotten to a place where it works pretty well. Previously this was a difficult human task.

The single biggest development in NLP recently was GPT-3 - a **large language model (LLM)**. It’s the first step on the path to “universal models” - if you train up one very large model on all the data in the world, it will have knowledge of the world, human languages, how to do tasks, etc., and you can apply it to many different things rather than having a separate classifier and model for each task. 

It basically works by taking text and predicting the next word, one word at a time. This can do many surprising things, e.g. translate human language sentences into SQL.

What is meaning? **Denotational semantics** is a term for the idea that meaning is a pairing between a signifier (symbol) and the signified (idea or thing). NLP has often used dictionaries and thesauruses. A common one is Wordnet (contained in NLTK), which uses synonym sets and **hypernyms** (e.g. bird and animal are hypernyms of pigeon). This misses some nuance, is impossible to keep up to date, and can’t compute accurate word similarity.

In traditional NLP, we regard words as discrete symbols - “hotel”, “conference”, “motel” - a localist representation, represented by **one-hot vectors**. e.g.
```
motel = [0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0]
hotel = [0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0]
```

These two vectors are orthogonal. There is no natural notion of similarity for one-hot vectors.

People have tried to calculate similarity based on synonyms, but they tended to fail badly from incompleteness. Instead we’re going to learn to encode similarity in the vectors themselves.

**Distributional semantics** is the idea that a word’s meaning is given by the words that frequently appear close to it. “You shall know a word by the company it keeps” – J.R. Firth 1975. This is a very computational sense of semantics which is used successfully in many deep learning systems.

When a word w appears in a text, its **context** is the set of words that appear nearby (within a fixed-sized window).

![word-context](https://user-images.githubusercontent.com/3839100/190022288-f201b083-b436-4c9e-8ff7-16d8703050fc.png)

A particular instance of a word is a **token** of the word e.g. “banking” above. The word “banking” across instances is a **type**.

We want to build up a dense real-valued vector that represents the meaning of the word. It will be useful for predicting other words that appear in similar contexts.
```
banking = [0.286, 0.792, -0.177, ...] (common size is 300-dimensional vectors).
```
These are also known as **word embeddings** because when we have a whole bunch of words, these representations place them all into a high-dimensional space - they are “embedded” in that space.

#### Word2vec introduction



#### Word2vec objective function gradients

#### Optimization

#### Mini-deep dive into word vectors