Lecture video: [link](https://www.youtube.com/watch?v=wzfWHP6SXxY&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=7)

# Machine translation
Machine translation is the task of translating a sentence x from one language (the **source language**) to a sentence y in another language (the **target language**).

#### Pre-neural machine translation

During the cold war in the 1950s, researchers tried to translate Russian to English. The experiments did not go well. People didn't really understand either computer science or linguistics very well then. They used rule-based systems and dictionary look-up.

People resumed trying machine translation in the mid 1990s, trying to learn a *probabilistic model* from *data*. Suppose we want to find the best English sentence y given French sentence x: argmax[y]P(x|y). We can use Bayes rule to break this down into two components to be learned separately: argmax[y]P(x|y)P(y).

P(x|y) is a translation model focused on *fidelity* which gives a probability of words or phrase being translated between the two languages, without worrying about the word order in the target language. This is learned from parallel data (both languages). P(y) is a language model focused on *fluency*, which can be learned from monolingual data.



# Sequence-to-sequence

# Attention

# Tips for building neural network systems