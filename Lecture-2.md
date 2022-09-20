Lecture video: [link](https://www.youtube.com/watch?v=gqaHkPEZAew&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=2)

This lecture covers more about word vectors, word senses, and neural network classifiers.

## More about gradient descent to calculate/train word vectors

Reminder: we start with random word vectors. Take a large corpus. For each word, predict what words surround the center word using a probability distribution derived from the dot product between the center word and the context words. We "learn" by updating the word vectors so they predict the context words better.

Doing no more than this simple algorithm, this allows us to learn word vectors that well-capture word similarity in a word space. This is a **bag of words** model - a model that pays no attention to word order or position when estimating probability. This is fairly crude but still allows us to learn a lot about the properties of words.

We want a model that gives a reasonably high probability estimate to *all* words that occur in the context (at all often). Word2vec does this by placing words that are similar close to one another in the high-dimensional space. In a high-dimensional space, vectors can be close to many other vectors but close to them along different dimensions.

We calculate this via **gradient descent**. The idea is that from the current value of theta, we calculate the gradient J(theta), then take a small step in the direction of the negative gradient, updating theta. Then repeat. If you use a tiny step size, it make take a very long time to calculate the function. If the step size is much too big, you can **diverge** and start going to worse places. Our objectives are often not convex, but it generally turns out okay anyway.

![image](https://user-images.githubusercontent.com/3839100/191338342-36375848-dae5-47c5-acfc-cd94360bc15a.png)

This is the very simple gradient descent algorithm. Nobody uses it, and you should not use it either.

The problem is that J(theta) is a function of *all* windows in the corpus (often billions of words), so calculating the gradient of J(theta) is very expensive to compute. This is a bad idea for pretty much all neural nets.

Instead we will use **stochastic gradient descent**. We take a small batch (e.g. 32) center words, calculate an estimate of the gradient based on them, and use it to update your theta parameters. Now we can make a billion updates to the parameters as we pass through the corpus once, rather than only a single (but more accurate) update per pass through the corpus. We will use this algorithm everywhere.

It turns out this is not only a performance hack. The fact that stochastic gradient descent bounces around makes us learn better solutions that running the non-stochastic algorithm.

In each window, we have only at most 2m + 1 words (e.g. m = 5), so the gradient of J(theta) is very sparse.

"I like learning" -> `[0 0 0 ... 0 0 0 like 0 0 0 ... 0 0 0 I 0 0 0 ... 0 0 0 learning 0 0 0 ...]`

We might update only the word vectors that actually appear. We need either sparse matrix update operations to only update certain rows. (Note: mathematically these should be column vectors, but in all common deep learning packages including pytorch, word vectors are represented as row vectors. This is for efficiency - you can access an entire word vector as a single contiguous memory region.)

## Model variants

Use a single vector for a word, rather than two vectors averaged at the end. This is more complex to calculate because if the center word and context word are the same word, you have a messy case with a dot product `x . x`.

**Skip-grams** (SG) is the model we've been looking at - predict the context ("outside") words (position independent) given the center word.

**Continuous Bag of Words** (CBOW) predicts the center word from a bag of context words.

So far we've looked at naive softmax, which is simpler but more expensive to calculate. Particularly, calculating the denominator is quite expensive. Another option is **negative sampling**. We will train binary logistic regression models for both the true pair (the center word and a word in its context window) versus several noise pairs (the center word paired with a random word in the vocabulary).

![image](https://user-images.githubusercontent.com/3839100/191337934-44067e8b-25ee-4407-b434-c8c98459940a.png)

sigma(x) is the **sigmoid function**. We use the negated dot product for the j negative samples. We maximize the probability that the real outside word appears and minimize the probability that random words appear around the center word.

We also sample with P(w) = U(w)^(3/4)/Z. U(w) is the **unigram distribution** of words in the corpus (i.e. normalized count). This makes less frequent words be sampled more often as compared to a uniform distribution over the vocabulary.

t=23m10s