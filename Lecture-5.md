Lecture video: [link](https://www.youtube.com/watch?v=PLryWeHPcBs&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=5)

This lecture covers **language models** and **recurrent neural networks** (as well as the remainder of neural dependency parsing).

### Neural dependency parsing (continued)

Reminder: transition-based dependency parsers are an efficient linear-time method for giving the syntactic structure of natural language text. Their biggest disadvantage is its use of **indicative features** - checking some condition, e.g. "the word on top of the stack is 'good' and it's an adjective". 
1. The features are sparse.
2. The features are incomplete. There are certain features that will exist, and certain features that won't exist because it wasn't in the training data.
3. The computation is expensive. More than 95% of parsing time is consumed by computing the values of these features.

With a neural approach, we can learn a dense and compact feature representation. We will still have a stack and a buffer, and run the same transition sequence, but rather than representing the configuration of the stack and buffer by having several million symbolic features, we will summary the configuration as a dense vector (with dimensionality of maybe one thousand). This has unlabeled and attachment scores on par with graph-based parsers but is two orders of magnitude faster.

#### First win: distributed representations
We represent each word as a d-dimensional vector (word embedding). Similar words are expected to have close vectors. The **part-of-speech** tags (POS) and **dependency labels** are also represented as d-dimensional vectors. NNS (plural noun) should be close to NN (singular noun).



### More about neural networks

### Language models (LMs)

### Recurrent neural networks (RNNs)