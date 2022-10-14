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

The classification decisions for a transition are made of a few elements of our configuration: the top of the stack, the second word in the stack, the first word of the buffer, and the dependents of the left and right of the elements on the stack that are already in the sets of arcs. For each of those elements, we have the word, the POS, and possibly a dependency arc with a label. We concatenate these all together to get a neural representation of this configuration.

![image](https://user-images.githubusercontent.com/3839100/195932384-d786d9d2-9bac-4040-a155-f0b0d5fb8484.png)

#### Second win: Deep learning classifiers are non-linear classifiers

A very simple classifier is a **softmax classifier**. Traditional ML classifiers such as Naive Bayes, Support Vector Machines, logistic regression can only give **linear decision boundaries**.

![image](https://user-images.githubusercontent.com/3839100/195932814-52d9eb33-5530-446b-be3f-48081c237140.png)

Neural networks can provide nonlinear decision boundaries, which is much more powerful.

![image](https://user-images.githubusercontent.com/3839100/195933042-62acc168-bd79-4b52-b7bb-9623755c2b81.png)

Neural networks have a softmax layer at the top, but below that they have other layers of neural net. The classification decisions are linear w.r.t. the softmax at the top, but nonlinear w.r.t. the original space.

With a simple feed-forward neural net, we start with a dense representation of the input, put it through a hidden layer h = ReLU(Wx + b1), then an output layer y = softmax(Uh + b2). We calculate the log loss and back-propagate that to the embeddings. The inner layer moves the inputs around in an intermediate layer vector space so it can be easily classified with a (linear) softmax.

For NLP tasks we usually convert the 1-hot features (words) into our embeddings (dense input layer).

![image](https://user-images.githubusercontent.com/3839100/195933744-81c8f621-b67e-4f60-be88-ebb6a6ab1a9d.png)

Our neural dependency parser is very similar. The lecturer (Manning) found in 2014 that this worked very well despite being very simple. The dense representation allowed it to outperform other greedy parsers in both accuracy and speed.

![image](https://user-images.githubusercontent.com/3839100/195937780-30f67ff1-758a-462b-911b-6fa32954854d.png)

Since then, others, especially Google, built bigger, deeper networks with better hyperparameters, beam search, and **conditional random field** (CRF)-style inference. SyntaxNet and Parsey McParseFace (2016) had even better accuracy.

#### Graph-based dependency parsers

The alternative to a transition-based dependency parser is a graph-based dependency parser. This works by considering every pair of words (including ROOT) and calculating a score for the likelihood that one is a dependent of the other using a **minimal spanning tree** (MST). We need to know more than just what the pair of words are - we want the "context" as well.

In 2017 Manning worked on a neural graph-based dependency parser. It worked 1% better than the best Google neural transition-based dependency parser, but they are much slower (O(n^2) rather than linear).

### More about neural networks

### Language models (LMs)

### Recurrent neural networks (RNNs)