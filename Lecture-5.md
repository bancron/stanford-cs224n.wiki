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

#### Regularization
We are building model with a huge number of parameters. Almost all neural models have a **regularized** loss function over all parameters θ, e.g. L2 regularization. The regularization term sums the square of every parameter in the model. This means that parameters will only be nonzero if they're useful. (The penalty is calculated once per parameter rather than once for each example.) We do this to prevent **overfitting** when we have a lot of features. Overfitting is when the training error continues to decrease, but on new data (test data) the error eventually starts getting worse - the parameters of the model are very good at predicting the training examples, but don't generalize to new examples.

The classic view of regularization is slightly outmoded and wrong for neural networks. For modern large neural networks, hugely overfitting on the training data isn't a problem, but we nonetheless need regularization to make sure that the models generalize well to independent test data.

![image](https://user-images.githubusercontent.com/3839100/195940906-3a22728d-2f07-41a3-80da-336347357af4.png)

 We need to work out how much to regularize here with the λ parameter. L2 regularization is not powerful enough, so we will use another technique called **dropout** to avoid **feature co-adaptation**. When training a model, for each batch, for each neuron in the model, you drop 50% of its inputs (zero out elements of the layers). At test time you keep all the model weights but halve them. We avoid features that are only useful in the presence of other features because features are being randomly dropped. This makes each layer a kind of middle ground between Naive Bayes (where all the weights are set independently) and logistics regression models (where weights are set in the context of all the others).

This can be thought of as a form of **model bagging** (like an **ensemble model**). Another way to look at it is that dropout is a strong, feature-dependent regularizer.

For the backward pass, we preserve the dropout (no gradient is going through the values that were dropped out). In a particular batch, we are only training weights that were not dropped out. We can regularize different layers different amounts, e.g. only drop the first layer inputs a bit (15% or not at all) while other layers are regularized more (50%), or even more complicated approaches.

#### Vectorization

Use vectors and matrices, not for loops! You get a speed gain of an order of magnitude on a CPU (and two orders of magnitude on a GPU).

#### Non-linearities

We have to have non-linearities in neural nets because multiple linear transformations, composed, can be collapsed into a single linear transformation. We get no additional power by having more linear layers.

The classic non-linearity is the logistic/sigmoid function, which maps any real number onto the range (0, 1). One disadvantage is that it moves everything into the positive space, so a varient of the sigmoid is tanh (hyperbolic tan). Tahn is just a rescaled and shifted logistic curve which maps symmetrically into (-1, 1).

These have exponentials and are slow and expensive to compute. The hard tanh flatlines at y = -1 for x < -1, then is y = x until 1, and y = 1 if x > 1. We're not getting any discrimination above a certain value. This led into the most widely used nonlinearity, ReLU (Rectified Linear Unit). This is y = max(x, 0).

![image](https://user-images.githubusercontent.com/3839100/195943149-5d9c25b9-cf9b-4ba5-bcff-cc168ea767ef.png)

Logistic and tahn and used in various places (e.g. to get a probability) but are no longer the defaults for making deep networks. ReLU networks train quickly and perform well due to a good gradient backflow. People have also tried "leaky ReLU" where x < 0 is slightly negatively sloped, "parametric ReLU" where the negative part is learned, and "Swish" which dips a bit before becoming linear, but they don't help all that much, so people usually use ReLU.

#### Parameter initialization

In almost all cases, we must initialize the weights to small random values rather than zero. This avoids symmetries that prevent learning and specialization. It's fine to set bias weights to zero. We want to choose all other weights in the Uniform(-r, r) range, with r chosen so that numbers get neither too big nor too small. **Xavier initialization** chooses r based in on the fan-in (n[in] is the previous layer size) and fan-out (n[out] is the next layer size). The need for this is removed with the use of layer normalization.

#### Optimizers

Usually stochastic gradient descent will work just fine. However, this often requires hand-tuning the learning rate. There are a series of more sophisticated "adaptive" optimizers that can keep track of how much gradient there was for different parameters, and make decisions about how much to adjust the weights when performing a gradient update. Some of these are Adagrad, RMSprop, Adam, SparseAdam, etc. (No details given on these.) Adam is a fairly good, safe place to begin in many cases.

On the other hand, we can use a constant learning rate. Try around 0.001 to start - we want to get the right order of magnitude. Too big and your model may diverge or not converge; too small and your model may train very, very slowly. Better results can generally be obtained by allowing learning rates to decrease as you train. We can do this by hand by e.g. halving the learning rate each k **epochs**. (An epoch is a pass through the entire *shuffled* training data.) There are also fancier methods like cyclic learning rates. Adam also needs an initial learning rate.

### Language models (LMs)

### Recurrent neural networks (RNNs)