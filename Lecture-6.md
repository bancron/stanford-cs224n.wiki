Lecture video: [link](https://www.youtube.com/watch?v=0LixFSa7yts&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=6)



## RNN Language Models

Recall that last lecture we learned about language models, n-gram language models, and recurrent neural networks (RNNs).

![image](https://user-images.githubusercontent.com/3839100/195952197-bc426254-d088-4420-b786-c7a3f44eab50.png)

We take a sequence of words, convert them to word embeddings, and then run the recurrent layer where at each point we have a previous hidden state, then feed the previous hidden state and the encoding of the word into the next hidden state. Based on that we compute a new hidden state to pass into the next word in the sequence. At each time step, we also generate an output by feeding the hidden layer into a softmax layer, which gives us a probability distribution over words.

#### Training

How do we train this? We take a large corpus of text (long sequence of words). We feed it into the RNN-LM: take prefixes of that sequence, and based on the prefix, calculate the probability distribution of the word that comes next. Then we train the model using the loss function **cross-entropy loss**, the the negative log likelihood, between the predicted word and the true next word. Then we average this over all time steps to get the overall loss for the entire training set.

![image](https://user-images.githubusercontent.com/3839100/196284628-96b99acd-e34a-4ce0-8d97-808ebe0ab1d5.png)

This is known as "**teacher forcing**". We will start with a prefix (e.g. "the students"), then predict one time step forward. After that we set the prefix to e.g. "the students opened": resetting the state to what actually happened in the corpus (ignoring, for example, if the model did not predict "opened"). 

Computing the loss and gradients across the entire corpus at each step is too expensive. In practice, we cut it into smaller pieces such as sentences or documents, compute gradients from those, update the weights, and repeat. We also typically use a batch of sentences such as 32 sentences of a similar length rather than just a single one.

#### Backpropagation for RNNs

What is the derivative of Jt(θ) w.r.t. the *repeated* weight matrix Wh? We look at it in each position and calculate the partials of Jt with respect to Wh in position t=1, t=2 etc, and sum up all of those partials.

![image](https://user-images.githubusercontent.com/3839100/196286036-7a1f81f9-de74-483a-8e33-32b6a9bc9fb3.png)

The gradient w.r.t. a repeated weight is the sum of the gradient w.r.t. each time it appears.
 
## Other uses of RNNs

## Exploding and vanishing gradients

## LSTMs

## Bidirectional and multi-layer RNNs