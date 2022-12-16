Lecture video: [link](https://www.youtube.com/watch?v=ptuGllU5SQQ&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=9)

This lecture covers self-attention and transformers.

Circa 2016, the de facto strategy in NLP was to 
* encode sentences with a bidirectional LSTM (e.g. the source sentence in a translation)
* define your output (the parse, sentence, summary, etc.) as a sequence, and use an LSTM to generate it
* use attention to allow flexible access to the "memory" of the LSTM

Today, we're not trying to motivate entirely new ways of looking at problems (like machine translation). Instead, we're trying to find the best building blocks to plug into our models and enable broad progress.

## Issue with recurrent models
### Linear interaction distance
RNNs are unrolled "left-to-right". This encodes linear locality: a useful heuristic! Nearby words often affect each other's meanings.

The problem is that RNNs take O(sequence length) steps for distant word pairs to interact. 

![image](https://user-images.githubusercontent.com/3839100/207995579-2cda8539-777d-4261-a04b-13b99c8f36cc.png)

This makes it hard to learn long-distance dependencies (due to gradient problems). The linear order of words is "baked in" to the model; we already know linear order isn't the right way to think about sentences.

### Lack of parallelizability
An RNN's forward and backward passes have O(sequence length) unparallelizable operations. GPUs can perform a bunch of independent computations at once. But future RNN hidden states can't be computed in full before past RNN hidden states have been computed. This inhibits training on very large datasets. This lack of parallelizability is an inherent part of the recurrent architecture.

If not recurrence, what can we use?

### Word windows

A **word window** model aggregates local contexts. This is also known as **1D convolution**, which we will cover later. The number of unparallelizable operations does not increase in proportion to the sequence length.

What about long-distance dependencies? Stacking multiple word window layers allows interaction between farther words. The maximum interaction distance = **sequence length / window size**. If your sequences are too long, you'll just ignore long-distance context.

![image](https://user-images.githubusercontent.com/3839100/207996652-46a7605c-3258-430e-9c82-a1f637913b72.png)

### Attention
Recall that **attention** treats each word's representation as a **query** to access and incorporate information from a **set of values**. We saw attention from the decoder to the encoder; today we'll think about attention within a single sentence.

In this model, all words in the second layer attend to all words in the previous layer. We can't parallelize in depth, but we can in time (sequence length). The maximum interaction distance is O(1), since all words interact at every layer.