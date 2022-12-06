Lecture video: [link](https://www.youtube.com/watch?v=gKD7jPAdbpE&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=8)

The majority of this lecture covers the final project, which doesn't apply to us.

# Attention
Recall our sequence-to-sequence model with attention from the [previous lecture](https://github.com/bancron/stanford-cs224n/wiki/Lecture-7). We use the encoder as before; at each time step through the decoder, we will compute a new hidden representation, and use that hidden representation to look back at the encoder. We work out some similarity function between the encoder hidden states and the decoder hidden state to find attention scores (probability weights). We compute an attention distribution, and use a weighted average of the encoder RNN hidden states to get a new attention output layer, and use both that and the decoder RNN's output to calculate the next output word.

Why do we need both the encoder and decoder RNNs trained separately rather than using a single RNN? One reason is that for machine translation, one sequence is in the source language and the other is in the target language. The argument of the LSTM is that it's good at maintaining history through multiple steps, but it's been shown that attention is more effective at addressing elements of the past state.

Why not have **self-attention** from the decoder RNN back to previous states of itself? That's actually a good idea, and will be covered later in this series.

## Attention in equations
We have the encoder hidden states. On time step *t* we have the decoder hidden state. We want to get attention scores how much the decodec pays attention to each state of the encoder. We then put those through softmax to get a probability distribution. We construct a new vector which is a weighted sum of the encoder hidden states to get the attention output. Finally, we concatenate the attention output with the decoder hidden state and use that in the seq2seq model.

![image](https://user-images.githubusercontent.com/3839100/206039794-101fb2d8-9f9e-4a90-8945-3c370673160b.png)

