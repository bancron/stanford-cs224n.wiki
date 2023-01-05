Lecture video: [link](https://www.youtube.com/watch?v=1uMo8olr5ng&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=12)

This lecture covers Natural Language Generation. Lecturer: Antoine Bosselut.

# Natural language generation

Natural Language Generation (NLG) is a sub-field of NLP. It is focused on building systems that automatically produce *coherent* and *useful* written or spoken text for human consumption.

NLG systems are already changing the world we live in. Machine translation is the classical example of an NLG task. Dialog systems, like Siri and Alexa, are another example that contain neural NLG systems. Document summarization, which gathers data from multiple sources and generates a meaningful summary, is another example, e.g. summarizing emails, meetings, or scientific papers.

These modalities aren't limited to text-in, text-out. The original formulation was data-to-text generation, starting from a table, knowledge graph, or data stream. There has also been a lot of recent work in visual description, e.g. a paragraph-level description of a photo, or a stream of descriptions of a video.

We have also seen NLG systems being developed in creative generation, e.g. helping to write short stories, blog posts, poems, or even full books.

#### What is NLG?
Any task involving text production for human consumption requires natural language generation. Deep Learning is powering next-gen (as of 2021) NLG systems.

# Formalizing NLG: a simple model and training algorithm
## Basics of NLG
In autoregressive text generation models, at each time step *t*, our model takes a sequence of tokes of text {y}<t and outputs a new token y-hat[t] conditioned on the input. The next token is fed back into the input to continue generation.

At each time step *t*, our model computes a vector of scores for each token in our vocabulary S (of dimensionality V).

![image](https://user-images.githubusercontent.com/3839100/210891239-f0108b90-a946-4bf1-aa18-d89ab4b622b5.png)

Then, we compute a probability distribution P over w (member of V) using these scores.

![image](https://user-images.githubusercontent.com/3839100/210891354-6d935ea1-74db-46d3-9278-07058335a2df.png)

(Sometimes the w is omitted from this equation, but it is still predicting that y[t] = w.)

10m48s