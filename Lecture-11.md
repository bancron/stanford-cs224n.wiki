Lecture video: [link](https://www.youtube.com/watch?v=NcqfHa0_YmU&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=11)

This lecture covers question answering.

# Question answering
The goal of question answering (QA) is to build systems that automatically answer questions posed by humans in natural language. The earliest QA systems dated back to the 1960s.

There are many types of QA problems that can require different techniques. A system may build on information sources such as a text passage, all Web documents, knowledge bases, structured databases, tables, images, etc. The question type could be factoid vs non-factoid, open-domain vs closed-domain, simple vs complex/compositional, etc. The answer type may be a short segment of text, a paragraph, a list, yes/no, etc.

There are many examples including Google search and Alexa. Another example: IBM Watson beat two Jeopardy champions in 2011.

In the deep learning era (as of 2021), almost all state-of-the-art question answering systems are built on top of end-to-end training and pretrained language models.

This lecture will mostly focus on how to answer questions based on **unstructured text**.

Knowledge-based QA can answer questions over a large database. These solutions convert the question into a logical form, then execute it against the database to give the final answer.

Visual QA, another class of problems, answers questions based on images. This requires an understanding of both the question and the image.

# Reading comprehension
Reading comprehension means comprehending a passage of text and answering questions about it.
* (P, Q) -> A

Why do we care about this problem? It's useful for many practical applications. Reading comprehension is an important testbed for evaluating how well computer systems understand human language. Wendy Lehnert 1977: "Since questions can be devised to query any aspect of text comprehension, the ability to answer questions is the strongest possible demonstration of understanding."

Many other NLP tasks can be reduced to a reading comprehension problem.

One example is information extraction. Given a paragraph about Barack Obama, ask "Where did Barack Obama graduate from?" This could be parsed as (Barack Obama, educated_at, ?).

Another example is semantic role labeling. Given one sentence, figure out who did what to whom. "UCD finished the 2006 championship as Dublin champions by beating St Vincents in the final." Who finished something? -> UCD. What did someone finish? -> The 2006 championship.

# Stanford question answering dataset (SQuAD)
This was collected in 2015 and consists of 100k (passage, question, answer) triples. Large-scale supervised datasets are also a key ingredient for training effective neural models for reading comprehension.

The passages are selected from English Wikipedia, usually 100-150 words. The questions are crowd-sourced. Each answer is a short segment of text (**span**) in the passage. This is a limitation - not all the questions can be answered in this way.

SQuAD still remains the most popular reading comprehension dataset; it is "almost solved" (as of 2021) and the state-of-the-art exceeds the estimated human performance.

There are two evaluation metrics: **exact match** (0 or 1), and **F1** (partial credit). For development and testing sets, 3 gold answers are collected, because there could be multiple plausible answers. We compare the predicted answer to *each* gold answer (stop words and punctuation are removed) and take the maximum scores. Finally, we take the average of all the examples for both exact match and F1 to get the overall score. Estimated human performance: EM = 82.3, F1 = 91.2.

Example: 
* Q: What did Tesla do in December 1878?
* A: {left Graz, left Graz, left Graz and severed all relations with his family}
* Prediction: {left Graz and severed}
* Exact match: max{0, 0, 0} = 0
* F1: max{0.67, 0.67, 0.61} = 0.67

# Neural models for reading comprehension
How can we build a model to solve SQuAD? N.B. we are going to use *passage, paragraph and context*, as well as *question* and *query* interchangeably. 