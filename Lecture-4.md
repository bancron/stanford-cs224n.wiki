Lecture video: [link](https://www.youtube.com/watch?v=PSGIodTN3KE&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=4)

This lecture covers dependency parsing.

## Syntactic structure - consistency and dependency

The basic unit of sentence structure is words: "the", "cat", "cuddly", "by", "door". These have a part of speech: "cat" is a noun, "by" is a preposition, "cuddly" is an adjective. "The" is a **determiner**: other words in this category include "an", "this", "that", "every". They have a "determinative" function of picking out which cat they are referring to.

We combine words into phrases: "the cuddly cat" is a **noun phrase**, "the door" is as well, and "by the door" is a **prepositional phrase**.

Phrases can combine into bigger phrases: "the cuddly cat by the door" is a larger noun phrase.

Linguists often represent sentences as **context-free grammars**.

## Dependency grammar and treebanks

### Constituency grammars
Phrase structure organizes words into nested constituents.

Lexicon:
```
N -> dog | cat | crate
Det -> a | the
P -> in | on | by | behind
V -> talk | walked
Adj -> cuddly | large | barking
```

Grammar:
```
NP -> Det (Adj)* N (PP)
PP -> P NP
VP -> V PP
```

* Tokens in parens are optional (0 or 1).
* `*` is the **Kleene star** which means repeat the token any number of times, including 0.

Possible realizations of this grammar:
```
the cat
a dog
a large dog
a barking dog in a crate
a cuddly cat by the door
the large crate on the large table
talk to the cat
walked behind the crate
```

### Dependency grammars

Around 2000, NLP people have moved to using dependency grammars.

## Transition-based dependency parsing

## Neural dependency parsing