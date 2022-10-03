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

Around 2000, NLP people have moved to using dependency grammars. The idea is to take a sentence, and for each word, say what other words **modify** it.

```
Look in the large crate in the kitchen by the door.
crate -> the
crate -> large
kitchen -> the
door -> the
look -> crate
in -> crate
in -> kitchen
by -> door
crate -> kitchen
crate -> door
```

![image](https://user-images.githubusercontent.com/3839100/193691065-584739f2-6154-4d94-a2cc-5df5c23c0b5c.png)


Draw an arrow from the **head** to the **dependent**: the thing that modifies or specifies the head.

You might think that the preposition is the head of the prepositional phrase: "in the crate" headed by "in". But we're going to use dependency grammars which follow the framework of **universal dependencies**, a framework (created by the lecturer Manning) which gives a common dependency grammar over many human languages. Some languages use prepositions, others use case markings (genitive, dative, etc). So "in the crate" is treated like a case-marked noun.

Why do we care about syntactic structure? Human languages can communicate very complex ideas by composing words together into bigger units. We can't just choose a single word and say it very expressively. The listener doesn't receive the syntactic structure directly - they just get a sequence of words. They need to be able to work out which words modify which other words, and reconstruct the structure and hence the meaning of the sentence. In the same way, we need our clever neural net models to understand the structure of the sentence so that they can interpret the language correctly.

The structure (syntax) can change the meaning. Which sentences can be ambiguous depends on the details of the language, e.g. case markings, word orderings.

#### Syntactic ambiguity

Here are some syntactically ambiguous sentences in English:
* San Jose cops kill man with knife
    * "The cops used the knife to kill" interpretation:
        * kill -> cops
        * kill -> man
        * kill -> knife
    * "the man had a knife" interpretation:
        * kill -> cops
        * kill -> man
        * man -> knife

When there is a prepositional phrase late in the sentence, it can be interpreted as modifying a noun phrase that comes before it, or a verb that comes before it. There are such **attachment ambiguities** in prepositional phrases throughout our sentences. But usually we have no trouble resolving them because our brains are very good at considering the possible interpretations and picking the one that makes sense in context. There are other ambiguities in languages besides English, e.g. in Chinese prepositional phrases are placed immediately before a verb that they modify, but they do have other ambiguities.

* Scientists count whales from space
    * "there are whales in space" interpretation
        * whales -> space
    * "the counting happens in space" interpretation
        * count -> space

This sentence has 5 prepositional phrases. We can attach the phrase to anything to its left, as long as there are no crossing edges (arrows).
* The board approved [its acquisition] [by Royal Trustco Ltd.] [of Toronto] [for $27 a share] [at its monthly meeting].
    * approved -> acquisition
    * Royal Trustco -> Toronto
    * share -> acquisition
    * meeting -> approved

![image](https://user-images.githubusercontent.com/3839100/193691494-2ff2981c-4670-41aa-90be-555d95427c8c.png)

Human language sentences are extremely ambiguous. If we have k prepositional phrases, the number of possible parses are given by **[Catalan numbers](https://en.wikipedia.org/wiki/Catalan_number)**, an exponentially growing series which arises in many tree-like contexts. This is bad news if we want to calculate parses by enumerating them all.

Compare this to the grammars used in e.g. compilers: they are made to be unambiguous, or at worst resolve ambiguities by always choosing one parse tree over another. The question "what does this `else` clause modify?" is unambiguous to answer.

#### Coordination scope ambiguity

* Shuttle veteran and longtime NASA executive Fred Gregory appointed to bard.
    * [Shuttle veteran] and [longtime NASA executive Fred Gregory] appointed to bard.
        * 2 people
    * [Shuttle veteran and longtime NASA executive Fred Gregory] appointed to bard.
        * 1 person

![image](https://user-images.githubusercontent.com/3839100/193692463-b2807005-7335-4540-9357-13a0f8a96ba0.png)

* Doctor: no heart, cognitive issues
    * [No heart], [cognitive issues]
    * No [heart, cognitive] issues

#### Adjectival/adverbial modifier ambiguity

* Students get first hand job experience
    * SFW interpretation
        * hand -> first
        * experience -> job
        * experience -> hand
    * Less SFW interpretation
        * job -> hand
        * experience -> job
        * experience -> first


* Mutilated body washed up on Rio beach [to be used for Olympics beach volleyball]
    * beach -> big verb phrase
    * body -> big verb phrase

#### Practical uses

Knowing the syntactic structure of a sentence helps us with semantic interpretation and semantic extraction.

Here's an example from protein-protein interactions.

![image](https://user-images.githubusercontent.com/3839100/193694127-b6fcab2b-86e5-4cec-b9a1-05efa5983009.png)

Dependency syntax postulates that syntactic structure consists of relations between **lexical items** (words), normally binary asymmetric relations ("arrows") called **dependencies**. Dependency grammars usually give the arrows a type with the name of the grammatical relation (e.g. subject, prepositional object, apposition, etc.) An arrow connects a **head** (governor, superior, regent) with a **dependent** (modifier, inferior, subordinate). Usually dependencies form a **tree** (a connected, acyclic, single-root graph).

## Transition-based dependency parsing

## Neural dependency parsing

t=28m22s