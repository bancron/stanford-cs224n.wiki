Lecture video: [link](https://www.youtube.com/watch?v=X0Jw4kgaFlg&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=3)

This lecture covers math details of doing neural net learning, starting with doing gradients by hand using matrix calculus, then algorithmically using the backpropagation algorithm.

## Named Entity Recognition

Named Entity Recognition (NER) is the task of finding and classifying names in text. For example,

```
Paris Hilton was arrested in the Hilton Hotel in Paris in April 1989.
PER   PER                        LOC    LOC      LOC      DATE  DATE
```

There are advanced ways of doing this, but one simple way of doing this with a simple neural network is to take word vectors, classify each word within its **context window** of neighboring words, and put those through a neural network layer and feed it through a logistic classifier.

For example, if Paris is the center word and we have a window of size 2:
```
the museums in [Paris] are amazing to see
    1       2  3       4   5
```
We concatenate the vectors for these 5 words into a column vector x ∈ ℝ^5d. We then feed this vector to a classifier which will output the probability of the word being a location; another one for the probability of the word being a person's name, etc.

![image](https://user-images.githubusercontent.com/3839100/193151694-71731c13-afd5-4c6e-8f91-eb070b717671.png)

We put x through the layer of a neural network to get h (multiply by a matrix and add a bias vector, then put that through a nonlinearity such as softmax). H is the hidden vector which may be of a smaller dimensionality. We will take the dot product of h and an extra vector u to get a single number. Then we will put that number through a logistic transformation (to transform it into a probability between 0 and 1).

![image](https://user-images.githubusercontent.com/3839100/193152202-b40b5f06-34ef-44e8-a8ea-c811e621671e.png)

We update a vector θ with the existing parameter θ based on the current loss J(θ). We move a little distance in the direction of the gradient. You can think of this as working out the partial derivative of the loss with respect to some parameter and moving a little bit in the negative direction of that.

We will update all the parameters of the model as we learn. Particularly, in contrast to what commonly happens in statistics, in addition to updating weights in classifier, we will also be changing the data (our word vectors) as we learn.

We need to be able to compute the gradient of these parameters to update the weights and efficiently train the model. To start we will learn to do that by hand, which is a review of matrix calculus.

## Matrix calculus

Matrix calculus uses fully vectorized gradients. We can start by working out a non-vectorized version to build intuition. "Multi-variable calculus is just like single-variable calculus if you use matrices."

Given a function with 1 output and 1 input, e.g. f(x) = x^3, its gradient (slope) is its derivative: df/dx = 3x^2.

"How much will the output change if we change the input a bit?" At x=1, 0.01 change in input results in 1.01^3 = 1.03, or 3 times as much. At x=4 it changes 4.01^3 = 64.48, or about 48 times as much.

![image](https://user-images.githubusercontent.com/3839100/193153374-5e953d78-358f-453a-9501-0f8b2fdf9d41.png)
![image](https://user-images.githubusercontent.com/3839100/193153459-1a45e39b-b79a-4f72-8e06-89effbd30edd.png)

We have a function with n inputs and m outputs. Its **Jacobian** matrix is an m x n matrix of all the possible partial derivatives of an output variable w.r.t. one of the input variables.

![image](https://user-images.githubusercontent.com/3839100/193153655-83f7e1ff-a87e-4c96-9932-7acdbd043a14.png)

The chain rule for the composition of one-variable functions is to multiply the derivatives. For the composition of multi-variable functions, we multiply their Jacobians. Let z = Wx + b (very simple neural network), then put through a nonlinearity h = f(z).