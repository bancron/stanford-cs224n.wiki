Lecture video: [link](https://www.youtube.com/watch?v=X0Jw4kgaFlg&list=PLoROMvodv4rOSH4v6133s9LFPRHjEmbmJ&index=3)

This lecture covers the math details of doing neural net learning, starting with doing gradients by hand using matrix calculus, then algorithmically using the backpropagation algorithm.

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

The chain rule for the composition of one-variable functions is to multiply the derivatives. For the composition of multi-variable functions, we multiply their Jacobians. Let z = Wx + b (very simple neural network), then put through a nonlinearity h = f(z). F could be e.g. the sigmoid function.

h has n inputs and n outputs, so we are calculating an n x n Jacobian. We will take the partial derivative of each output w.r.t. each input. We are computing elementwise transformations, so if i = j we have something to compute, but if i != j the input has no influence on the output, so the derivative is 0. We get a diagonal matrix with the derivatives of each element along the diagonal.

![image](https://user-images.githubusercontent.com/3839100/193154407-d358c59f-3cd4-4d02-be6c-0c05174a452b.png)

The Jacobian for Wx + b with respect to x is W. This looks just like regular calculus! The partial derivative with respect to b is I (the **Identity matrix**). The partial derivative of the dot product, u^T * h with respect to u is h^T.

![image](https://user-images.githubusercontent.com/3839100/193154673-e5935f6b-f1a8-4c47-b39d-83d6e07fa8f7.png)

Going back to our neural net, let's calculate some partial derivatives. S is the score, and the parameters of the model are W, b, u, and the input x (updating the word vectors for the different words). Let's start with ∂s/∂b.

![image](https://user-images.githubusercontent.com/3839100/193154953-61f6a86c-5d2d-4c59-a63c-33e961d8778f.png)
![image](https://user-images.githubusercontent.com/3839100/193154979-5d8e2ca0-12dc-4a5c-a5c3-88cef44ecb88.png)

We can decompose h to make it a bit easier. It's worth writing out the dimensionality of every variable and making sure the answers you calculate have the correct dimensionality. S is the composition of three functions, so the gradient is the product of three partial derivatives.

![image](https://user-images.githubusercontent.com/3839100/193155276-e2f488e5-85b1-445c-bdd3-4358dc45006c.png)

The identity matrix disappears, so this decomposes down to u^T ⊙ f'(z), where ⊙ is the **[Hadamard product](https://machinelearning.wtf/terms/hadamard-product/)**, also known as an elementwise product.

Let's now calculate ∂s/∂W. Everything is the same but now we're taking the gradient w.r.t. W. We should re-use some of the duplicated computation from the previous calculation to save time during training.

![image](https://user-images.githubusercontent.com/3839100/193155776-13e68315-4120-40c5-ac0a-6ebcedce6109.png)
![image](https://user-images.githubusercontent.com/3839100/193156000-6b8518c9-ca95-463e-96cf-f208dab9b9fc.png)

What do we want for the Jacobian of ∂s/∂W? It has 1 output and m x n inputs, so the Jacobian is a 1 x n*m matrix. But this is inconvenient for updating θ - we want the gradient to be the same shape as the W matrix. So we will depart from pure math and use the **shape convention**: the shape of the gradient is the same as the shape of the parameters.

![image](https://user-images.githubusercontent.com/3839100/193156358-1c98e557-b43a-4299-abca-e5c575c8f154.png)

So what is ∂s/∂W? Math hacks:

![image](https://user-images.githubusercontent.com/3839100/193156465-ebb46b92-2529-4d86-ad08-38f62fe765fc.png)

Why is this true? Consider the derivative w.r.t. a single weight W[ij]. W[ij] only contributes to z[i].

![image](https://user-images.githubusercontent.com/3839100/193156509-a8fabb80-ab0c-47f7-bf5b-4b527bb7af2f.png)

We get columns where x[1] is all that's left ... x[m] is all that's left (by column). It's a slightly hacky argument that makes the dimensions work out.

![image](https://user-images.githubusercontent.com/3839100/193317150-9bc1a5eb-de4e-44d0-9fd5-6631cf4a8323.png)
![image](https://user-images.githubusercontent.com/3839100/193317242-f731594b-43a0-4c5d-8fbe-be5ed56e62e1.png)

The Jacobian form is useful for doing calculus, but for stochastic gradient descent, that only works if you have the same shape matrix for the gradient as for the original matrix.

There are two options for how to do this: (1) work through all the math using Jacobians and then reshape right at the end to get the answer, or (2) always follow the shape convention by working out what shape we want it to be at every step. 2 is a bit hackier, and we always have to figure out when to transpose.

## Backpropagation
The backpropagation algorithm is judiciously taking and propagating derivatives using the matrix chain rule. When we have these neural networks, we have a lot of shared structure and shared derivatives, so we want to maximally efficiently re-use derivatives of higher layers when computing derivatives for lower layers to minimize computation.

We construct computation graphs - a tree or directed graph of computations. It takes input parameters like W and b, and the interior nodes are operations. We pass the results of the operations along the edges.

![image](https://user-images.githubusercontent.com/3839100/193318373-7636245c-998c-4775-a543-255756f9cf14.png)

**Forward propagation** is computing, for different inputs, what the output is. The essential additional element of neural networks is also sending back gradients which will tell us how to update the parameters of the model. This gives the models the ability to learn given a loss function, so that they minimize the loss. That is called **backpropagation**.

![image](https://user-images.githubusercontent.com/3839100/193318783-4deec275-2412-4a87-bb2c-e892109dc29c.png)

We progressively pass the gradients back along the graph. The node receives an **upstream gradient**, and the goal is to pass on the correct **downstream gradient**. For our function f, we work out the local gradient ∂h/∂z, then use the chain rule ∂s/∂z = ∂s/∂h * ∂h/∂z.

![image](https://user-images.githubusercontent.com/3839100/193319260-a698f032-5c94-4654-8804-5e35221339ff.png)

`[downstream gradient] = [upstream gradient] * [local gradient]`

If we have multiple inputs to a function e.g. matrix multiply z = Wx. We still have an upstream gradient, and we need to work out a local gradient w.r.t. each input - ∂z/∂W and ∂z/∂x. Then we do the same thing as before to work out the downstream gradients using the chain rule.

![image](https://user-images.githubusercontent.com/3839100/193319681-f415bd0c-bee8-4dd2-89fc-8cbfa02b8987.png)

Here's a simple example (unrelated to neural nets). f(x, y, z) = (x + y)max(y, z). x = 1, y = 2, z = 0. First we build an expression tree for the forward propagation phase.

![image](https://user-images.githubusercontent.com/3839100/193319924-f06483f0-5c32-4cf9-a389-861e180248e9.png)

Next is backpropagation. First we work out our local gradients.
* ∂a/∂z = 1
* ∂a/∂y = 1
* ∂b/∂y = 1 iff y>z = 1
* ∂b/∂z = 1 iff x>y = 0
* ∂f/∂a = b = 2
* ∂f/∂b = a = 3

Downstream = upstream * local as we propagate it backwards. This is what we saw at the beginning of this lecture - if you wiggle the input by a bit, how much does the output change?

![image](https://user-images.githubusercontent.com/3839100/193326311-09a7a026-4d4b-4a92-8140-74eb48058218.png)

If you have multiple output branches, you sum the upstream gradients.
* `+` "distributes" the upstream gradient to each thing summed
* `max` "routes" the upstream gradient - one branch gets all the gradient, others get 0
* `*` "switches" the upstream gradient - inputs (3, 2) -> outputs (2, 3)

### Efficiency: compute all gradients at once
The incorrect way to do backprop is to independently compute each gradient, which has a bunch of duplicate computation.

The correct way is to compute all the gradients at once, computing each step in the graph once - forward propagation and then backpropagation.

![image](https://user-images.githubusercontent.com/3839100/193327697-d8350335-0940-4e26-a0bf-6cc2499e3246.png)

We have a single scalar output z, and inputs and parameters which compute z. We create a computation graph. First a starting point which does not depend on anything (bottom two nodes above). Then we compute forward along the **toposort**ed graph. Next we run backprop by initializing the output gradient as 1, and in reverse topological order, compute gradients down. Compute the gradient of the note w.r.t. its successors (things it feeds into), using the generalized chain rule. For each output we calculate the product of the upstream gradient and the local gradient w.r.t. that node.

Done correctly, the big-O complexity of forward and backpropagation is the same. This algorithm works for arbitrary DAGs. Generally neural networks have a regular layer-structure so we can use matrices and Jacobians to parallelize the computation.

**Automatic differentiation** - if you know the computation graph, you can automatically calculate the derivatives and apply backprop to update the parameters and learn. **Symbolic computation** packages like Mathematica can take symbolic forms of computation graphs and calculate all the derivatives for you. For modern deep learning frameworks like Tensorflow and Pytorch, they do 90% of the computation for you, but they don't symbolically compute derivatives, so for each node and layer of a deep learning system, someone has hand-written the local derivatives. Then the chain rule combinations are automated.

This is what the software does for you:

![image](https://user-images.githubusercontent.com/3839100/193329169-051091d9-7781-4d29-8263-6e05dcaf025e.png)

Then you need to implement `forward(x, y) -> ...` and `backward(dz) -> ...`.

![image](https://user-images.githubusercontent.com/3839100/193329376-30c6655e-a9d1-4ef7-9e13-96fa67abb1fc.png)

You can manually work out the gradient to spot-check your implementation by calculating `f'(x) = (f(x+h) - f(x-h)) / 2h` - very similar to good old calculus, but with `- f(x-h)` instead of `- f(x)` to make it more accurate. This is approximate and very slow - you have to recompute f for *each parameter* of the model (could be millions).

## Summary
* Backpropagation is recursively (and hence efficiently) applying the chain rule along a computation graph.
    * `[downstream gradient] = [upstream gradient] * [local gradient]`
* The forward pass computes the results of operation, and saves intermediate values.
* The backward applies the chain rule to compute gradients.

Why did we learn all this, when modern libraries will do basically all of this for you (e.g. PyTorch)? It's useful to have a deep understanding of things. It doesn't always work perfectly, and when it doesn't, the deeper understanding is crucial for debugging as well as improving models.