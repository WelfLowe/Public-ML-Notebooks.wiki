Here a set of Jupyter notebooks from the courses [Machine Learning](https://lnu.se/en/course/machine-learning/vaxjo-exchange-part-time-spring/), [Deep Learning](https://lnu.se/en/course/deep-machine-learning/vaxjo-exchange-part-time-spring/), and [Project in Data Intensive Systems](https://lnu.se/en/course/project-in-data-intensive-systems/vaxjo-exchange-part-time-spring/) at [Linnaeus University](https://lnu.se/) given in the years 2020-23.

### Data Preparation and Data Pre-processing
**by Alisa Lincke**
Introduces to the data preparation phase in an ML pipeline and goes through the steps of loading and cleaning the data, dealing with missing values, pre-analysis in order to understand the data and gain first insights,
identifying features/predictors (independent variables) and target (dependent variable), and checking the correlation between dependent and independent variables. The notebook uses a **Python** kernel.

### Linear regression hypothesis testing
Demonstrates with generated data how to test the hypothesis if (at least one of) the predictor(s) is useful. To this end, it calculates $F$ statistics for many samples of data from the same population along with the sample mean. 

### Logistic function variants
Demonstrates the effect of the logistic function parameters ($\beta_0$ and $\beta_1$ that are to be learned in logistic regression) on the midpoint and the slope of the function. Then it loads the "default" dataset (alternatively, creates a sample dataset) and learns the parameters using gradient ascent maximizing the log-likelihood function. 

### Approximate PDFs with Parzen window density estimation
Demonstrates how to approximate a probability density function PDF of an unknown distribution with the [Parzen–Rosenblatt window](https://en.wikipedia.org/wiki/Kernel_density_estimation) method. The notebook uses a **Matlab** kernel.

### PCA and Eigendecomposition
Shows [principle component analysis](https://en.wikipedia.org/wiki/Principal_component_analysis) and [eigendecomposition](https://en.wikipedia.org/wiki/Eigendecomposition_of_a_matrix) using basic linear algebra operations. This way it recaps some linear algebra concepts that are useful for machine learning. The notebook is a complement to Chapter 2 "Linear Algebra" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville.
It uses a **Matlab** kernel.

### Moore-Penrose Inverse and Linear Regression
Shows [Singular Value Decomposition (SVD)](https://en.wikipedia.org/wiki/Singular_value_decomposition) and [Moore-Penrose Inverse](https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse) applied to linear regression. Also this notebook is a complement to Chapter 2 "Linear Algebra" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville.
It uses a **Matlab** kernel.

### Probability and Information Theory

Recaps some important concepts of [probability theory](https://en.wikipedia.org/wiki/Probability_theory) and [information theory](https://en.wikipedia.org/wiki/Information_theory) studied on simulated data of outbreak and spreading of viruses. We study a simple mathematical model implemented with ordinary differential equations, randomize it, and generate data for possible outbreak scenarios. On this data we discuss the concepts of random variables, cumulative probability distributions (CDFs) of the random variables, expectation of random variables, variance and standard deviation, correlation, joint and conditional probabilities, chain rule, Bayes' Theorem etc. The notebook is a complement to Chapter 3 "Probability and Information Theory" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Matlab** kernel.

### Bayesian Network Learning 

Shows examples of [Bayesian Network](https://en.wikipedia.org/wiki/Bayesian_network) structure and parameter learning. It uses the simulated dataset of outbreak and spreading of viruses generated in the notebook "Probability and Information Theory". The notebook is a complement to Chapter 3 "Probability and Information Theory" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses an **R** kernel.

### Numerical Linear Regression  

Shows examples of gradient based optimization: [Gradient Descent](https://en.wikipedia.org/wiki/Gradient_descent) and [Newton's Method](https://en.wikipedia.org/wiki/Newton%27s_method). The approaches find the slope and the intercept of a linear function minimizing the residual sum of squares for a given set of data points. The notebook is a complement to Chapter 4 "Numerical Computation" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Matlab** kernel.

### Learn XOR using a Neural Network

Uses a series of neural network models to learn the XOR function from data until it finally arrives at a model with 100% accuracy. It uses the [Tensorflow](https://www.tensorflow.org/) framework. The notebook is a complement to Chapter 6 "Deep Feedforward Networks" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Python** kernel.

### Learn an XOR Neural Network using gradient-based optimization

Goes through the same a series of neural network models to learn the XOR function from data as "Learn XOR using a Neural Network". However, it does not rely on Tensorflow, but constructs the models by function composition and optimizes the parameters using gradient descent. The notebook is a complement to Chapter 6 "Deep Feedforward Networks" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Matlab** kernel.

### Regularization of linear regression with norms and norm-based constraints

Goes through a series of regularization techniques using vector norms and norm-based constraints. The notebook is a complement to Chapter 7 "Regularization for Deep Learning" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Matlab** kernel.

### Constraint optimization 

Exercises numerical optimization of problems with equality constraints using Lagrangian multipliers and gradient descent. This class of problems occurs when applying (in-)equality-based regularization. The notebook implements the ideas mentioned on [Wikipedia](https://en.wikipedia.org/wiki/Lagrange_multiplier#Example_4:_Numerical_optimization). It uses a **Matlab** kernel.

### Variants of stochastic gradient-based optimization

Applies a series of stochastic gradient-based optimization algorithms to learning a simple 2D linear function using a simple neural network (with one neuron). It implements and discusses stochastic gradient descent (SGD) and extends it with adaptive learning rates, momentum, accumulated squared gradient (AdaGrad, RMSProp, ADAM). It also discusses SGD with Newton’s methods and with the conjugate gradient method. The notebook is a complement to (and corrects minor errors in algorithms of) Chapter 8 "Optimization for Training Deep Models" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Matlab** kernel.

### Convolutional Neural Networks 

A series of (more and more complex) [Convolutional Neural Network (CNN)](https://en.wikipedia.org/wiki/Convolutional_neural_network) models is defined and trained. All address the  [MNIST](https://en.wikipedia.org/wiki/MNIST_database) handwritten digit image classification challenge where handwritten digits are to be classified as a number between 0 and 9. The notebook uses the [Tensorflow](https://www.tensorflow.org/) framework. It is a complement to Chapter 9 "Convolutional Networks" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Python** kernel.

### Time series forecasting

The notebook uses [Recurrent Neural Networks (RNN)](https://en.wikipedia.org/wiki/Recurrent_neural_network), more specifically Long Short-Term Memory (LSTM) networks to predict variables in epidemic processes. The notebook uses simulated data of outbreak and spreading of viruses as introduced and generated in the notebook "Probability and Information Theory". The notebook uses the [Tensorflow](https://www.tensorflow.org/) framework. It is a complement to Chapter 10 "Sequence Modeling: Recurrent and Recursive Nets" of [Deep Learning](https://www.deeplearningbook.org/) by Ian Goodfellow, Yoshua Bengio, and Aaron Courville. It uses a **Python** kernel.