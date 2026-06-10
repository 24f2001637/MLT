# Linear Regression — Theory, Geometry, and Kernel Methods
*by Sahil Bind*

---

## Table of Contents

1. [Supervised Learning](#1-supervised-learning)
   - 1.1 [Regression](#11-regression)
   - 1.2 [Classification](#12-classification)
2. [Regression](#2-regression)
3. [Linear Regression](#3-linear-regression)
   - 3.1 [Model](#31-model)
   - 3.2 [Loss Function](#32-loss-function)
   - 3.3 [Optimization](#33-optimization)
     - 3.3.1 [Gradient](#331-gradient)
     - 3.3.2 [Normal Equations](#332-normal-equations)
   - 3.4 [Gradient Descent](#34-gradient-descent)
   - 3.5 [Stochastic Gradient Descent](#35-stochastic-gradient-descent)
   - 3.6 [Evaluation](#36-evaluation)
4. [Geometric Perspective](#4-geometric-perspective)
   - 4.1 [Best-fit Surface — R^(d+1) View](#41-best-fit-surface--rd1-view)
   - 4.2 [Projections — R^n View](#42-projections--rn-view)
5. [Probabilistic Perspective](#5-probabilistic-perspective)
6. [Kernel Regression](#6-kernel-regression)
   - 6.1 [Learning](#61-learning)
   - 6.2 [Prediction](#62-prediction)

---

## 1. Supervised Learning

**What is Supervised Learning?**
In supervised learning, we are given a labelled dataset — every data-point comes paired with a correct answer (called a "label"). The goal is to train a model that learns the relationship between data-points and labels so well that it can predict the correct label for new, unseen data-points.

**The dataset** is written as:

$$D = \{(\mathbf{x}_1, y_1), \cdots, (\mathbf{x}_n, y_n)\}$$

where each $\mathbf{x}_i \in \mathbb{R}^d$ is a **feature vector** (a list of $d$ numbers describing a data-point) and $y_i$ is its corresponding **label**.

**Goal**: Learn a function $f : \mathbb{R}^d \to \text{(label space)}$ that captures the underlying pattern in the data.

Almost any ML algorithm can be understood through four components:

- **Model** — the mathematical structure we use to represent $f$ (e.g., a linear function)
- **Loss Function** — a formula that measures how wrong our model's predictions are
- **Optimization** — the procedure used to minimize the loss function and find the best model
- **Evaluation** — a metric to judge how well the trained model performs on new, unseen data

> **Key Principle:** A supervised learning problem involves training a **model** on a training dataset by **optimizing (minimizing)** the **loss function**, with the eventual goal of achieving high **evaluation** performance on a **test dataset**.

---

> **📌 Remark — Generalization**
>
> The true goal of supervised learning is good performance on the **test dataset**, not the training dataset. The test dataset is *not available* during training — it represents "unseen data." A model that does well on unseen data is said to **generalize** well.
>
> Generalization means the model has learned the *true underlying patterns* in the data rather than memorizing noise or quirks of the training set.
>
> In this course, most time is spent with training data (since that's what we use to fit the model), but it is essential to always keep the test dataset in mind as the ultimate benchmark.

---

### 1.1. Regression

**Setup:** Given dataset $D = \{(\mathbf{x}_1, y_1), \cdots, (\mathbf{x}_n, y_n)\}$, where $y_i \in \mathbb{R}$, we want to learn:

$$f : \mathbb{R}^d \to \mathbb{R}$$

**What makes it "regression"?** The labels are **continuous real numbers** — they can be any value on the number line. Examples: predicting house prices, stock returns, temperature.

---

### 1.2. Classification

**Setup:** Given dataset $D = \{(\mathbf{x}_1, y_1), \cdots, (\mathbf{x}_n, y_n)\}$, where $y_i \in \{1, \cdots, k\}$, we want to learn:

$$f : \mathbb{R}^d \to \{1, \cdots, k\}$$

**What makes it "classification"?** The labels are from a **finite, discrete set** of categories (called classes).

- If $k = 2$: **binary classification** (e.g., spam vs. not-spam)
- If $k > 2$: **multi-class classification** (e.g., digit recognition: 0–9)

---

## 2. Regression

If $f : \mathbb{R}^d \to \mathbb{R}$ is a candidate mapping (model) from data-points to labels, we need a way to measure how "good" or "bad" $f$ is. This is done using a **loss function**.

**The loss function (SSE)**:

$$L(f, D) = \frac{1}{2} \sum_{i=1}^{n} \left( f(\mathbf{x}_i) - y_i \right)^2$$

where:
- $y_i$ — true label for data-point $\mathbf{x}_i$
- $f(\mathbf{x}_i)$ — predicted label
- $f(\mathbf{x}_i) - y_i$ — error in prediction

This is called the **Sum of Squared Errors (SSE)**. The $\frac{1}{2}$ factor is added purely for **mathematical convenience** — it cancels the factor of 2 that appears when you differentiate $(f(\mathbf{x}_i) - y_i)^2$, making the algebra cleaner.

**Mean Squared Error (MSE):** Dividing the SSE by $n$ gives:

$$L(f, D) = \frac{1}{2n} \sum_{i=1}^{n} \left( f(\mathbf{x}_i) - y_i \right)^2$$

**The task:** Find a function $f$ that **minimizes** the loss while **generalizing** well to unseen data-points. Because the space of all possible functions is infinite and unmanageable, we restrict ourselves to a tractable family: **linear functions**. This leads to **linear regression**.

---

## 3. Linear Regression

---

### 3.1. Model

When we assume $f$ is a **linear function**, the approach is called **linear regression**.

Consider $f : \mathbb{R}^d \to \mathbb{R}$ defined as:

$$f(\mathbf{x}) = \mathbf{w}^T \mathbf{x} = w_1 x_1 + w_2 x_2 + \cdots + w_d x_d$$

Here, $\mathbf{w} \in \mathbb{R}^d$ is called the **weight vector** (or parameter vector). Each $w_j$ controls how much the $j$-th feature contributes to the prediction. This $f$ is called a **linear model**.

> **Intuition:** Think of each $x_j$ as a feature (e.g., house size, number of rooms), and $w_j$ as how important that feature is in predicting $y$ (e.g., house price). The model just takes a weighted sum.

**Notation — Compact vector form:**

For all $n$ data-points at once, the vector of predicted labels is:

$$\hat{\mathbf{y}} = X^T \mathbf{w}$$

where $X \in \mathbb{R}^{d \times n}$ is the **data matrix** with data-points as columns. Expanding the RHS:

$$\hat{\mathbf{y}} = \begin{bmatrix} \mathbf{x}_1^T \mathbf{w} \\ \vdots \\ \mathbf{x}_n^T \mathbf{w} \end{bmatrix}$$

so $\hat{\mathbf{y}} \in \mathbb{R}^n$ is a vector of all predicted labels.

---

### 3.2. Loss Function

With the linear model substituted in, the SSE loss function can be written in **three equivalent forms**:

**① Vector-scalar form** (summation over data-points):

$$L(\mathbf{w}) = \frac{1}{2} \sum_{i=1}^{n} \left( \mathbf{w}^T \mathbf{x}_i - y_i \right)^2$$

**② Vector-vector form** (using the predicted label vector $\hat{\mathbf{y}} = X^T \mathbf{w}$):

$$L(\mathbf{w}) = \frac{1}{2} \|\hat{\mathbf{y}} - \mathbf{y}\|^2$$

This says: the loss is half the squared Euclidean distance between the predicted label vector and the true label vector.

**③ Matrix-vector form** (substituting $\hat{\mathbf{y}} = X^T \mathbf{w}$ explicitly):

$$L(\mathbf{w}) = \frac{1}{2} \|X^T \mathbf{w} - \mathbf{y}\|^2$$

All three forms represent the same loss function — use whichever is most convenient for a given derivation.

**Visualizing the loss surface:** In the **parameter space** (i.e., the space of possible weight vectors $\mathbf{w}$), the loss function defines a surface. For $\mathbf{w} \in \mathbb{R}^2$:
- The axes are $w_1$ and $w_2$.
- The height above each point $(w_1, w_2)$ is the value of $L(\mathbf{w})$.
- The contours (level curves) are ellipses centred at the optimal $\mathbf{w}^*$.

---

> **📌 Convexity of SSE**
>
> The SSE loss function is **convex**. Here is why:
>
> $L(\mathbf{w}) = \dfrac{1}{2} \displaystyle\sum_{i=1}^{n} \left( \mathbf{w}^T \mathbf{x}_i - y_i \right)^2$
>
> Each term has the form $(\mathbf{w}^T \mathbf{x}_i - y_i)^2$:
> - $\mathbf{w}^T \mathbf{x}_i - y_i$ is an **affine** (linear + constant) function of $\mathbf{w}$ — all affine functions are convex.
> - Squaring a convex function (via a convex, non-decreasing outer function $t \mapsto t^2$) yields another convex function.
> - The **sum** of convex functions is convex.
>
> **Why convexity matters:** If $L(\mathbf{w})$ is convex and has a local minimum, that local minimum is also the **global minimum**. This means any optimization method that finds a local minimum is guaranteed to have found the best possible solution.

---

### 3.3. Optimization

Our task is:

$$\mathbf{w}^* = \underset{\mathbf{w}}{\arg\min}\; \frac{1}{2} \sum_{i=1}^{n} \left( \mathbf{w}^T \mathbf{x}_i - y_i \right)^2$$

Since $L(\mathbf{w})$ is convex and differentiable, any minimum must satisfy $\nabla L(\mathbf{w}) = 0$. So the next step is to compute the gradient.

---

#### 3.3.1. Gradient

The **gradient** of $L(\mathbf{w})$ is the vector of all partial derivatives:

$$\nabla L(\mathbf{w}) = \begin{bmatrix} \frac{\partial L(\mathbf{w})}{\partial w_1} \\ \vdots \\ \frac{\partial L(\mathbf{w})}{\partial w_d} \end{bmatrix}$$

**Step 1 — Gradient of a single term:**

$$\nabla \left( \mathbf{w}^T \mathbf{x}_i - y_i \right)^2 = 2 \cdot \left( \mathbf{w}^T \mathbf{x}_i - y_i \right) \cdot \mathbf{x}_i$$

> *Chain rule: derivative of $u^2$ is $2u$, and $\nabla(\mathbf{w}^T \mathbf{x}_i) = \mathbf{x}_i$.*

**Step 2 — Sum over all $n$ data-points:**

$$\nabla L(\mathbf{w}) = \frac{1}{2} \cdot \sum_{i=1}^{n} 2 \cdot \left( \mathbf{w}^T \mathbf{x}_i - y_i \right) \cdot \mathbf{x}_i = \sum_{i=1}^{n} \left( \mathbf{w}^T \mathbf{x}_i - y_i \right) \mathbf{x}_i$$

This can be written in two equivalent forms:

**Vector-scalar form:**

$$\nabla L(\mathbf{w}) = \sum_{i=1}^{n} \left( \mathbf{w}^T \mathbf{x}_i - y_i \right) \mathbf{x}_i$$

**Matrix-vector form** (by expanding and regrouping):

$$\nabla L(\mathbf{w}) = \sum_{i=1}^n \mathbf{x}_i (\mathbf{x}_i^T \mathbf{w} - y_i) = \left[\sum_{i=1}^n \mathbf{x}_i \mathbf{x}_i^T\right] \mathbf{w} - \sum_{i=1}^n \mathbf{x}_i y_i = XX^T \mathbf{w} - X\mathbf{y}$$

So:

$$\boxed{\nabla L(\mathbf{w}) = XX^T \mathbf{w} - X\mathbf{y}}$$

---

#### 3.3.2. Normal Equations

Setting the gradient to zero gives the **normal equations**:

$$XX^T \mathbf{w} = X\mathbf{y}$$

This is a system of linear equations in $\mathbf{w}$. It is **consistent** (has at least one solution) for any $X$ and $\mathbf{y}$. A general solution is:

$$\mathbf{w} = (X^T)^\dagger \mathbf{y}$$

where $(X^T)^\dagger$ is the **pseudo-inverse** of $X^T$.

---

> **📌 What is the Pseudo-Inverse and Why Do We Need It?**
>
> The **pseudo-inverse** of a matrix $A$ of shape $m \times n$ is a unique matrix $A^\dagger$ of shape $n \times m$ that "behaves like an inverse." It is defined for **all** matrices, unlike the regular inverse which only works for square, full-rank matrices.
>
> **Why we need it:** Consider the system $A\mathbf{x} = \mathbf{b}$.
> - If the system is inconsistent (no exact solution), we can still look for $\mathbf{x}$ that **minimizes** $\|A\mathbf{x} - \mathbf{b}\|^2$.
> - Since $A\mathbf{x}$ lives in the column space of $A$, we're looking for the vector in that space closest to $\mathbf{b}$.
> - The solution is: $\mathbf{x} = A^\dagger \mathbf{b}$
>
> **In linear regression:** We want $X^T \mathbf{w} \approx \mathbf{y}$ (fit the data as closely as possible). Setting $A = X^T$, $\mathbf{x} = \mathbf{w}$, $\mathbf{b} = \mathbf{y}$, the solution is $\mathbf{w} = (X^T)^\dagger \mathbf{y}$.
>
> If $\text{rank}(X) = d$ (all features are linearly independent), the pseudo-inverse simplifies to:
>
> $(X^T)^\dagger = (XX^T)^{-1}X \quad \Rightarrow \quad \mathbf{w} = (XX^T)^{-1} X\mathbf{y}$
>
> For more details, see: [Moore–Penrose inverse](https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse).

---

**Properties of the solution:**

- $(X^T)^\dagger$ is a $d \times n$ matrix. The solution $\mathbf{w}$ lies in the **span of the data-points** — a key observation used in kernel regression later.

- If $\text{rank}(X) < d$ (features are not all independent), there are **infinitely many** solutions. Among all solutions, $\mathbf{w} = (X^T)^\dagger \mathbf{y}$ is the one with the **smallest norm** (least squares solution).

  > Any other solution can be written as $\mathbf{w} + \mathbf{w}^\perp$, where $\mathbf{w}^\perp$ is perpendicular to the span of the data-points. Since $XX^T \mathbf{w}^\perp = 0$, any such vector gives the same predictions.

- If $\text{rank}(X) = d$, the solution is unique:

$$\mathbf{w} = (XX^T)^{-1} X\mathbf{y}$$

$\mathbf{w}$ is often called the **least squares solution** since it minimizes the SSE.

---

### 3.4. Gradient Descent

**The problem with normal equations:** Computing $(XX^T)^{-1}$ requires inverting a $d \times d$ matrix. When $d$ is large (many features), this is computationally expensive. An **iterative** approach is preferred.

**Gradient Descent (GD)** updates the weight vector step by step:

$$\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \; \nabla L(\mathbf{w})\big|_{\mathbf{w}^{(t)}}$$

Substituting the gradient $\nabla L(\mathbf{w}) = XX^T \mathbf{w} - X\mathbf{y}$:

$$\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \left( XX^T \mathbf{w}^{(t)} - X\mathbf{y} \right)$$

**Key parameters:**

- $\eta > 0$ is the **learning rate** — a hyperparameter you choose. It controls how large each step is.
  - Too large → the algorithm may overshoot and diverge.
  - Too small → convergence is very slow.
- Since $L(\mathbf{w})$ is convex, GD is **guaranteed to converge** to the global minimum for a suitable $\eta$.
- A common initialization is $\mathbf{w}^{(0)} = \mathbf{0}$ (the zero vector).

> **Intuition:** At each step, the gradient $\nabla L(\mathbf{w})$ points in the direction of steepest increase of the loss. By subtracting it (scaled by $\eta$), we move toward lower loss.

**Visualizing GD:** In the parameter space (contour plot of the loss), the iterates $\mathbf{w}^{(t)}$ spiral/march toward the minimum. Early iterates (dark green) are far from the minimum; later ones (red) are close.

---

> **📌 Remark — Interpretation of the Single Data-Point Gradient**
>
> The gradient contribution from a single data-point $(\mathbf{x}_i, y_i)$ is:
>
> $(\mathbf{w}^T \mathbf{x}_i - y_i)\, \mathbf{x}_i = -(\hat{y}_i - y_i)\, \mathbf{x}_i$
>
> which can be written as: $\text{error} \times \text{data-point}$
>
> This means a data-point's contribution to the weight update depends on:
> - **Magnitude:** proportional to the error $|y_i - \hat{y}_i|$. Poorer predictions → larger correction.
> - **Direction:** parallel (or anti-parallel) to the data-point vector $\mathbf{x}_i$.

---

### 3.5. Stochastic Gradient Descent

**The problem with full GD:** For large datasets ($n$ is huge), computing the full gradient $\sum_{i=1}^n (\mathbf{w}^T \mathbf{x}_i - y_i)\mathbf{x}_i$ at every step is expensive — it requires passing over all $n$ data-points.

**Stochastic Gradient Descent (SGD)** uses a **random subset (mini-batch)** of the data to compute an approximate gradient.

If $X' \in \mathbb{R}^{d \times m}$ is a sample of $m$ data-points (a mini-batch), the SGD update rule is:

$$\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta \left[ (X')(X')^T \mathbf{w}^{(t)} - X'\mathbf{y}' \right]$$

where $\mathbf{y}'$ are the labels of the sampled points.

**Why "stochastic"?** Because the subset is chosen **randomly** at each step.

**How SGD works in practice:**

1. Divide the $n$ training data-points into **batches** of size $B$ (the batch-size is a hyperparameter).
   - Example: 320 data-points → 10 batches of 32 each.
2. For each batch, compute the approximate gradient and update $\mathbf{w}$.
3. One complete pass over all training data is called an **epoch**.
   - In each epoch, parameters are updated $\lfloor n/B \rfloor$ times.

**Visualisation:**

```
|---B---|---B---|---B---|---B---| ... |---B---|   ← n data-points split into batches
```

**GD vs. SGD:**
- GD trajectory on the contour plot is smooth and always orthogonal to contours.
- SGD trajectory is **noisy and jagged** (because each step uses an approximate gradient), but it eventually converges to the minimum too — often much faster per epoch for large $n$.

---

### 3.6. Evaluation

After training, the model is tested on a **test dataset** (data not seen during training). A common evaluation metric for regression is the **Root Mean Squared Error (RMSE)**:

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( \mathbf{w}^T \mathbf{x}_i - y_i \right)^2}$$

**Why RMSE?**
- It has the **same units** as the label $y$, making it interpretable (unlike MSE which is in squared units).
- The factor of $\frac{1}{2}$ from the training loss is dropped here, since RMSE is not used in an optimization context.

> **Example:** If we are predicting house prices in dollars, RMSE is also in dollars — meaning "on average, our predictions are off by $X$."

---

## 4. Geometric Perspective

We can view the linear regression problem through the lens of geometry in two different spaces: $\mathbb{R}^{d+1}$ and $\mathbb{R}^n$.

---

### 4.1. Best-fit Surface — R^(d+1) View

Consider the feature-label space $\mathbb{R}^{d+1}$ (the $d$ feature dimensions plus one label dimension). Each data-point $(\mathbf{x}_i, y_i)$ is a point in this space. The linear model $f(\mathbf{x}) = \mathbf{w}^T \mathbf{x}$ corresponds to a **hyperplane through the origin** in this space.

| $d$ | Space | Object | Interpretation |
|-----|-------|--------|----------------|
| 1 | $\mathbb{R}^2$ | Line through origin | Best-fit line |
| 2 | $\mathbb{R}^3$ | Plane through origin | Best-fit plane |
| $\geq 3$ | $\mathbb{R}^{d+1}$ | Hyperplane through origin | Best-fit hyperplane |

**Key points:**
- Each blue data-point $(\mathbf{x}_i, y_i)$ may **not** lie exactly on the hyperplane (because of noise/errors).
- The projected point $(\mathbf{x}_i, \hat{y}_i) = (\mathbf{x}_i, \mathbf{w}^T\mathbf{x}_i)$ **does** lie on the hyperplane.
- The linear model searches for the hyperplane $\mathbf{w}^T\mathbf{x}$ in $\mathbb{R}^{d+1}$ that is closest (in the SSE sense) to all data-points.

> **Intuition for $d=1$:** We're finding the best-fit straight line through the origin for a 2D scatter plot — the classic "linear regression line" from introductory statistics (without the intercept).

---

### 4.2. Projections — R^n View

Now consider the label space $\mathbb{R}^n$, where there is one dimension per data-point.

**Feature vectors:** For each feature $j$, define the **feature vector** $\mathbf{r}_j \in \mathbb{R}^n$ as the column containing the $j$-th feature value for all $n$ data-points:

$$\mathbf{r}_j \in \mathbb{R}^n$$

The data matrix $X$ can be viewed in two ways:

**Columns = data-points:**
$$X = \begin{bmatrix} | & & | \\ \mathbf{x}_1 & \cdots & \mathbf{x}_n \\ | & & | \end{bmatrix}, \quad X^T = \begin{bmatrix} - \mathbf{x}_1^T - \\ \vdots \\ - \mathbf{x}_n^T - \end{bmatrix}$$

**Rows = feature vectors:**
$$X = \begin{bmatrix} - \mathbf{r}_1^T - \\ \vdots \\ - \mathbf{r}_d^T - \end{bmatrix}, \quad X^T = \begin{bmatrix} | & & | \\ \mathbf{r}_1 & \cdots & \mathbf{r}_d \\ | & & | \end{bmatrix}$$

The **row space of $X$** (= column space of $X^T$) is the span of the $d$ feature vectors $\mathbf{r}_1, \ldots, \mathbf{r}_d$.

**Geometric interpretation of SSE:** The objective

$$\min_{\mathbf{w}} \|X^T \mathbf{w} - \mathbf{y}\|^2$$

means: **Find a vector in the row space of $X$ that is closest to $\mathbf{y}$.**

Since any linear combination $X^T \mathbf{w} = w_1 \mathbf{r}_1 + \cdots + w_d \mathbf{r}_d$ lives in the row space, we are **projecting $\mathbf{y}$ onto the row space of $X$**.

**The optimal $\hat{\mathbf{y}} = X^T \mathbf{w}^*$ is the orthogonal projection** of $\mathbf{y}$ onto the row space of $X$. This means the residual vector $\mathbf{y} - X^T\mathbf{w}^*$ is orthogonal to the row space:

$$X(\mathbf{y} - X^T \mathbf{w}) = 0$$

Expanding: $X\mathbf{y} = XX^T \mathbf{w}$ — which is exactly the **normal equation** again. This confirms that the normal equations arise naturally from this geometric projection view.

The optimal weight vector is $\mathbf{w}^* = (X^T)^\dagger \mathbf{y}$.

---

## 5. Probabilistic Perspective

The most principled motivation for linear regression comes from **probability and statistics**.

**Assumption:** The true relationship between features and labels is linear, but corrupted by random **noise** $\epsilon_i$ for each data-point:

$$y_i = \mathbf{w}^T \mathbf{x}_i + \epsilon_i$$

We model the noise as **independent, zero-mean Gaussian**:

$$\epsilon_i \sim \mathcal{N}(0, \sigma^2)$$

where $\sigma^2$ is the **noise variance**. This means the labels are themselves Gaussian:

$$y_i \sim \mathcal{N}(\mathbf{w}^T \mathbf{x}_i, \sigma^2)$$

> **Intuition:** The "true" label is $\mathbf{w}^T \mathbf{x}_i$, but what we observe is corrupted by small random errors (measurement noise, unmodeled factors, etc.).

**Maximum Likelihood Estimation (MLE):** We estimate $\mathbf{w}$ by finding the value that makes the observed data *most likely*.

**Likelihood** (treating $\mathbf{x}_i$ as fixed constants, $y_i$ as random variables):

$$L(\mathbf{w}) \propto \prod_{i=1}^{n} \exp\left[ -\frac{(y_i - \mathbf{w}^T \mathbf{x}_i)^2}{2\sigma^2} \right]$$

**Log-likelihood** (taking the log for computational convenience — maximizing log-likelihood = maximizing likelihood):

$$\ell(\mathbf{w}) = -\frac{1}{2\sigma^2} \sum_{i=1}^{n} (y_i - \mathbf{w}^T \mathbf{x}_i)^2 + c$$

where $c$ collects all terms that don't depend on $\mathbf{w}$.

**Maximizing $\ell(\mathbf{w})$** = **Minimizing** $\sum_{i=1}^{n}(y_i - \mathbf{w}^T \mathbf{x}_i)^2$, which is exactly the **SSE**!

Therefore:

> **Minimizing SSE ≡ Maximizing likelihood under Gaussian noise.**

This gives a probabilistic justification for using SSE as the loss function. The solution $\mathbf{w}^*$ is called the **Maximum Likelihood Estimator (MLE)**:

$$\mathbf{w}_{\text{ML}} = (XX^T)^{-1} X\mathbf{y}$$

Once we have an estimator, we can ask statistical questions: how good is it? How does its quality change with more data? These questions are taken up in the next week.

---

## 6. Kernel Regression

So far, $f$ has been assumed linear. A linear model is suitable **only when the underlying data is linear**. Most real-world datasets are **non-linear**.

**Idea:** Apply a non-linear **feature transformation** $\phi : \mathbb{R}^d \to \mathbb{R}^D$ to the data, mapping it to a higher-dimensional space, and then fit a **linear model in this transformed space**. The hope is that the data becomes linearly separable/predictable in the new space.

> **Example:** Data that looks like a parabola in $\mathbb{R}^1$ (one feature $x$) can be made linear in $\mathbb{R}^2$ by transforming $x \mapsto (x, x^2)$.

*For more on non-linear transformations, refer to Week 2 notes.*

---

### 6.1. Learning

**Non-linear transformation:** $\phi : \mathbb{R}^d \to \mathbb{R}^D$

**Transformed dataset:**
$$\{(\phi(\mathbf{x}_1), y_1), \cdots, (\phi(\mathbf{x}_n), y_n)\}$$

**Transformed data matrix:** $\phi(X) \in \mathbb{R}^{D \times n}$

**Model in transformed space:** $f : \mathbb{R}^D \to \mathbb{R}$, i.e.,
$$f(\mathbf{x}) = \mathbf{w}^T \phi(\mathbf{x})$$

**Loss function:**
$$L(\mathbf{w}) = \|\phi(X)^T \mathbf{w} - \mathbf{y}\|^2$$

**Key insight — $\mathbf{w}$ lies in the span of transformed data-points:**

Recall from the normal equations analysis that the optimal $\mathbf{w}$ can be expressed as a linear combination of the data-points (in the transformed space). There exists $\boldsymbol{\alpha} \in \mathbb{R}^n$ such that:

$$\mathbf{w} = \phi(X)\,\boldsymbol{\alpha} = \begin{bmatrix} | & & | \\ \phi(\mathbf{x}_1) & \cdots & \phi(\mathbf{x}_n) \\ | & & | \end{bmatrix} \begin{bmatrix} \alpha_1 \\ \vdots \\ \alpha_n \end{bmatrix}$$

**Substituting $\mathbf{w} = \phi(X)\boldsymbol{\alpha}$ into the loss:**

$$L(\boldsymbol{\alpha}) = \|\phi(X)^T \phi(X)\,\boldsymbol{\alpha} - \mathbf{y}\|^2$$

**The Gram matrix:** The matrix $\phi(X)^T \phi(X)$ is the matrix of **pairwise dot-products** in the transformed space — the **Gram matrix**. This suggests using the **kernel trick**!

If the kernel associated with $\phi$ is $k : \mathbb{R}^d \times \mathbb{R}^d \to \mathbb{R}$, the **kernel matrix** $K \in \mathbb{R}^{n \times n}$ is:

$$K = \phi(X)^T \phi(X), \quad K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$$

The kernel matrix can be **computed directly from the original data** without ever explicitly computing $\phi(\mathbf{x})$!

**Loss in terms of kernel matrix:**

$$L(\boldsymbol{\alpha}) = \|K\boldsymbol{\alpha} - \mathbf{y}\|^2$$

**Minimizing** this loss gives:

$$\boldsymbol{\alpha} = K^\dagger \mathbf{y}$$

If $K$ is invertible:

$$\boldsymbol{\alpha} = K^{-1} \mathbf{y}$$

> *(Comparing with $A\mathbf{x} \approx \mathbf{b}$: here $A = K$, $\mathbf{b} = \mathbf{y}$, $\mathbf{x} = \boldsymbol{\alpha}$.)*

Although $\mathbf{w} = \phi(X)\boldsymbol{\alpha}$ in principle, we **never need to compute $\mathbf{w}$ explicitly** (since $\phi$ may be infinite-dimensional). All we need is $\boldsymbol{\alpha}$ and the kernel function — which is the power of the **kernel trick**.

---

### 6.2. Prediction

For a test data-point $\mathbf{x}_\text{test}$, the predicted label is:

$$\hat{y} = \phi(\mathbf{x}_\text{test})^T \mathbf{w}$$

Substituting $\mathbf{w} = \phi(X)\boldsymbol{\alpha}$:

$$\hat{y} = \phi(\mathbf{x}_\text{test})^T \phi(X)\,\boldsymbol{\alpha}$$

The product $\phi(\mathbf{x}_\text{test})^T \phi(X)$ is a $1 \times n$ vector:

$$\phi(\mathbf{x}_\text{test})^T \begin{bmatrix} | & & | \\ \phi(\mathbf{x}_1) & \cdots & \phi(\mathbf{x}_n) \\ | & & | \end{bmatrix} = \begin{bmatrix} \phi(\mathbf{x}_\text{test})^T\phi(\mathbf{x}_1) & \cdots & \phi(\mathbf{x}_\text{test})^T\phi(\mathbf{x}_n) \end{bmatrix}$$

Each component is just a **kernel function evaluation**: $\phi(\mathbf{x}_\text{test})^T \phi(\mathbf{x}_i) = k(\mathbf{x}_\text{test}, \mathbf{x}_i)$.

Therefore:

$$\boxed{\hat{y} = \sum_{i=1}^{n} \alpha_i \cdot k(\mathbf{x}_\text{test}, \mathbf{x}_i)}$$

**Beautiful interpretation:** The predicted label for $\mathbf{x}_\text{test}$ is a **weighted sum over all training data-points**, where:
- $\alpha_i$ — the **importance** of the $i$-th training data-point (learned from training)
- $k(\mathbf{x}_\text{test}, \mathbf{x}_i)$ — the **similarity** between the test point and the $i$-th training point

> **Intuition:** Points in the training set that are more similar to $\mathbf{x}_\text{test}$ (higher $k$ value) contribute more to the prediction. Points with higher learned importance $\alpha_i$ also contribute more. The prediction is a vote weighted by both similarity and importance.

---

*— End of Notes: Linear Regression — Theory, Geometry, and Kernel Methods —*
