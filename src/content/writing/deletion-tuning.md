---
title: "Deletion Tuning"
description: "How deletion tuning learns which pretrained weights to keep, and why a binary mask is tricky to train with gradient descent."
publishedAt: 2026-12-04
draft: true
topics: ["Transformers"]
readingMinutes: 4
---

https://arxiv.org/abs/2611.10866

Pruning is a technique that aims to improve the efficiency of a machine learning model by removing low-impact or redundant weights. For a neural network, this can mean setting some weights to zero or, in some cases, removing entire layers of a model. There are [different techniques for pruning a neural network](https://arxiv.org/html/2611.10866v1#S2) and I recently came across this paper that was making the rounds online, and I wanted to reproduce the results in the paper.

The title of the paper is "[The Surprising Effectiveness of Deleting Weights in LLM Post-Training](https://arxiv.org/abs/2611.10866)", and the central thesis of the paper is that, instead of full finetuning or [LoRA](https://arxiv.org/abs/2106.09685), we can optimize an LLM for a particular task by learning which of its weights to delete. [Their method](https://arxiv.org/html/2611.10866v1#S4) learns which weights in the gate projections to set to zero, while keeping the remaining weights at their pretrained values. Interestingly, in their reinforcement learning experiments, they find that deleting weights leads to [less catastrophic forgetting](https://arxiv.org/html/2611.10866v1#S5.SS4) compared to the other finetuning methods they tested.

In this blog post, I am going to try to breakdown what the problem is and a step by step instruction on how to understand the solution from first principles.

## What exactly are we trying to learn

Let's ignore all the nitty gritty details of the paper's implementation and first try to establish an understanding of the problem.

Suppose we have a pretrained linear layer with a weight matrix $W$ that maps an input $x$ to an output $y$, so $y = Wx$.

What deletion tuning ultimately learns is which weights to keep and which to set to zero. At deployment, we represent these choices as a binary mask $M$. Multiplying $W$ element by element with $M$, written as $W \odot M$, keeps each weight at its original value if the corresponding mask value is 1, or sets it to zero if the mask value is 0.

Consider this toy weight matrix:

$$
W=\begin{bmatrix} 0.8 & -0.3 & 0.5\\ 0.2 & 0.9 & -0.7\\ -0.4 & 0.1 & 0.6 \end{bmatrix}
$$

Here is what happens when we apply a toy binary mask to this matrix:

![A binary mask sets the weights −0.3 and −0.7 to zero and preserves the other seven weights.](../../assets/deletion-tuning/binary-mask.png)

With the mask $M$ , the model's forward pass effectively becomes $y = (W \odot M)x$,
where  $M\in\{0,1\}^{d_{\text{out}}\times d_{\text{in}}}$. So instead of directly optimizing a loss function w.r.t weights $W$ .  We would instead optimize $M^*=\underset{M\in\{0,1\}^{d_{\text{out}}\times d_{\text{in}}}} {\arg\min}\;\mathcal L_{\text{task}}(W\odot M)$  to learn a mask that minimizes the loss function without changing the pretrained weights of the model.

## Learning the mask

Now that we've established what the task really is, we are going to get into how to learn this mask for turning off some of the weights of the model. We need a binary mask that tells us which weights to turn off and which weights to keep. However, learning a mask with just 1s and 0s comes with a few challenges. First, for a weight matrix with $N$ values, there are $2^N$ possible binary masks. This is a ridiculously large search space to explore exhaustively, especially when you think of a model with multiple layers.

The bigger issue for ordinary gradient descent is that its updates do not keep the mask values binary. To see why, suppose we temporarily treat one mask entry $m$ as a continuous variable. Consider the gradient update:

$$
m_{\text{new}}=m_{\text{old}}-\eta\frac{\partial L}{\partial m}
$$

Suppose:

- Current mask value: $m=0$
- Gradient: $0.4$
- Learning rate: $\eta=0.01$

Then: $m_{\text{new}}=0-0.01(0.4)=-0.004$

But $-0.004$ is not a valid binary mask value! The problem is that ordinary gradient descent makes continuous updates, whereas our valid mask values are restricted to 0 and 1. Using a hard threshold to produce binary values also creates a problem for backpropagation: its gradient is zero almost everywhere and undefined at the threshold. So we need a way to learn these discrete decisions while still allowing useful gradients to flow during training.

We can see this by plotting a hard threshold. Suppose we use a continuous score $g$ to decide a mask entry $m$: if $g > 0$, we keep the weight; otherwise, we set it to zero.

$$
m(g)= \begin{cases} 1 & g>0\\ 0 & g\leq 0 \end{cases}
$$

![The mask jumps from zero to one when the score crosses zero. Its derivative is zero on both flat segments and undefined at the jump.](../../assets/deletion-tuning/hard-threshold.png)

The solution is to replace the step function with a function that returns a value between 0 and 1 but is differentiable everywhere and we can essentially apply a hard threshold as mentioned above and the solution is to use a sigmoid function

<!-- Figure to add: Deletion Tuning Step and Sigmoid.excalidraw -->
