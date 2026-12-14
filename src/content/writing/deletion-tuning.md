---
title: "Deletion Tuning"
description: "How deletion tuning learns which pretrained weights to keep, and why a binary mask is tricky to train with gradient descent."
publishedAt: 2026-12-04
draft: true
topics: ["Transformers"]
readingMinutes: 12
---

https://arxiv.org/abs/2611.10866

Pruning is a technique for improving the efficiency of a trained model by removing low-impact or redundant weights. For a neural network, this can mean setting some weights to zero or, in some cases, removing entire layers of a model. There are [different techniques for pruning a neural network](https://arxiv.org/html/2611.10866v1#S2) and I recently came across this paper titled "[The Surprising Effectiveness of Deleting Weights in LLM Post-Training](https://arxiv.org/abs/2611.10866)" that was making the rounds online.

The central thesis of the paper is that, when adapting a pretrained model or doing post training, instead of full finetuning or using Parameter efficient techniques like [LoRA](https://arxiv.org/abs/2106.09685), we can optimize an LLM for a particular task by learning which of its weights to delete. [Their method](https://arxiv.org/html/2611.10866v1#S4) learns which weights in the gate projections to set to zero, while keeping the remaining weights at their pretrained values. Interestingly, in their reinforcement learning experiments, they find that deleting weights leads to [less catastrophic forgetting](https://arxiv.org/html/2611.10866v1#S5.SS4) compared to the other finetuning methods they tested.

Despite the pruning framing, the focus of this paper is not model efficiency. The learned masks delete fewer than 0.05% of the model's weights, which is far too few to make the model meaningfully smaller or faster. The real goal is adaptation: teaching the model a new task while forgetting as little as possible of what it already knew. This is also not the first work to learn masks over frozen LLM weights. It builds on [MaskLLM](https://arxiv.org/abs/2409.17481), which learns masks over frozen weights to produce 2:4 sparsity, where 2 out of every 4 weights are zeroed. MaskLLM's goal was efficiency: deleting 50% of the weights in a hardware-friendly pattern to speed up inference. Deletion Tuning borrows several of MaskLLM's ideas but drops the fixed sparsity pattern, letting the model learn how many weights to delete, and that number turns out to be tiny.

In this blog post, I am going to try to breakdown what the problem is and a step by step instruction on how to understand the solution from first principles.

## What exactly are we trying to learn

Let's ignore all the nitty gritty details of the paper's implementation and first try to establish a first principles understanding of the problem.

Suppose we have a pre-trained linear layer with a weight matrix $W$ that maps an input $x$ to an output $y$, so $y = Wx$.

What deletion tuning ultimately learns is which weights to keep and which to set to zero. At inference time, we represent these choices as a binary mask $M$. Multiplying $W$ element wise with $M$, written as $W \odot M$, keeps each weight at its original value if the corresponding mask value is 1, or sets it to zero if the mask value is 0.

Consider this toy weight matrix:

$$
W=\begin{bmatrix} 0.8 & -0.3 & 0.5\\ 0.2 & 0.9 & -0.7\\ -0.4 & 0.1 & 0.6 \end{bmatrix}
$$

Here is what happens when we apply a binary mask to this matrix:

![A binary mask sets two weights to zero and keeps the other seven at their pretrained values.](../../assets/deletion-tuning/binary-mask.png)

With the mask $M$ , the model's forward pass effectively becomes $y = (W \odot M)x$,
where  $M\in\{0,1\}^{d_{\text{out}}\times d_{\text{in}}}$. So instead of directly optimizing a loss function w.r.t weights $W$ .  We would instead optimize $M^*=\underset{M\in\{0,1\}^{d_{\text{out}}\times d_{\text{in}}}} {\arg\min}\;\mathcal L_{\text{task}}(W\odot M)$  to learn a mask that minimizes the loss function without changing the pre-trained weights of the model.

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

![The hard mask jumps from zero to one at the threshold. Its gradient is zero on either side.](../../assets/deletion-tuning/hard-threshold.png)

The solution is to replace the step function with a function that returns a value between 0 and 1 but is differentiable everywhere and we can essentially apply a hard threshold as mentioned above and the solution is to use a sigmoid function

![Side-by-side plots show the hard step and the smooth sigmoid, whose slope at zero is one quarter.](../../assets/deletion-tuning/step-and-sigmoid.png)

With the sigmoid, we no longer learn the binary mask $M$ directly. Instead, we learn a matrix of real-valued scores $G$, one per weight and the same shape as $W$. At training time, each score passes through the sigmoid to produce a soft mask value between 0 and 1, which then multiplies the frozen weights. So instead of

$$
y = (W \odot M)x, \qquad M\in\{0,1\}^{d_{\text{out}}\times d_{\text{in}}},
$$

we now have

$$
y = \big(W \odot \sigma(G)\big)x, \qquad G\in\mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}.
$$

Because $\sigma$ is differentiable everywhere, gradients can flow from the loss back to every score in $G$, while $W$ stays at its pretrained values. At deployment, we recover a binary mask by thresholding the scores: keep a weight if $G_{ij} > 0$, and delete it otherwise.

If we look closely at the step function and the sigmoid, there is a simple relationship between the two. Suppose that before feeding a score $g$ into the sigmoid, we first multiply it by a constant $\alpha$, giving $\sigma(\alpha g)$. As $\alpha$ grows, the sigmoid gets steeper around zero and flatter everywhere else, so it looks more and more like the step function. In the limit, it becomes the step function:

$$
\lim_{\alpha\to\infty}\sigma(\alpha g)= \begin{cases} 1 & g>0\\ 0 & g<0 \end{cases}
$$

The paper uses exactly this idea. It introduces $\alpha$ as a hyperparameter that scales the scores in $G$, so the soft mask at training time becomes $\sigma(\alpha G)$. Increasing $\alpha$ makes the slope near zero steeper and the curve flatter away from zero, which pushes the soft mask values closer to 0 or 1. This raises a natural question: what happens to the gradients as the shape of the sigmoid changes?

The diagram below shows how the sigmoid and its gradient change with $\alpha$. Taking the derivative of the soft mask with respect to a score gives

$$
\frac{\partial}{\partial g}\sigma(\alpha g)=\alpha\,\sigma(\alpha g)\big(1-\sigma(\alpha g)\big),
$$

which peaks at $\alpha/4$ when $g = 0$ and decays towards zero as $|g|$ grows. At $\alpha = 100$, the gradient spikes for scores very close to 0 and is essentially zero everywhere else.

![As alpha grows from 1 to 100, the soft mask steepens and its gradient concentrates around zero.](../../assets/deletion-tuning/mask-sharpening.png)

This creates a trade-off. A larger $\alpha$ makes the soft mask behave more like the binary mask we will actually deploy, but it also shrinks the range of scores that receive a useful gradient. So we want the mask to be smoother early in training, when the scores still need to move, and sharper towards the end, when we want the soft mask to match the hard one. Scores that sit close to the boundary receive large updates that push them away from zero, to one side or the other. Once a score is far from zero, its gradient vanishes and its keep-or-delete decision stays fixed. By the end of training, most scores sit far from the boundary, so $\sigma(\alpha G)$ is almost exactly the binary mask $\mathbb{1}[G > 0]$. The paper calls this mask sharpening. It ramps $\alpha$ linearly from $10^3$ at the start of training to $10^4$ at the end.

Putting everything together, here is what deletion tuning looks like for a single linear layer in PyTorch. The pretrained weights and bias are stored as frozen buffers, and the only trainable parameter is the score matrix $G$::

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DeletionLinear(nn.Module):
    def __init__(self, linear: nn.Linear, alpha = 100):
        super().__init__()
        self.register_buffer("W", linear.weight.detach().clone(), True)
        self.register_buffer("b", linear.bias.detach().clone(), True)

        self.G = nn.Parameter(torch.full_like(self.W, 0.03))
        self.alpha = alpha

    def get_mask(self):
        if self.training:
            return F.sigmoid(self.alpha * self.G)
        else:
            return (self.G >0).to(self.W.dtype)

    def forward(self, X):
        soft_mask = self.get_mask()
        return X@(soft_mask * self.W).T + self.b

linear = nn.Linear(4, 3)
layer = DeletionLinear(linear)

X = torch.randn(8, 4)
y = layer(X)
```

## Initializing the Pruning Tensor $G$

Now that we have a sense of how the method works, the next question is how to initialize $G$. As with any neural network, initialization matters. Ideally, we want to initialize $G$ based on how important each weight is, so that the least important weights start out deleted and the most important ones start out kept.

![In a three-input neuron, magnitude pruning deletes the small weight on the largest input. Wanda keeps it and deletes a weight with a smaller contribution.](../../assets/deletion-tuning/weight-importance.png)

A natural first idea is to measure importance by the magnitude of each weight, $|W_{ij}|$. The problem is that this ignores the inputs to the layer. A weight with a small magnitude can still matter a lot if it multiplies an input feature that is consistently large, so magnitude alone could lead us to delete a weight the model relies on. Instead, we want an importance score that depends on both the weight matrix $W$ and the input activations $x$. This is the idea behind [Wanda](https://arxiv.org/abs/2306.11695), the pruning score the paper uses to initialize $G$.

![Matrices compare pruning by weight magnitude with Wanda, which scales each weight by the norm of its input feature before ranking it.](../../assets/deletion-tuning/wanda-pruning.png)

In a language model, this means scoring each weight $W_{ij}$ by combining its magnitude with the size of the input feature $x_j$ it multiplies. But a layer doesn't see a single input. It sees many tokens, each with its own activation vector, so we need a way to aggregate each feature's activations across all those tokens into one number. There are several options: the sum, the mean absolute value, the maximum absolute value, or the L2 norm of each feature across tokens. Each makes a different trade-off. The mean can hide a feature that is usually small but occasionally very large, while the maximum is dominated by a single outlier token.

The L2 norm is the natural choice, and we can derive it from the error that deleting a weight introduces. If we delete $W_{ij}$, the output $y_i$ for a single token changes by

$$
e = W_{ij}\,x_j .
$$

Across $T$ tokens, the total squared error is

$$
E = \sum_{t=1}^{T}\big(W_{ij}\,x_{t,j}\big)^2 = W_{ij}^2\sum_{t=1}^{T}x_{t,j}^2 .
$$

Taking the square root of both sides gives

$$
\sqrt{E} = |W_{ij}|\,\sqrt{\sum_{t=1}^{T}x_{t,j}^2} = |W_{ij}|\cdot\lVert X_j\rVert_2 ,
$$

where $X_j$ is the vector of feature $j$'s activations across all $T$ tokens. This is exactly the Wanda score: the weights with the lowest $|W_{ij}|\cdot\lVert X_j\rVert_2$ are the ones whose deletion changes the layer's output the least.

Given a weight matrix $W$ of shape $(d_{\text{out}}, d_{\text{in}})$ and the layer's input activations $X$ of shape $(T, d_{\text{in}})$, one row per token, the importance score looks like this in PyTorch:

```python
import torch

def get_weight_importance(W: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
	# (d_in,): ||X_j||_2 for each input feature
    feature_norms = X.norm(p=2, dim=0)
     # (d_out, d_in): |W_ij| * ||X_j||_2
    return W.abs() * feature_norms
```

Taking the norm over `dim=0` aggregates across tokens, leaving one value per input feature. Broadcasting then multiplies every weight in column $j$ of $W$ by $\lVert X_j\rVert_2$.

After computing a score $s_{ij}$ for every weight, we need to decide which weights count as high importance and which count as low importance. The paper does this with a quantile. It picks a small fraction $\eta$ and labels the weights whose scores fall in the bottom $\eta$ fraction as low importance, and all the others as high importance. By default $\eta = 1/2048$, so only about 0.05% of the weights are treated as candidates for deletion at the start of training. The calibration activations used to compute the scores come from prompts drawn from the task's training data: 2048 prompts for the reinforcement learning and supervised fine-tuning experiments, and 32 for distillation.

Rather than setting each score in $G$ to a fixed value, the paper samples it from one of two Gaussians depending on which group the weight falls into:

$$
G_{ij} \sim \begin{cases} \mathcal{N}(+0.03,\ 0.01^2) & \text{if } s_{ij} \text{ is above the } \eta\text{-quantile (keep)}\\ \mathcal{N}(-0.03,\ 0.01^2) & \text{otherwise (delete)} \end{cases}
$$

High-importance weights get positive scores, so they start out kept, and low-importance weights get negative scores, so they start out deleted. The means sit three standard deviations from zero, so almost every score lands on the intended side of the boundary. A few don't: about 0.135% of the high-importance scores fall below zero by chance. Because there are so many more high-importance weights than low-importance ones, this tail outweighs the $\eta$ fraction, and about 0.18% of the gate weights are deleted at initialization.
Scale matters here too. With $\alpha = 10^3$ at the start of training, a score of $\pm 0.03$ becomes $\alpha g = \pm 30$ inside the sigmoid. That puts the initial soft mask almost exactly at 0 or 1, so the model starts training from a mask that already matches the binary mask it would deploy. The method is also not very sensitive to $\eta$. Changing it by a factor of 4 moved accuracy by at most 0.8 points on Llama 8B and 1.7 points on Qwen 7B.
