---
title: "Paper Reproduction: The Surprising Effectiveness of Deleting Weights in LLM Post-Training"
description: |-
  The authors show that setting fewer than 0.05% of a pretrained LLM’s weights to zero, while leaving the rest untouched, can match full fine-tuning in their experiments on reinforcement learning, supervised fine-tuning, and on-policy distillation.

  In this post, I work through deletion tuning from first principles, starting with how the model learns which weights to delete and other low-level details from the paper.
publishedAt: 2026-12-04
draft: true
notebook: true
topics: ["Transformers"]
readingMinutes: 20
---

Usually when finetuning a model, you either do full fine-tuning or use a parameter-efficient fine-tuning technique like LoRA and in some instances, you might also choose to train specific layers of the model while keeping the rest frozen. I recently came across [this paper](https://arxiv.org/abs/2611.10866) that shows that simply setting a small subset of a pretrained model’s weights to zero, while keeping the rest frozen, is surprisingly effective for adapting model to new tasks.

What I found particularly interesting was how few weights they needed to delete to achieve this. By zeroing fewer than **0.05% of the model’s weights**, the authors were able to match the performance of full fine-tuning at scale across reinforcement learning (RL), supervised fine-tuning (SFT), and on-policy distillation. The resulting models also generalize surprisingly well to held-out benchmarks and exhibit [less catastrophic forgetting](https://arxiv.org/html/2611.10866v1#S5.SS4) in their reinforcement learning experiments. For context, on Llama 8B, the authors report [83.55% accuracy on GSM8K](https://arxiv.org/html/2611.10866v1#S5.T1) compared to 83.24% with full fine-tuning. The learned mask takes up just 8.4 MB compared to roughly 30 GB for the fully fine-tuned checkpoint.

While the idea is conceptually simple, there are quite a few low-level implementation details that aren’t immediately obvious from reading the abstract. For instance, how exactly do we learn which weights to delete? How do we use gradient descent to learn a binary mask? And how do we initialize this mask?

In this blog post, I’ll try to break down how deletion tuning works from first principles, walk through some of these implementation details, and attempt to reproduce the results from the paper.

## What exactly are we trying to learn?

Let’s start with a single pretrained linear layer. Its weight matrix $W$ maps an input $x$ to an output $y$, so $y = Wx$.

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

A natural first idea is to measure importance by the magnitude of each weight, $|W_{ij}|$. The problem is that this ignores the inputs to the layer. A weight with a small magnitude can still matter a lot if it multiplies an input feature that is consistently large, so magnitude alone could lead us to delete a weight the model relies on. 

![In a three-input neuron, magnitude pruning deletes the small weight on the largest input. Wanda keeps it and deletes a weight with a smaller contribution.](../../assets/deletion-tuning/weight-importance.png)

Instead, we want an importance score that depends on both the weight matrix $W$ and the input activations $x$. This is the idea behind [Wanda](https://arxiv.org/abs/2306.11695), the pruning score the paper uses to initialize $G$.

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

## Putting it all together

We've seen how to learn a binary mask, initialize the pruning tensor $G$ and gradually sharpen the mask during training. Let's recap how these steps fit together when we fine-tune Qwen3.5-0.8B on GSM8K. You can find the end-to-end training code in the notebook.

<p id="notebook"><strong><a href="https://colab.research.google.com/github/ToluClassics/toluclassics.github.io/blob/codex/deletion-tuning-draft/src/notebooks/deletion-tuning.ipynb">Open in Colab</a> · <a href="/notebooks/deletion-tuning.ipynb" download>Download notebook</a></strong></p>

**1. Freeze the pretrained model**

We'll start by freezing all the pretrained parameters of the model using `model.requires_grad_(False)`. Following the paper, we'll restrict deletion tuning to the `gate_proj` layers in the MLP blocks of the transformer. One ablation I'd be interested in trying is extending deletion tuning to other layers of the transformer.

For Qwen3.5-0.8B, each `gate_proj` has a weight matrix of shape $(3584, 1024)$. Across 24 transformer blocks, this means we'll be optimizing approximately 88 million scores.

**2. Collect the input activations**

We'll register a forward hook on each of the `gate_proj` layers and run 100 examples from our training dataset through the model. For each layer, we'll maintain a running sum of the squared input activations across all tokens and take the square root at the end to obtain the L2 norm of each input feature.

**3. Initialize the pruning tensors**

Using the input activations collected in the previous step, we'll compute the Wanda score for each weight.

$$
S_{ij} = |W_{ij}| \cdot \lVert X_j \rVert_2
$$

We'll then identify the $1/2048$ fraction of weights with the lowest Wanda scores in each layer and initialize their corresponding entries in $G$ by sampling from $\mathcal{N}(-0.03, 0.01^2)$. The remaining entries are sampled from $\mathcal{N}(0.03, 0.01^2)$.

Recall that we estimated earlier that approximately 0.18% of the gate weights would be deleted at initialization. Here's what we get when we run this on Qwen3.5-0.8B.

```text
161,701 of 88,080,384 gate weights masked (0.1836%)
Fraction of the full model masked: 0.0215%
```

**4. Replace the linear layers**

We'll replace each `gate_proj` layer with our `DeletionLinear` implementation, passing in the original pretrained layer and the corresponding pruning tensor $G$ we initialized in the previous step. At this point, the only trainable parameters in our model should be the pruning tensors.

**5. Train the model**

We'll optimize the cross-entropy loss on the assistant's responses along with an additional regularization term that discourages the model from deleting weights with large magnitudes.

$$
\mathcal{L} =
\mathcal{L}_{\text{SFT}}
-\lambda\sum_{l=1}^{L}
\left\|W_l\odot\sigma(\alpha G_l)\right\|_F^2
$$

We'll set $\lambda=10^{-5}$ and linearly increase $\alpha$ from $10^3$ to $10^4$ over the course of training using a Hugging Face `TrainerCallback`.

**6. Apply the learned binary mask**

Once training is complete, we'll obtain our binary masks by thresholding the learned pruning tensors at zero.

$$
W_{\text{new}} = W \odot \mathbb{1}[G>0]
$$

We can now replace each `DeletionLinear` layer with a standard `nn.Linear` layer containing the newly masked weights and save the model using `save_pretrained()`.
