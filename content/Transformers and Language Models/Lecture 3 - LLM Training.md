Based on **Stanford CME 295: Transformers & Large Language Models**, which is also the source of the figures: [Video](https://www.youtube.com/watch?v=S3bCDcJhz4s) · [Slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture3.pdf) · [Syllabus](https://cme295.stanford.edu/syllabus/)

The main question: ==how does an architecture full of random numbers become a helpful assistant?== We have seen what an LLM looks like in [[Lecture 2 - Large Language Models]]. Now we train it, in several stages, and each one fixes a problem left by the previous one:

| Problem | Solution | Idea |
| ------- | -------- | ---- |
| Training one model per task is a waste | [[#2. Pretraining\|Pretraining]] | Learn language once, reuse it everywhere |
| The model has only seen short texts | [[#3. Midtraining and Long Context\|Midtraining]] | Better data, longer texts |
| It continues the text, it doesn't answer | [[#4. Supervised Finetuning (SFT)\|SFT]] | Show examples of good answers |
| Updating billions of weights is expensive | [[#LoRA: finetuning with few parameters\|LoRA]] | Train only two small matrices per layer |
| It knows what to do, not what to avoid | [[#5. Preference Tuning\|Preference tuning]] | Compare good and bad answers |
| Hard problems need more than one step | [[#6. Reasoning\|Reasoning]] | Reward the answers that are correct |
| One reward for a long answer says little | [[#7. On-Policy Distillation\|On-policy distillation]] | A teacher corrects every token |

## 1. The Big Picture

In traditional machine learning we train a new model from scratch for each task. With LLMs we use **transfer learning**: one very expensive training to learn language, then much cheaper ones to adapt the model.

![[pretraining_then_tuning.png|500]]

Let's ask the same question after each stage, *"Can I put my teddy bear in the washer?"*:

| After | The model answers |
| ----- | ----------------- |
| **Pretraining** | *Teddy bears are often made of materials like polyester and cotton, with plastic eyes...* |
| **+ SFT** | *No, it might get damaged. Try hand washing instead.* |
| **+ Preference tuning** | *It's better not to. Your teddy could get hurt! A gentle hand wash is safer.* |

==Pretraining gives **knowledge**, SFT gives the **behavior** of an assistant, preference tuning refines the **style** and removes what we don't want.==

Everything after pretraining and midtraining is also called **post-training**.

> [!info] [Video 3:33](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=213s)

## 2. Pretraining

==**Goal**: learn the patterns of language and code, by predicting the next token on a huge amount of text.==

Nobody labels the data: in any text, the correct answer is simply the token that comes next.

![[teacher_forcing.png|600]]

- **All the predictions happen in parallel** → thanks to the causal mask, each position only sees the tokens before it. One sentence gives many training examples in a single pass
- **Teacher forcing** → the input is always the real text, even if the model would have predicted something else

For example, the text is "The cat sat", but after "The" the model finds "dog" more likely than "cat". The next input is still "The **cat**", and the loss only looks at the probability given to "cat".

> [!note] Training is not like real use
> When we use the model, it reads the tokens it wrote itself, mistakes included. In pretraining it never sees its own mistakes, so it doesn't learn to recover from them. We come back to this in [[#7. On-Policy Distillation|section 7]].

### The loss

==We want the parameters θ that maximize the probability of our model seeing the training data.==
This means choosing the weights $\theta$ that make the model give the real text the highest probability.

The training data is a sequence of tokens, so this is the quantity to **maximize**:

$$
p_\theta(x_1, x_2, \dots, x_T)
$$

From the basics of probability, we can write it one token at a time, each one given the tokens before it:

$$
p_\theta(x_1) \times p_\theta(x_2 \mid x_1) \times \dots \times p_\theta(x_T \mid x_1, \dots, x_{T-1})
$$

This is what the LLM gives us: the probability of the next token. In a shorter form:

$$
\prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})
$$

**The problem**: these are all numbers between 0 and 1, so their product tends to 0, and the computer can't handle it well. So we take the **log**, which turns the product into a sum:

$$
\sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
$$

We still want to maximize this. But in machine learning we like to **minimize**, so we put a minus in front. Then we divide by the number of tokens $T$, so that the scale doesn't depend on the length of the text. This is the **cross-entropy** [[Loss Function|loss]]:

$$
\mathcal{L}_{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})
$$

In words: look at the probability given to each correct token, take $-\log$, and average over the $T$ tokens. For example, with made-up probabilities:

| The model reads | Correct token | Its probability | $-\log p$ |
| --------------- | ------------- | --------------- | --------- |
| `A` | `teddy` | 0.05 | 3.00 |
| `A teddy` | `bear` | 0.80 | 0.22 |
| `A teddy bear` | `is` | 0.50 | 0.69 |
| `A teddy bear is` | `reading` | 0.10 | 2.30 |
| | | **Average (loss)** | **1.55** |

==A good prediction costs almost nothing, a surprise costs a lot.== After `teddy`, the token `bear` is easy. After `A`, almost anything can come.

> [!note] Bits per byte: the same loss, rescaled
> The value of the loss depends on the tokenizer. If the same text is cut into more tokens, we divide by a bigger $T$. So we can't compare the losses of two models with different tokenizers.
>
> The number of **bytes** of a text doesn't depend on the tokenizer, so we measure the loss per byte:
>
> $$
> \text{BPB} = \mathcal{L}_{CE} \times \frac{T}{B} \times \frac{1}{\log 2}
> $$
>
> - $T$ → number of tokens
> - $B$ → number of bytes in the input (each character is encoded with one or more bytes)
> - $T / B$ → from "per token" to "per byte"
> - $1 / \log 2$ → only changes the unit, so that we can read the result in bits
>
> For example (made-up numbers), a text of 20 bytes is 4 tokens for model A, with loss 1.50, and 8 tokens for model B, with loss 0.75. B looks twice as good, but both have a BPB of 0.43: they are equally good.

> [!info] [Video 10:00](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=600s) · [Bits per byte 14:48](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=888s)

### The data

The size is in the order of **trillions of tokens**. For example, GLM-5 was pretrained on almost 30 trillion. The main sources:

- **Web** → Common Crawl (a copy of a large part of the internet), Wikipedia
- **Code** → GitHub, Stack Overflow
- **Maths and science** → papers, books

==Quality matters as much as quantity.== The raw web is full of spam and duplicates, and after filtering only around 1% may be left.

**How much code, how much web?** A practical method is to train many **small** models on different mixtures, see which works best, and use that recipe for the large one.

**Can we repeat the same data?** Yes, but not forever:

![[repeating_pretraining_data.png|420]]

Up to about 4 passes, repeated data is almost as good as new data. After that the benefit drops quickly, and around 40 passes it is gone.

> [!info] [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264), Muennighoff et al., 2023 · [RegMix](https://arxiv.org/abs/2407.01492) (choosing the mixture), Liu et al., 2024 · [DataComp-LM](https://arxiv.org/abs/2406.11794), Li et al., 2024 · [Video 17:03](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1023s)

### Model collapse

More and more of the web is written by AI. What happens if we train models on the output of other models? It is like making a **photocopy of a photocopy**: each time some detail is lost.

![[model_collapse.png|380]]

1. A dataset is a limited sample, so rare things are already missing
2. The model is not perfect, so it learns the common things better than the rare ones
3. The next model learns from this text, where the rare things are even rarer

==After a few rounds the variety disappears: this is **model collapse**.== This is why so much work goes into filtering the data.

> [!info] [The Curse of Recursion](https://arxiv.org/abs/2305.17493), Shumailov et al., 2023 · [Video 93:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=5600s)

### The limits of a pretrained model

- **Cost** → at least millions of dollars, a lot of time and electricity
- **Knowledge cutoff** → it knows nothing about what happened after its data was collected
- **Knowledge is hard to edit** → a fact is spread over many weights, so we cannot just correct it
- **It can repeat its training text**, which is a problem for copyright
- **It doesn't answer** → it only continues the text, as in the teddy bear example

> [!info] [Video 29:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1760s)

## 3. Midtraining and Long Context

**Midtraining** sits between pretraining and finetuning. ==The task is still to predict the next token, but on less data, of higher quality and closer to what we need==: more code and maths, for example, if we want a model that reasons well.

It is also the moment to teach the model to use **long texts**. For efficiency, pretraining uses pieces of only a few thousand tokens.

![[pretraining_midtraining_stages.png|600]]

On the left, the number below each box is the length of the texts: GLM-5 goes from 4K up to 200K tokens.

**Why is it hard?**

- **Compute** → the cost of attention grows with the square of the length
- **Data** → we need texts where the end really depends on something said much earlier, and they are rare. Whole books, large code changes and synthetic data are used
- **Positions** → the model has never seen such long distances

**How is it done?**

- **Curriculum learning** → increase the length step by step: 4K, 32K, 128K, 1M
- **Adapting RoPE**, for example with **YaRN** → change its frequencies, so that long distances look familiar to the model

**Why are long texts a problem?** [[Lecture 2 - Large Language Models#RoPE (Rotary Position Embeddings)|RoPE]] rotates each token by an angle that depends on its position. When attention compares two tokens, only the difference between their angles counts, which is their **distance**. In a text of 4K tokens, two tokens are never more than 4K apart, so the model has never seen longer distances.

For example (simplified, with made-up angles), with a rotation of 90° every 4K tokens:

| Two tokens at positions | Distance | Angle between them | Seen in training? |
|---|---|---|---|
| 100 and 1,100 | 1K | 22.5° | Yes ✓ |
| 50,000 and 51,000 | 1K | 22.5° | Yes ✓ |
| 100 and 8,100 | 8K | 180° | **No ✗** |

A high position is not a problem by itself (second row): only the long distances are new.

==RoPE works at any length, but the model only learned to read the distances it saw in training.== RoPE has nothing to learn, but the matrices $W_Q$ and $W_K$ do, and here they were trained only with angles up to 90°. With a new angle the model may get confused: it can ignore an important token far away, or give weight to a useless one.

**The solution** is to **interpolate the frequencies**, which means rotating more slowly. At half the speed, a distance of 8K gives 90°, an angle that the model can already read.

The final length is decided from the start, to know how much to slow down. The model then trains on long texts with the new frequencies, and keeps them when we use it.

> [!info] [YaRN](https://arxiv.org/abs/2309.00071), Peng et al., 2023 · [Olmo 3](https://arxiv.org/abs/2512.13961), Team Olmo, 2025 · [GLM-5](https://arxiv.org/abs/2602.15763), GLM-5 Team, 2026 · [Video 22:05](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1325s) · [RoPE 23:37](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1417s)

## 4. Supervised Finetuning (SFT)

==**Goal**: change the behavior of the model by tuning its weights, to make it an assistant that can answer prompts.== It is still next-token prediction, but this time on pairs of instructions and responses.

| Input | Ideal answer |
| ----- | ------------ |
| *List three fun activities a teddy bear might do on a rainy day.* | *Sure! 1. Read poetry with friends. 2. Be cute. 3. Hug its owner tightly.* |
| *Explain why a teddy bear is a great friend.* | *A teddy bear is a great friend because it provides comfort...* |

==When the examples are instructions like these, it is called **instruction tuning**.== This is what turns a model that continues text into an assistant.

- **Data** → dialogs, maths, code, safety, written by people or generated by other models
- **Size** → from thousands to millions of examples, tiny compared with pretraining

### The loss only looks at the answer

The model still predicts the next token, with the same cross-entropy. The difference is that ==the prompt is given, so we only measure the tokens of the answer.== With $x$ the prompt and $y$ the answer:

$$
\mathcal{L}_{SFT} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t})
$$

| Symbol                         | Meaning                                                   |
| ------------------------------ | --------------------------------------------------------- |
| $x$                            | The prompt, given to the model                            |
| $y_t$                          | The token of the answer to predict, at position $t$       |
| $y_{<t}$                       | The tokens of the answer before $y_t$                     |
| $T$                            | The number of tokens in the answer, without the prompt    |
| $p_\theta(y_t \mid x, y_{<t})$ | The probability that the model gives to the correct token |
| $\theta$                       | The weights of the model, the part we train               |

![[sft_loss_on_answer.png|650]]

The gray tokens at the bottom are the prompt, and nothing is predicted above them. In PyTorch we mark them with `-100`, the value that `cross_entropy` ignores:

```python
# tokens: prompt + answer
# logits: the output of the model for each token
labels = tokens.clone()
labels[:prompt_length] = -100

# Each position predicts the next token
loss = F.cross_entropy(logits[:-1], labels[1:])
```

**What makes it difficult:**

- **The model copies what we show it** → a few bad examples are enough to teach a bad habit
- **The balance matters** → too many examples of one type, and the model answers everything in that way
- **It is hard to evaluate** → there is no single correct answer

> [!info] [Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652), Wei et al., 2021 · [Video 32:00](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=1920s)

### LoRA: finetuning with few parameters

The pretrained model already knows almost everything it needs, we only want to steer it, in order to answer with a better tone. Do we really have to update billions of weights?

==**LoRA** (*Low-Rank Adaptation*) freezes the original weights, and learns a small correction written as the product of two thin matrices.== With $W_0$ the original weights:

$$
W = W_0 + B A
$$

![[lora_matrices.png|520]]

**How much do we save?** Take a layer of 4096 × 4096, with thin matrices of **rank** $r = 16$ (their short side):

| | Shape | Parameters to train |
| --- | --- | --- |
| Full finetuning | 4096 × 4096 | 16,777,216 |
| LoRA | (4096 × 16) + (16 × 4096) | 131,072, **less than 1%** |

Results are often close to full finetuning, especially when the finetuning dataset is not too large.

**Swap the matrices, swap the task.** We store the large model once, plus a small pair of matrices for each task:

![[lora_swap_tasks.png|550]]

**Where do we apply it?** The original paper used the attention layers. Today the advice is to include the feed-forward layers too, because that is where most of the parameters are.

```python
class LoRALinear(nn.Module):
    def __init__(self, layer, r=16, alpha=32):
        super().__init__()
        # W0 is frozen
        self.layer = layer.requires_grad_(False)
        d_in, d_out = layer.in_features, layer.out_features
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.01)
        self.B = nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r

    def forward(self, x):
        change = x @ self.A.T @ self.B.T
        return self.layer(x) + self.scale * change
```

$B$ starts at zero, so at the beginning the model behaves exactly like the original one. `alpha` controls how strong the correction is.

> [!info] [LoRA](https://arxiv.org/abs/2106.09685), Hu et al., 2021 · [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/), Schulman et al., 2025 · [Video 39:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=2360s)

## 5. Preference Tuning

With SFT we only tell the model what to do. If it answers *"I'd suggest you do not spend much time with your teddy bear at all"*, we have no way to say **"not like this"**.

==**Preference tuning** uses pairs of answers to the same prompt, one better and one worse.==

![[preference_pair.png|550]]

- **Comparing is easier than writing** → choosing the better of two poems takes seconds, writing a good one doesn't
- **Comparing is easier than scoring** → *"is this answer worth 6 or 7?"* is hard, *"which one is better?"* is not

There are three ways to judge the answers. In the figure, each "Obs" (observation) is a prompt with one answer:

![[preference_data_types.png|600]]

- **Pointwise** → give each answer a score. Hard for people, because it needs an absolute judgment
- **Pairwise** → say which of two answers is better. ==This is the most used, because it is the simplest==
- **Listwise** → rank a list of answers, from the best to the worst

**How do we collect the pairs?** We give the same prompt to the SFT model twice, with a [[Lecture 2 - Large Language Models#Temperature|temperature]] above 0 to get different answers. Then a person, or another LLM, picks the better one.

There are two main ways to use them: **RLHF** and **DPO**.

> [!info] [Video 46:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=2780s) · [Pointwise, pairwise, listwise 50:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3020s)

### RLHF, step 1: the reward model

==**Goal**: know which answers are good and which are bad, with a **reward model**.==

**RLHF** means *Reinforcement Learning from Human Feedback*. People cannot judge every answer during training, so first we build a model that imitates their judgment.

> [!note] Intuition first
> RLHF is quite technical, so here we focus on the idea. The mathematical part of reinforcement learning is in [[Lecture 4 - Reinforcement Learning]].

==The **reward model** reads a prompt and an answer, and returns a score (reward): high if people would like it.==

How do we learn a score if we only have comparisons? We say that the probability that answer $i$ beats answer $j$ depends on the **difference** between their scores. ==This is the **Bradley-Terry** formula:==

$$
P(y_i > y_j) = \frac{e^{r_i}}{e^{r_i} + e^{r_j}} = \sigma(r_i - r_j) \qquad \text{with} \quad \sigma(x) = \frac{1}{1 + e^{-x}}
$$

Here $r_i$ and $r_j$ are the scores (**rewards**) of the two answers.

**Training:** For each prompt $x$ we have a winning answer $\hat{y}_w$ and a losing one $\hat{y}_l$. The same reward model scores both, and the loss compares the two scores:

![[reward_model_training.png|420]]

**Where does the loss come from?** From the same idea as the [[#The loss|cross-entropy]]: we want the parameters $\theta$ that maximize the probability of what we saw in the data. Here, we saw that the winning answer is preferred over the losing one, so we **maximize**:

$$
P(\hat{y}_w > \hat{y}_l) = \sigma\big(r_\theta(x, \hat{y}_w) - r_\theta(x, \hat{y}_l)\big)
$$

As before, we take the **log**, because small numbers are hard for a computer and the best $\theta$ stays the same. Then we put a minus in front, to **minimize**:

$$
\mathcal{L}(\theta) = -\mathbb{E}\Big[\log \sigma\big(r_\theta(x, \hat{y}_w) - r_\theta(x, \hat{y}_l)\big)\Big]
$$

Some examples for one pair:

| Score of the better | Score of the worse | $P$(better wins) | Loss |                         |
| ------------------- | ------------------ | ---------------- | ---- | ----------------------- |
| 2                   | 0                  | 0.88             | 0.13 | Right, almost no change |
| 1                   | 1                  | 0.50             | 0.69 | Undecided               |
| 0                   | 2                  | 0.12             | 2.13 | Wrong, big correction   |

So training pushes the score of the better answer up and the other one down. In PyTorch:

```python
loss = -F.logsigmoid(r_better - r_worse).mean()
```

**What is the architecture of the reward model?** There are two common choices:

- **An LLM with a different last layer** → we take the vector of the last token and turn it into one number, instead of predicting the next token. The advantage is that we reuse a model that we already have
- **An encoder-only model**, like BERT → we do the same with the vector of the `[CLS]` token

**How much data?** In the order of 10,000 comparisons, labeled by people. This is the "HF" (human feedback) in RLHF.

> [!info] [InstructGPT](https://arxiv.org/abs/2203.02155), Ouyang et al., 2022 · [RewardBench](https://arxiv.org/abs/2403.13787), Lambert et al., 2024 · [Video 54:10](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3250s) · [Loss 57:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3440s) · [Architecture 60:00](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3600s)

### RLHF, step 2: reinforcement learning

==**Goal**: change the weights of the LLM to promote good answers and penalize bad ones, with **reinforcement learning** and the reward model.==

Now the reward model is frozen, and it becomes the judge of the LLM:

![[rlhf_loop.png|600]]

1. The LLM reads a prompt and writes an answer
2. The reward model gives it a score
3. We update the LLM: good answers become more likely, bad ones less likely

The loss has two parts that pull in opposite directions:

- **Get a high reward**
- **Don't move too far from the starting model** (the SFT one)

Why the second one? Because the judge is not perfect. ==If we only maximize the score, the model finds tricks to please the judge without giving better answers: this is **reward hacking.**== For example, if the reward model slightly prefers long answers, the LLM learns to write endless ones. It is like a student who studies only to pass the test.

**Agent and policy.** These words come from reinforcement learning. An **agent** looks at the situation (**state**), chooses an **action**, and receives a **reward**. The **policy** $\pi_\theta$ is how it chooses: the probability of each action in that state.

![[rl_agent_policy.png|520]]

Here the agent is the LLM, the state is the text so far, and the action is the next token. ==So the policy is the probability that the LLM gives to the next token, and this is why the LLM itself is called the policy.==

> [!note] What about the maths?
> How a reward can update the weights is the topic of [[Lecture 4 - Reinforcement Learning]].

> [!info] [InstructGPT](https://arxiv.org/abs/2203.02155), Ouyang et al., 2022 · [Video 61:30](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3690s) · [Agent and policy, Lecture 4](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=314s)

### DPO: skipping the reward model

RLHF is complex: several models to manage, and a delicate training. ==**DPO** (*Direct Preference Optimization*) learns directly from the pairs, with a normal supervised loss.==

It uses the same loss as the reward model, with the winning answer $y_w$ and the losing one $y_l$:

$$
\begin{aligned}
\mathcal{L}_{DPO}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Bigg[ \log \sigma \Bigg( & \underbrace{\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}}_{r_\theta(x, y_w)} \\[0.5em]
- \; & \underbrace{\beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}}_{r_\theta(x, y_l)} \Bigg) \Bigg]
\end{aligned}
$$

It looks scary, but it is the Bradley-Terry formula with a special reward, which comes from the LLM itself:

$$
r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

| Symbol | Meaning |
| ------ | ------- |
| $\pi_\theta(y \mid x)$ | The probability of the answer $y$ for the LLM that we are training |
| $\pi_{\text{ref}}(y \mid x)$ | The same probability for the starting model (the SFT one), which is frozen |
| $\beta$ | A number that we choose: the higher it is, the closer we stay to the starting model |
| $\mathcal{D}$ | The set of pairs, each one with its prompt $x$ |

So the reward says how much more likely an answer has become, compared with the starting model.

**What does the loss push the model to do?** The loss is low when the difference $r_\theta(x, y_w) - r_\theta(x, y_l)$ is **as big as possible**. There are two ways to make it bigger:

- **Raise $r_\theta(x, y_w)$** → make the winning answer more likely than it was for the starting model
- **Lower $r_\theta(x, y_l)$** → make the losing answer less likely than it was for the starting model

**Advantages:**

- **No separate reward model** to train
- **It works directly on the preference data**, the pairs that we already have
- **It is similar to Bradley-Terry**, only with a special kind of reward

| | RLHF | DPO |
| --- | --- | --- |
| Training | Two stages, with reinforcement learning | One stage, supervised |
| Extra models | Reward model, value model, starting model | Only the starting model |
| Learns from | Answers written by the model during training | A fixed set of pairs |
| Results | No clear winner, it depends on the task | Same |

> [!info] [DPO](https://arxiv.org/abs/2305.18290), Rafailov et al., 2023 · [Is DPO Superior to PPO?](https://arxiv.org/abs/2404.10719), Xu et al., 2024 · [Video 65:50](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=3950s) · [What the loss does 67:35](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=4055s)

## 6. Reasoning

Here **reasoning** simply means the ability to solve a problem in steps:

- **Not reasoning** → *"What is the course code of Stanford's Transformers & LLMs class?"* You know it or you don't
- **Reasoning** → *"The bear was born in 2020. How old is it now?"* You have to work it out

[[Lecture 2 - Large Language Models#Chain of thought|Chain of thought]] already helps, but we have to ask for it in the prompt. ==A **reasoning model** is trained to think before answering, by itself and at a much larger scale.==

The thinking is written between two special tokens, and then comes the answer:

```text
<think>
It is 2026 now. Subtract the birth year:
2026 - 2020 = 6.
</think>
The bear is 6 years old.
```

These models became popular between 2024 and 2025, with OpenAI o1 and DeepSeek-R1, the first to explain openly how it was trained. Today almost all large models work like this.

> [!note] We pay for the thinking too
> The reasoning is part of the output, so its tokens are charged, even when they are hidden. Providers often show only a summary, because the full reasoning may contain private information, and because others could use it to train their own models.

> [!info] [Video 72:00](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=4320s)

### Verifiable rewards

How do we teach it? For maths and code we don't need a reward model, because ==we can **check** if the answer is correct:==

- **Maths** → compare the result with the known solution
- **Code** → run the tests

![[verifiable_reward_code.png|600]]

This reward is cheap, objective, and much harder to trick. A second small reward checks the format, so that the answer includes the reasoning. Nobody has to write the reasoning itself: the model is free to find what works.

> [!info] [Video 79:10](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=4750s)

### GRPO

==**Goal**: maximize the advantages, without deviating too much from the starting model.==

**GRPO** (*Group Relative Policy Optimization*) is a popular algorithm for this training. The idea is to let the model try several times, and compare the attempts **with each other**:

![[grpo_overview.png|620]]

For the question about the bear born in 2020, with four attempts:

| Attempt | Answer | Reward | Average of the group | Advantage |
| ------- | ------ | ------ | -------------------- | --------- |
| 1 | 6 | 1 | 0.5 | **+0.5** → do it more |
| 2 | 7 | 0 | 0.5 | **−0.5** → do it less |
| 3 | 6 | 1 | 0.5 | **+0.5** → do it more |
| 4 | 5 | 0 | 0.5 | **−0.5** → do it less |

==The **advantage** says how much better an attempt is than the others.== If all are correct, all the advantages are zero: the question is too easy and there is nothing to learn.

So the objective has two parts, with the same mindset as [[#RLHF, step 2: reinforcement learning|RLHF]]:

- **Maximize the advantages** → if an answer is better than the group, do more of that. If it is worse, do less
- **Don't deviate too much from the starting model** → a penalty keeps the new model close to it

**What changes from RLHF?** The rewards are verifiable, so we don't need a reward model: we just compare the answer with the known solution. The maths is in [[Lecture 4 - Reinforcement Learning#5. GRPO|Lecture 4]].

> [!info] [DeepSeekMath](https://arxiv.org/abs/2402.03300), Shao et al., 2024 · [Video 81:00](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=4860s)

### What emerges

![[deepseek_r1_training.png|650]]

On the left, the accuracy on maths problems grows during the training. On the right, the answers become longer and longer. ==Nobody asked for longer answers: the model discovered that thinking more leads to more correct results.==

It even learned to stop and correct itself (*"Wait, wait. Wait. That's an aha moment"*):

![[deepseek_r1_aha_moment.png|480]]

> [!info] [DeepSeek-R1](https://arxiv.org/abs/2501.12948), DeepSeek-AI, 2025 · [Video 82:40](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=4960s)

## 7. On-Policy Distillation

The methods seen so far have opposite problems:

- **RLHF and GRPO: the reward is too coarse** → we get one reward for the **whole answer**. It says if the answer is right or wrong, but not which token was good or bad. This is a **sparse** signal
- **SFT: the text is not written by the model** → we get a signal on **every token** (a **dense** signal), but on answers written by others. They can be different from what the model really generates. This is called **off-policy**

| | Off-policy (SFT) | On-policy (RLHF, GRPO) |
| --- | --- | --- |
| The model learns from | Text written by others | Its own answers |
| It sees its own mistakes | No ✗ | Yes ✓ |
| Signal | Dense: on every token ✓ | Sparse: one reward for the whole answer ✗ |

The solution combines the best of both: the model writes its own answer, and it gets a signal on every token.

==**On-policy distillation (OPD)**: the model (**student**) writes the answer, and a stronger model (**teacher**) judges every token.==

![[on_policy_distillation.png|600]]

The question is *What is 5 + (2 × 3)?*, and the student ignores the parentheses: it computes 5 + 2 = 7, then 7 × 3 = 21. The numbers below are the probability that the teacher gives to each token:

- The `2` after `5 +` gets only **5%** → this is where the mistake starts
- The `21` at the end gets **99%** → given what was written before, it is the logical continuation

With a single reward we would only know that 21 is wrong. ==Here we know exactly **where** it went wrong.== Training makes the predictions of the student closer to those of the teacher, token by token.

**Who can be the teacher?**

- **A stronger model** → the classic case
- **The same model, with the solution in its prompt** → *self-distillation*: knowing the answer, it can judge better
- **Several specialists** → one for maths, one for code, and so on. A single student learns from all of them

> [!info] [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649), Agarwal et al., 2023 · [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), Thinking Machines, 2025 · [Self-distillation](https://arxiv.org/abs/2601.18734), Zhao et al., 2026 · [Multi-teacher](https://arxiv.org/abs/2606.30406), Ma et al., 2026 · [Video 83:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=5000s)

## 8. A Real Example: GLM-5

GLM-5 is an open model with a detailed technical report, so we can see all the stages together:

| Stage | Data | Text length | What it learns |
| ----- | ---- | ----------- | -------------- |
| **Pretraining 1** | 18T tokens, mostly web | 4K | Language |
| **Pretraining 2** | 9T tokens, code and reasoning | 4K | Code, maths, science |
| **Midtraining 1** | 1T tokens, long code and reasoning | 32K | Longer texts |
| **Midtraining 2** | 500B, then 50B tokens | 128K, then 200K | Very long texts, agent tasks |
| **SFT** | Chat, reasoning, code | | To be an assistant, to think first |
| **RL** | Maths, coding agents, general quality | | To solve tasks reliably |
| **Distillation** | Its own previous versions | | Not to forget |

==From pretraining to SFT, each stage uses less data than the one before, but of higher quality.==

**How are the texts prepared?** The model needs pieces of fixed length, and the solution changes with the stage:

- **Concatenate and chunk** (pretraining) → join all the documents and cut every 4K tokens, even in the middle of a sentence. Simple, and nothing is wasted
- **Best-fit packing** (midtraining) → put together documents that fit without cutting them, and fill the empty space with `[PAD]`. Cutting a long document would destroy the distant links we want to teach

**Why the distillation at the end?** RL is done in three rounds: reasoning, agents, general quality. While the model learns the last one, it can get worse at the first: this is **catastrophic forgetting**. ==The solution is on-policy distillation, where the teachers are the previous versions of the model itself.==

![[glm5_post_training.png|420]]

> [!info] [GLM-5](https://arxiv.org/abs/2602.15763), GLM-5 Team, 2026 · [Video 88:20](https://www.youtube.com/watch?v=S3bCDcJhz4s&t=5300s)

## 9. Key Takeaways

- **Pretraining** learns language and knowledge by predicting the next token, on trillions of tokens. The result continues text, it doesn't answer
- **Midtraining** does the same on better and longer texts
- **SFT** teaches the behavior with examples, and the loss only looks at the answer
- **LoRA** trains two small matrices instead of the whole layer
- **Preference tuning** learns from comparisons: **RLHF** with a reward model and reinforcement learning, **DPO** directly from the pairs
- **Reasoning** is trained with rewards that can be verified, comparing several attempts (**GRPO**)
- **On-policy distillation** combines the two worlds: the model learns from its own answers, with feedback on every token
- A reward is never perfect, so the model must not move too far from where it started

Look next: [[Lecture 4 - Reinforcement Learning]]
