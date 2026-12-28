Based on **Stanford CME 295: Transformers & Large Language Models**, which is also the source of the figures: [Video](https://www.youtube.com/watch?v=3Vaj0Oka_t4) · [Slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture4.pdf) · [Syllabus](https://cme295.stanford.edu/syllabus/)

The main question: ==how can a simple score, like "good answer" or "wrong answer", change billions of weights?== In [[Lecture 3 - LLM Training]] we saw what RLHF, GRPO and on-policy distillation do. Here we open them and look at how they work.

There is more maths than in the other lectures, but the story is simple. We start from the most basic method, and each new one fixes a problem of the previous one:

| Problem | Solution | Idea |
| ------- | -------- | ---- |
| We want better answers, but we only have a score | [[#3. Policy Gradients\|Policy gradients]] | Make the answers with a high reward more likely |
| A score alone says little: is 100 good or bad? | [[#Advantage: better than expected?\|Advantage]] | Compare it with what we expected |
| All the tokens get the same credit | [[#Advantage: better than expected?\|Value function]] | Estimate the final reward after each token |
| A big update can ruin a good model | [[#Clipping: small steps\|Clipping]] and [[#KL penalty: stay close to the start\|KL penalty]] | Don't move too far |
| The value function is expensive to train | [[#5. GRPO\|GRPO]] | Try many times, compare with the average |
| GRPO doesn't know which step was wrong | [[#6. On-Policy Distillation\|On-policy distillation]] | A teacher judges every token |

## 1. The Vocabulary

**Reinforcement learning (RL)** is learning by trial and error. An **agent** looks at the situation, does something, and receives a reward. Over time it learns to do what brings more reward, like a dog learning tricks with treats.

With an LLM, each word of this vocabulary has a simple meaning:

![[rl_loop_llm.png|520]]

| RL word | Symbol | With an LLM |
| ------- | ------ | ----------- |
| **Agent** | | The LLM |
| **State** | $s_t$ | The text so far: the prompt and the tokens already written |
| **Action** | $a_t$ | The next token |
| **Policy** | $\pi_\theta$ | The probabilities the LLM gives to the next token, with weights $\theta$ |
| **Trajectory** | $\tau$ | The prompt with the complete answer |
| **Reward** | $R$ | How good the answer is |

We can look at one token at a time, or take the whole prompt $x$ as the state and the whole answer $y$ as the action. The second is common, because ==the reward usually arrives only at the end, for the complete answer.==

> [!note] The same symbol can mean different things
> Papers do not agree on the notation, so when you read one check these three:
> - $r$ can be the **reward** or a **ratio** of probabilities. Here the ratio is $\rho$
> - $\pi_{\text{old}}$ can be the model **of the last batch** or the **starting** model. Here the starting one is $\pi_{\text{ref}}$
> - $\mathcal{L}$ can be a loss to **minimize** or an objective to **maximize**. Here the objective is $J$

> [!info] [Video 5:14](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=314s)

## 2. The Reward

There are two types of reward, both seen in the previous lecture:

| | Subjective | Verifiable |
| --- | --- | --- |
| Question | *Would people like this answer?* | *Is this answer correct?* |
| Who gives it | A [[Lecture 3 - LLM Training#RLHF, step 1: the reward model\|reward model]], trained on human preferences | A [[Lecture 3 - LLM Training#Verifiable rewards\|check]]: the known solution, or the tests of the code |
| Used for | Preference tuning | Reasoning, maths, code |
| Name | **RLHF** (*RL from Human Feedback*) | **RLVR** (*RL with Verifiable Rewards*) |

In both cases the reward is **frozen**: we never train it here. ==We change the LLM so that its answers get higher rewards.==

> [!info] [Video 9:21](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=561s)

## 3. Policy Gradients

With SFT we have the correct answer, so we know which token should be more likely. Now we only have the answer written by the model and its score. What do we do with it?

==**The idea**: let the model answer. If the reward is high, make that answer more likely. If it is low, make it less likely.==

As a formula, we want the highest **average reward** over the answers that the model writes:

$$
\max_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \right]
$$

$\mathbb{E}$ is the average, and $\tau \sim \pi_\theta$ means that the answers are written by the model itself. To improve the weights we need the gradient, and it has a surprisingly simple form:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \, \nabla_\theta \log \pi_\theta(\tau) \right]
$$

Read it in two pieces:

- $\nabla_\theta \log \pi_\theta(\tau)$ → **the direction**: how to change the weights to make this answer more likely
- $R(\tau)$ → **how much** to go in that direction. If the reward is negative, we go the opposite way

> [!note]- Where does the formula come from?
> Write the average as a sum (an integral) over all the possible answers. The reward doesn't depend on the weights, so the gradient only acts on the probability:
>
> $$
> \nabla_\theta J = \int R(\tau) \, \nabla_\theta \pi_\theta(\tau) \, d\tau
> $$
>
> This is no longer an average over the answers of the model, because the probability itself is gone. We bring it back with a property of the logarithm, $\nabla \log f = \frac{\nabla f}{f}$, that is $\nabla f = f \, \nabla \log f$:
>
> $$
> \nabla_\theta J = \int \pi_\theta(\tau) \, R(\tau) \, \nabla_\theta \log \pi_\theta(\tau) \, d\tau
> $$
>
> Now it is an average again, so we can estimate it by letting the model write some answers.

> [!info] [Video 15:00](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=900s)

### REINFORCE

This is the oldest and simplest algorithm that uses the formula:

1. **Sample** → give a prompt to the model, and let it write an answer
2. **Evaluate** → compute the reward $R$ of the complete answer
3. **Compute the gradient** → $g = R \, \nabla_\theta \log \pi_\theta(y \mid x)$
4. **Update** → $\theta \leftarrow \theta + \alpha g$, where $\alpha$ is the learning rate

There is a **plus** in step 4: we want to go up, towards more reward, and not down as with a loss. In PyTorch the optimizers always go down, so we put a minus in front:

```python
# logits: one row for each token of the answer
log_probs = F.log_softmax(logits, dim=-1)
# Keep only the tokens that were written
log_probs = log_probs.gather(-1, answer[:, None])

loss = -reward * log_probs.sum()
```

With a reward of 1 this is the same loss as SFT, before the average. ==The difference is that the text was written by the model, and the reward decides how much it counts.==

**The slow part is step 1.** To write an answer the model needs one step for each token, while to compute the probabilities of an answer that already exists a single pass is enough, as in training. We come back to this in [[#Reusing the same answers|section 4]].

> [!info] [Simple Statistical Gradient-Following Algorithms](https://link.springer.com/article/10.1007/BF00992696) (REINFORCE), Williams, 1992 · [Video 23:55](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1435s)

### Three problems

**1. The gradients are noisy.** Suppose a good answer gets 101 and a bad one gets 100. Both numbers are high, so REINFORCE pushes **both** answers up strongly, and the small difference between them, which is what matters, is lost in the noise.

The solution is a **baseline**, for example the average, to compare them with:

![[reward_baseline.png|480]]

Take a model that can only give these two answers, each with probability 0.5. The table shows how much one update moves the weight that decides between them (positive = towards the good answer):

| | It writes the good answer | It writes the bad answer |
| --- | --- | --- |
| **Without baseline** | +50.5 | −50 |
| **With baseline** (100.5) | +0.25 | +0.25 |

Without a baseline, the model jumps back and forth depending on which answer comes out. ==With a baseline, every update goes in the right direction.==

**2. All the tokens get the same credit.** The answer below is correct, so all its tokens become more likely, including the wrong reasoning:

![[right_answer_wrong_steps.png|560]]

**3. Nothing limits the size of the updates.** The starting model is already good: it went through pretraining and SFT. If we move too far, it can forget what it knows, or learn to trick the reward (**reward hacking**).

> [!info] [Video 33:15](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1995s)

## 4. PPO

**PPO** (*Proximal Policy Optimization*) is the classic algorithm behind RLHF. It has two parts, one for each group of problems:

| Method | What it maximizes |
| ------ | ----------------- |
| **REINFORCE** | The reward |
| **PPO** | The **advantage**, without **moving too far** from before |

*Proximal* means close, and it refers to the second part.

> [!info] [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), Schulman et al., 2017 · [Video 40:35](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2435s)

### Advantage: better than expected?

- **Reward** → *how good is this?*
- **Advantage** → *how good is this, **compared with what we expected**?*

To know what to expect, PPO trains a second model, the **value function**. ==After each token, it estimates the final reward we will get on average if the model continues from there.==

![[value_per_token.png|620]]

It is like the chance of winning shown during a football match: it changes after every action, even if the result comes only at the end. The **advantage of a token** is how much it moved the estimate:

$$
A_t = V(\text{text with the token}) - V(\text{text before the token})
$$

With the made-up numbers of the figure:

| Token | Estimate before | Estimate after | Advantage |
| ----- | --------------- | -------------- | --------- |
| `the` | 0.60 | 0.70 | +0.10 |
| `box` | 0.70 | 0.95 | **+0.25** → the token that decides the answer |
| `.` | 0.95 | 1.00 | +0.05 |

This solves two problems at once: ==we have a baseline, and each token gets its own credit.==

**How is the value function trained?** Together with the LLM. It often shares part of the network, with a last layer that returns a number, and it learns to predict the reward that the complete answer really got. It must be updated all the time, because what we can expect changes while the LLM improves.

> [!note] In practice it is a bit more complex
> A token can also help the ones that come much later. PPO uses a method called **GAE** (*Generalized Advantage Estimation*), which also looks at the estimates of the next tokens.

> [!info] [GAE](https://arxiv.org/abs/1506.02438), Schulman et al., 2015 · [Video 41:40](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2500s)

### Reusing the same answers

Writing answers is slow, so PPO writes a batch once and uses it for **several updates**. But after the first update the model has changed, and those answers come from an older version of it, $\pi_{\text{old}}$.

We correct this with the **ratio** between the probability of the token now and when it was written:

$$
\rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)} \qquad J(\theta) = \mathbb{E}_t \left[ \rho_t \, A_t \right]
$$

For example, a token had probability 0.10 when it was written, and now it has 0.20. The ratio is 2: the current model would write it twice as often, so it counts double. This correction is called **importance sampling**.

> [!info] [Video 51:20](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3080s)

### Clipping: small steps

The ratio also tells us **how much the model has changed**: 1 means not at all. If a token is good, the formula above always asks for more: a ratio of 2, then 3, then 10. PPO stops it when the ratio leaves a small range around 1, for example from 0.8 to 1.2 ($\epsilon = 0.2$):

$$
J(\theta) = \mathbb{E}_t \left[ \min \left( \rho_t A_t, \; \text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon) \, A_t \right) \right]
$$

The formula looks scary, but the picture is simple. The red point is where we start, and where the line is **flat** there is nothing more to gain:

![[ppo_clipping.png|600]]

- **Good token** ($A > 0$) → we climb by making it more likely, but only up to $1 + \epsilon$
- **Bad token** ($A < 0$) → we climb by making it less likely, but only down to $1 - \epsilon$

==Each token can push the model a little, then it has to stop.== If the model went in the wrong direction, instead, the line is not flat and it can always come back.

```python
ratio = torch.exp(log_probs - old_log_probs)
clipped = ratio.clamp(1 - eps, 1 + eps)

# Minus: the optimizer minimizes
loss = -torch.min(ratio * A, clipped * A).mean()
```

> [!info] [Video 53:20](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3200s)

### KL penalty: stay close to the start

Clipping limits each batch, but many small steps can still take us far away. So we also compare with the model we started from, the SFT one, $\pi_{\text{ref}}$.

The **KL divergence** measures how different two distributions are. ==It is 0 when they are identical, and grows as they move apart.==

$$
\text{KL}(P \parallel Q) = \sum_i p_i \log \frac{p_i}{q_i}
$$

We subtract it from the objective, so that moving away has a price:

$$
J(\theta) = \mathbb{E}_t \left[ \rho_t A_t - \beta \, \text{KL}(\pi_\theta \parallel \pi_{\text{ref}}) \right]
$$

$\beta$ sets the price: the higher it is, the closer we stay to the starting model. It is the same $\beta$ that appears in the loss of [[Lecture 3 - LLM Training#DPO: skipping the reward model|DPO]].

**Don't confuse the three models**, they are the same network at different moments:

| | What it is | When it changes |
| --- | --- | --- |
| $\pi_\theta$ | The model we are training | At every update |
| $\pi_{\text{old}}$ | The one that wrote the current batch, used for **clipping** | At every new batch |
| $\pi_{\text{ref}}$ | The starting one, used for the **KL penalty** | Never |

Clipping and KL penalty are often used together, but every method combines them in its own way.

> [!info] [Video 57:50](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3470s)

### The limitation of PPO

PPO solves the three problems, but ==the value function is another large model to train at the same time==. It takes memory and compute, and it has to stay in sync with the LLM. Can we do without it?

## 5. GRPO

**GRPO** (*Group Relative Policy Optimization*) finds a simpler baseline. ==The model answers the same prompt several times, and each answer is compared with the average of the group.== No value function is needed.

$$
A_i = \frac{R_i - \text{mean}(R_1, \dots, R_G)}{\text{std}(R_1, \dots, R_G)}
$$

$G$ is the number of answers. The numerator says how much better than the average an answer is, and dividing by the standard deviation keeps all the groups on a similar scale. With four answers and a reward of 1 if correct:

| Rewards of the group | Mean | Std | Advantage if correct | Advantage if wrong |
| -------------------- | ---- | --- | -------------------- | ------------------ |
| 1, 0, 1, 0 | 0.50 | 0.50 | +1.00 | −1.00 |
| 1, 0, 0, 0 | 0.25 | 0.43 | **+1.73** → rare, so it counts more | −0.58 |
| 1, 1, 1, 1 | 1.00 | 0 | 0 → nothing to learn | |

The rest is like PPO: the ratio, the clipping and the KL penalty.

> [!info] [DeepSeekMath](https://arxiv.org/abs/2402.03300), Shao et al., 2024 · [Video 67:30](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4050s)

### PPO and GRPO side by side

Here $q$ is the prompt and $o$ an answer. In yellow the models that we train, in blue the frozen ones:

![[ppo_vs_grpo.png|650]]

| | PPO | GRPO |
| --- | --- | --- |
| Answers for each prompt | One | A group |
| What we expect | Estimated by the value function | The average of the group |
| Advantage | One for each token | One for the whole answer |
| Trained models | LLM **and value function** | Only the LLM |
| Frozen models | Starting model, reward model | Starting model, and a reward model only if we can't check the answer |
| Typical use | Preference tuning (RLHF) | Reasoning (RLVR) |

> [!info] [Video 71:40](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4300s)

### Why do the answers get longer?

While DeepSeek-R1-Zero was trained with GRPO, its answers became longer and longer. At first this helps, because more reasoning gives better results. But look at the last part: the accuracy on the left almost stops growing, and the length on the right doesn't.

![[grpo_length_plateau.png|650]]

One reason is hidden in the formula. GRPO divides by the length of the answer, so ==each token of a short answer counts a lot, and each token of a long answer counts very little.==

![[grpo_length_bias.png|420]]

Look at the second row, the wrong answers. With an advantage of −1:

| Wrong answer | Push on each token |
| ------------ | ------------------ |
| 100 tokens | −1/100 = −0.01 |
| 1,000 tokens | −1/1,000 = −0.001, **10 times weaker** |

So if the model is going to be wrong, it is better to be wrong with a **long** answer. This is not what we want to teach.

**The solution** is to give every token the same weight, whatever the length of its answer. Two methods do it in slightly different ways: **DAPO** divides by the total number of tokens of the group, **Dr. GRPO** removes the division. Here is Dr. GRPO (red) compared with GRPO (gray):

![[dr_grpo_length.png|560]]

The length of the correct answers stays similar, but the wrong ones stop growing.

> [!note] Two other small fixes
> - **The standard deviation** → it is small when a question is very easy or very hard, and dividing by it makes these questions count more. Dr. GRPO removes it
> - **Rare tokens** → with $\epsilon = 0.2$, a token with probability 0.001 can only reach 0.0012 before the clipping stops it, so new ideas hardly emerge. DAPO allows a larger step up than down

> [!info] [DeepSeek-R1](https://arxiv.org/abs/2501.12948), DeepSeek-AI, 2025 · [DAPO](https://arxiv.org/abs/2503.14476), Yu et al., 2025 · [Dr. GRPO](https://arxiv.org/abs/2503.20783), Liu et al., 2025 · [Video 78:30](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4710s)

### The limitation of GRPO

Without the value function, we lose the credit of each token. Let's ask four times: *"Teddy is in a sealed box. The box moves to the kitchen. Where is Teddy?"*

| | Step 1 | Step 2 | Answer | Reward |
| --- | --- | --- | --- | --- |
| 1 | Teddy stays in the box ✓ | The box moves to the kitchen ✓ | Kitchen | 1 |
| 2 | Teddy climbs out of the box ✗ | Teddy walks to the kitchen ✗ | Kitchen | 1 |
| 3 | Teddy stays in the box ✓ | The box stays in the room ✗ | Room | 0 |
| 4 | Teddy climbs out of the box ✗ | Teddy stays in the room ✗ | Room | 0 |

Answer 2 is rewarded even if its reasoning is wrong, and the correct first step of answer 3 is punished. Over many groups the good steps win **on average**, but learning this way is slow and noisy.

**Can we give a reward to each step?** Yes, it is called **process supervision**, but somebody has to label every step, and we need to train a special reward model. It is the kind of complexity we wanted to avoid.

> [!info] [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (process supervision), Lightman et al., 2023 · [Video 85:20](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5120s)

## 6. On-Policy Distillation

What we would like to have:

| We want | How |
| ------- | --- |
| To learn from the model's own answers | The **student** writes the answer |
| Feedback on every token | Compare its predictions, token by token |
| No other model to train | Use a **teacher** that already exists |

==**On-policy distillation (OPD)**: the student writes, and at each token we compare its probabilities with those of the teacher.== The teacher reads the finished answer in a single pass, so this is cheap.

Here are the same four answers. The highlighted tokens are the ones that surprise the teacher:

| | Step 1 | Step 2 | Answer |
| --- | --- | --- | --- |
| 1 | Teddy stays in the box | The box moves to the kitchen | Kitchen |
| 2 | Teddy ==climbs== out of the box | Teddy walks to the kitchen | Kitchen |
| 3 | Teddy stays in the box | The box ==stays== in the room | Room |
| 4 | Teddy ==climbs== out of the box | Teddy ==stays== in the room | Room |

**Why is `walks` not highlighted in answer 2?** Because the teacher reads what comes before. In a story where Teddy climbs out of boxes, walking to the kitchen makes sense. ==The penalty falls on the exact point where things start to go wrong.==

> [!info] [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649), Agarwal et al., 2023 · [Video 93:50](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5630s)

### Reverse KL

We compare student $S$ and teacher $T$ with the [[#KL penalty: stay close to the start|KL divergence]], but it is **not symmetric**: the order matters. A way to read $\text{KL}(P \parallel Q)$ is *"in a world that follows $P$, how bad is it to use $Q$ instead?"*

In classic distillation the world is the teacher's. Here the student writes the text, so the world is the student's. This is the **reverse KL**:

$$
\text{KL}(S \parallel T) = \sum_i s_i \log \frac{s_i}{t_i}
$$

What changes? Let's take the token after `Teddy`, with made-up probabilities. For the teacher there are two good options:

| | `stays` | `remains` | `climbs` | Reverse KL | Classic KL |
| --- | --- | --- | --- | --- | --- |
| **Teacher** | 0.50 | 0.49 | 0.01 | | |
| **Student A**, only knows one good option | 0.98 | 0.01 | 0.01 | **0.62** | 1.57 |
| **Student B**, likes a bad option | 0.25 | 0.25 | 0.50 | **1.61** | 0.64 |

- **The reverse KL forgives A** → its answers are always good, it doesn't matter if it ignores `remains`
- **The reverse KL punishes B** → half of the time it writes something the teacher would almost never write

==It is better to do one thing well than to try everything.== This behavior is called **mode seeking**, and it suits a small student that cannot learn everything the teacher knows.

```python
log_s = F.log_softmax(student_logits, dim=-1)
log_t = F.log_softmax(teacher_logits, dim=-1)

# Sum over the vocabulary, average over the tokens
loss = (log_s.exp() * (log_s - log_t)).sum(-1).mean()
```

> [!info] [Video 90:25](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5425s)

### Strengths and limits

**Strengths**

- **It learns fast** → every token gives information, not just the final result
- **There is no reward to trick** → copying the teacher perfectly is exactly what we want

In this experiment on maths problems, the green line is on-policy distillation, and the dashed one is an estimate of what we would get with more SFT:

![[opd_compute.png|600]]

In the first chart, distillation takes the model from 60% to 70%. According to the authors, SFT would need about 9 times more compute to get there. With LoRA, where few weights are trained, the gap is even larger.

**Limits, and how to get around them**

| Limit | Solution | How |
| ----- | -------- | --- |
| We need a teacher | **Self-distillation** | The model is its own teacher, but with the solution in the prompt |
| The student can't become better than the teacher | **Many teachers** | One expert for each subject |

**Self-distillation** looks like magic, but it is simple. We give the teacher a hint that the student doesn't have:

```text
Teddy is in a sealed box. The box moves to the kitchen.
Where is Teddy?

Hint: Teddy remains in the box the whole time, so he
ends up in the kitchen.
Now solve it yourself:
```

It is the same model, but knowing the solution it can recognize the wrong steps.

**With many teachers**, each expert is trained on a single subject with RL, then one student learns from all of them:

![[multi_teacher_opd.png|600]]

Why not train one model on everything with RL? Because while it learns a new subject it can forget the previous one, as we saw with [[Lecture 3 - LLM Training#8. A Real Example: GLM-5|GLM-5]].

> [!info] [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), Thinking Machines, 2025 · [Self-distillation](https://arxiv.org/abs/2601.18734), Zhao et al., 2026 · [Multi-teacher](https://arxiv.org/abs/2606.30406), Ma et al., 2026 · [Video 96:40](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5800s)

## 7. All the Methods Together

| | REINFORCE | PPO | GRPO | On-policy distillation |
| --- | --- | --- | --- | --- |
| **The signal** | Reward | Advantage, from the value function | Advantage, from the group | Probabilities of the teacher |
| **Less noise** | No ✗ | Yes ✓ | Yes ✓ | Yes ✓ |
| **Credit for each token** | No ✗ | Yes ✓ | No ✗ | Yes ✓ |
| **Limits the updates** | No ✗ | Clipping, KL | Clipping, KL | Not needed: the teacher is the target |
| **Trains only the LLM** | Yes ✓ | No ✗ | Yes ✓ | Yes ✓ |
| **Needs** | A reward | A reward | A reward | A teacher |

**Which one to use?**

- **Human preferences** → PPO, or [[Lecture 3 - LLM Training#DPO: skipping the reward model|DPO]] if we want something simpler
- **Maths and code** → GRPO and its variants, because we can check the answers
- **A stronger model already exists** → on-policy distillation. This is common for the small version of a model: the large one is trained with RL, and then teaches the small one

## 8. Key Takeaways

- In RL the LLM is the **policy**, the next token is the **action**, and the **reward** judges the complete answer
- **Policy gradients**: make an answer more likely in proportion to its reward
- **REINFORCE** does only this, and has three problems: noisy gradients, the same credit for all the tokens, no limit on the updates
- The **advantage** asks how much better than expected something is, and not how good it is
- **PPO** estimates what to expect with a **value function**, token by token, but it has to be trained too
- **Clipping** limits each step, the **KL penalty** limits the total distance from the starting model
- **GRPO** replaces the value function with the average of a group of answers. It is simpler, but the whole answer gets the same credit
- In GRPO, dividing by the length makes long wrong answers convenient. DAPO and Dr. GRPO fix it
- **On-policy distillation** gives feedback on every token, using the **reverse KL** with a teacher
