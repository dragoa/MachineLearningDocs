Based on **Stanford CME 295: Transformers & Large Language Models**, which is also the source of the figures: [Video](https://www.youtube.com/watch?v=3Vaj0Oka_t4) · [Slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture4.pdf) · [Syllabus](https://cme295.stanford.edu/syllabus/)

The main question: ==how can a simple score, like "good answer" or "wrong answer", change billions of weights?== In [[Lecture 3 - LLM Training]] we saw what RLHF, GRPO and on-policy distillation do. Here we open them and look at how they work.

> [!warning] Important note on conventions
> This field is full of different notations, and they change from one paper to another. The same symbol can mean two things:
>
> | Symbol | Could be... | ...or | In this note |
> | --- | --- | --- | --- |
> | $r$ | The **reward** | A **ratio** of probabilities | The reward is $r_t$ (one token) or $R$ (whole answer), the ratio is $\rho = \pi_\theta / \pi_{\text{old}}$ |
> | $\pi_{\text{old}}$ | The policy from the **last batch** | The **reference** policy, the starting model | Last batch is $\pi_{\text{old}}$, reference is $\pi_{\text{ref}}$ |
> | $\mathcal{L}$ | A **loss**, to minimize | An **objective**, to maximize | The objective is $J$ |
>
> So far we always **minimized** a loss. Here, most of the time, we want to **maximize** a quantity. ==When you read a formula, first check which of the two it is.==
>
> [Video 5:14](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=314s)

| Problem | Solution | Idea |
| ------- | -------- | ---- |
| We want better answers, but we only have a score | [[#3. Policy Gradients\|Policy gradients]] | Make the answers with a high reward more likely |
| A score alone says little: is 100 good or bad? | [[#Advantage: better than expected?\|Advantage]] | Compare it with what we expected |
| All the tokens get the same credit | [[#Advantage: better than expected?\|Value function]] | Estimate the final reward after each token |
| A big update can ruin a good model | [[#Clipping: small steps\|Clipping]] and [[#KL penalty: stay close to the start\|KL penalty]] | Don't move too far |
| The value function is expensive to train | [[#5. GRPO\|GRPO]] | Try many times, compare with the average |
| GRPO doesn't know which step was wrong | [[#6. On-Policy Distillation\|On-policy distillation]] | A teacher judges every token |

## 1. RL Formulation

In **reinforcement learning (RL)**, an **agent** interacts with an **environment**:

1. The environment is in a given **state** $s_t$
2. The agent decides which **action** $a_t$ to take, to move to another state. It decides with its **policy** $\pi_\theta(a_t \mid s_t)$
3. After the action, it receives a **reward** $r_t$

==**Goal**: maximize the sum of the rewards that the agent collects.==

The LLM is the agent. It takes the input so far and has to decide which token comes next. To decide, it uses the probabilities that it gives as output: ==that probability distribution is the policy.==

![[rl_loop_llm.png|520]]

It is hard to define a reward for every single token. So we often work at the **response level** (or **completion level**), where the whole answer is one action:

| RL word | Token level | Response level |
| ------- | ----------- | -------------- |
| **Agent** | The LLM | The LLM |
| **Environment** | The tokens | The tokens |
| **State** | The input so far, $s_t$ | The prompt, $x$ |
| **Action** | The next token, $a_t$ | The response, $y$ |
| **Policy** | Probability of the next token, $\pi_\theta(a_t \mid s_t)$ | Probability of the response given the prompt, $\pi_\theta(y \mid x)$ |
| **Reward** | One for each token, $r_t$ | One for the whole response, $R$ |

The prompt together with its complete response is called a **trajectory**, $\tau$. We will use it in the formulas below.

> [!info] [Video 6:50](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=410s) · [For LLMs 7:39](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=459s)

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

==**Goal**: change the weights of the model to have more generations with higher rewards.==

In maths, we look for the weights $\theta$ that maximize the **expected reward**:

$$
\max_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \right]
$$

| Symbol | Meaning |
| ------ | ------- |
| $J(\theta)$ | The objective function, to maximize |
| $\tau$ | A trajectory: the prompt with its response |
| $\tau \sim \pi_\theta$ | The trajectory is **sampled from** the policy: our model generates it |
| $R(\tau)$ | The reward of the trajectory |
| $\mathbb{E}$ | The expected value, that is the average |

To update the weights we need the gradient. ==So the question is: how do we get the gradient of J?==

> [!note] Refresher: the gradient
> It gives the **direction** and the **magnitude** of the steepest increase.
> - **One dimension** → it is the derivative. If it is positive, the function increases when $x$ increases. If it is negative, the function increases when $x$ decreases
> - **$n$ dimensions** → it is the list of the partial derivatives, one for each dimension of $x$

### Deriving the gradient

**1. Write the expected value as an integral.** Each reward is multiplied by the probability of its trajectory:
$$
J(\theta) = \int R(\tau) \, \pi_\theta(\tau) \, d\tau
$$

**2. Move the gradient inside.** What depends on $\theta$ here?
$$
\nabla_\theta J(\theta) = \int R(\tau) \, \nabla_\theta \pi_\theta(\tau) \, d\tau
$$

**3. Use the log trick.** The gradient of the log of a function is the gradient of the function, divided by the function:

$$
\nabla_\theta \log f(\theta) = \frac{\nabla_\theta f(\theta)}{f(\theta)}
\quad \Rightarrow \quad
\nabla_\theta f(\theta) = f(\theta) \, \nabla_\theta \log f(\theta)
$$

**4. Put it back in the integral:**

$$
\nabla_\theta J(\theta) = \int R(\tau) \, \nabla_\theta \log \pi_\theta(\tau) \, \pi_\theta(\tau) \, d\tau
$$

**5. Read it as an expected value again.** There is something multiplied by the probability $\pi_\theta(\tau)$, as in step 1:

$$
\boxed{\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \, \nabla_\theta \log \pi_\theta(\tau) \right]}
$$

This is why we need the trick: ==an expected value can be estimated by generating some responses and taking the average.==

**What the formula says:**

- **Positive reward** → increase the probability of that generation
- **Negative reward** → decrease the probability of that generation

> [!note] With an LLM
> We start from a set of prompts $\mathcal{D}$, and the model generates the responses. So the average is over the prompts $x$, and then over the responses $y$ to each prompt:
>
> $$
> \mathbb{E}_{\tau \sim \pi_\theta} [\, \cdot \,] \quad \rightarrow \quad \mathbb{E}_{x \sim \mathcal{D}} \left[ \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} [\, \cdot \,] \right]
> $$

> [!info] [Video 15:00](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=900s) · [Derivation 17:00](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1020s) · [Intuition 21:25](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1285s)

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

**The slow part is step 1.** To write an answer the model needs one step for each token, while to compute the probabilities of an answer that already exists a single pass is enough, as in training. In [[#Reusing the same answers|section 4]] we use this to generate the answers only once.

> [!info] [Simple Statistical Gradient-Following Algorithms](https://link.springer.com/article/10.1007/BF00992696) (REINFORCE), Williams, 1992 · [Video 23:55](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1435s)

### Three problems

**1. The gradients are noisy.** Suppose a good answer gets 101 and a bad one gets 100. Both numbers are high, so REINFORCE pushes **both** answers up strongly, and the small difference between them, which is what matters, is lost in the noise.

The solution is a **baseline**: the reward we expect **on average**, over many answers to the same prompt. Here it is 100.5, so the good answer gets +0.5 and the bad one −0.5:

![[reward_baseline.png|480]]

With the baseline $b$, the gradient of REINFORCE changes: we use $R - b$ instead of $R$.

$$
g = R \, \nabla_\theta \log \pi_\theta(y) \quad \rightarrow \quad g = (R - b) \, \nabla_\theta \log \pi_\theta(y)
$$

**Example.** The model gives each answer with probability 0.5. The gradient of the log is $+0.5$ for the good answer and $-0.5$ for the bad one, so $g$ is:

| | Good answer | Bad answer | Average |
| --- | --- | --- | --- |
| **Without baseline** | $101 \times 0.5 = +50.5$ | $100 \times (-0.5) = -50$ | $+0.25$ |
| **With baseline** | $0.5 \times 0.5 = +0.25$ | $-0.5 \times (-0.5) = +0.25$ | $+0.25$ |

Positive means towards the good answer. The average is the same, but without a baseline each step is a big jump back or forth (**high variance**).

==The baseline doesn't change where we go on average, it reduces the noise on the way.==

**2. All the tokens get the same credit.** The answer below is correct, so all its tokens become more likely, including the wrong reasoning:

![[right_answer_wrong_steps.png|560]]

What is missing is a **token-level credit assignment**: a way to say which tokens were good and which were not. The reward only judges the complete answer.

**3. Nothing limits the size of the updates.** The starting model is already good: it went through pretraining and SFT. If we move too far, it can forget what it knows, or learn to trick the reward (**reward hacking**).

> [!info] [Video 33:15](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1995s)

## 4. PPO

**PPO** (*Proximal Policy Optimization*) is the classic algorithm behind RLHF. It has two differences from REINFORCE:

1. It maximizes the **advantages**, not the rewards
2. It tries to **not deviate too much** from the policy we had before. This is the "Proximal" in the name

> [!info] [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), Schulman et al., 2017 · [Video 40:35](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2435s)

### Advantage: better than expected?

- **Reward** → *how good is this?*
- **Advantage** → ***compared to what we would expect**, how good is this?*

To know what to expect, we ask a question after each token: ==if the model continues from here, what final reward will it get on average?==

![[value_per_token.png|620]]

After `the` we expect 0.70. Then comes `box`, the correct answer, and we expect 0.95. So the contribution of `box` is:

$$
A(\text{box}) = 0.95 - 0.70 = +0.25
$$

The function that gives these numbers is the **value function** (at the token level). It takes the prompt $x$ and the partial response $y_{<t}$, and returns the expected future reward:
$$
V^\pi(x, y_{<t}) = \mathbb{E}_\pi \left[ R_{\text{future}} \mid x, y_{<t} \right]
$$

The **advantage** of a token is the value with the token, minus the value without it:

$$
A_t = V^\pi(x, y_{\leq t}) - V^\pi(x, y_{<t})
$$

This solves two problems at once: ==the value function is our baseline, and each token gets its own credit.==

**How is the value function trained?**

- **Label** → the reward of the complete response (completion-level). Given the prompt and a **partial** completion, the model tries to predict it, so we get one value for each token
- **Architecture** → it can share its backbone with the policy, with a **regression head** that returns a number

**Reward model vs value model.** Both are trained, but not at the same time:

- **Reward model** → trained **before**, then **frozen**. It judges a complete response, and this doesn't depend on which policy wrote it
- **Value model** → trained **together with the policy**. It tells us, at a given token, what reward to expect if the **current policy** continues from there

==When the policy changes, what we can expect from it changes too, so the value model has to follow it.==

> [!note] It is actually more complicated than that
> A token can also help the tokens that come much later, so part of their credit belongs to it. **GAE** (*Generalized Advantage Estimation*) also looks at the future values and links them back to the token.

> [!info] [GAE](https://arxiv.org/abs/1506.02438), Schulman et al., 2015 · [Video 41:40](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2500s) · [Reward vs value model 49:50](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=2990s)

### Reusing the same answers

In REINFORCE the trajectories are sampled from the current model $\pi_\theta$. After each update the model changes, so we have to regenerate completions (new answers) every time, and this is expensive.

==**The idea**: generate the answers once with a fixed policy, and use them for several updates.==

We call this fixed policy $\pi_{\text{old}}$. How do we go from sampling with $\pi_\theta$ to sampling with $\pi_{\text{old}}$?

**1. Start from the expected reward**, written as an integral:

$$
\mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \right] = \int R(\tau) \, \pi_\theta(\tau) \, d\tau
$$

**2. Multiply and divide by the fixed policy.** The value doesn't change:

$$
= \int R(\tau) \, \frac{\pi_\theta(\tau)}{\pi_{\text{old}}(\tau)} \, \pi_{\text{old}}(\tau) \, d\tau
$$

**3. Read it as an expected value again.** Now the probability that multiplies everything is $\pi_{\text{old}}(\tau)$, so the trajectories are sampled from the fixed policy:

$$
\boxed{\mathbb{E}_{\tau \sim \pi_\theta} \left[ R(\tau) \right] = \mathbb{E}_{\tau \sim \pi_{\text{old}}} \left[ R(\tau) \, \frac{\pi_\theta(\tau)}{\pi_{\text{old}}(\tau)} \right]}
$$

==The answers come from the old policy, and we **reweight** their rewards to make the result valid for the current one. The weight is called **importance sampling ratio**:==

$$
\rho = \frac{\pi_\theta}{\pi_{\text{old}}}
$$

For example, a token had probability 0.10 when it was generated, and now it has 0.20. The ratio is 2: the current model would generate it twice as often, so it counts double.

#### Generation vs evaluation

At every update we still need $\pi_\theta(\tau)$, the probability that the current model gives to the answer. So what is the benefit? The answer is already written, so we only **evaluate** it. ==Evaluating an answer is much cheaper than generating it:==

![[generation_vs_evaluation.png|620]]

- **Generation** → we don't know the answer yet. Each token that comes out goes back in as input to get the next one, so the steps can't be done in parallel
- **Evaluation** → we already know the full answer, so all its tokens go in together. Thanks to the masked self-attention, each token only looks at itself and the ones before, and we get all the probabilities in one pass

With an answer of 1,000 tokens, generation needs 1,000 passes one after the other, evaluation only one.

#### In PPO

PPO maximizes the advantage instead of the reward, so $\mathbb{E}_t[R_t]$ becomes $\mathbb{E}_t[A_t]$. But it also reuses the same batch for several updates: we generate the batch with $\pi_\theta$, and after the first update that policy is not the current one anymore, it has become $\pi_{\text{old}}$. So we need the ratio:

$$
J(\theta) = \mathbb{E}_t \left[ \rho_t \, A_t \right] \qquad \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
$$

#### Several updates on the same answer

The tokens we give to the model are always the same, but **the weights change after each update**, so the probabilities change too. For example, the model wrote `In the box`, and `box` has a positive advantage (made-up numbers):

| | $\pi_{\text{old}}$(`box`), saved | $\pi_\theta$(`box`), now | Ratio |
| --- | --- | --- | --- |
| **Update 1** | 0.40 | 0.40 | 1.00 |
| **Update 2** | 0.40 | 0.44 | 1.10 |
| **Update 3** | 0.40 | 0.48 | 1.20 |

- **During the updates** → the model doesn't write anything. It only says how likely that same answer is now
- **At the next batch** → the model generates again with the new probabilities, so now it writes `box` more often. If the average reward grows batch after batch, the training is working

==In SFT we show the model the right answer. Here it writes its own answers, and we make the good ones more likely.==

> [!info] [Derivation 26:30](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1590s) · [Generation vs evaluation 30:00](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=1800s) · [In PPO 51:20](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3080s)

### Clipping: small steps

==**First idea**: clip the ratio between the new and the old policy, to prevent large updates.==

A ratio of 1 means that the two policies say the same thing. Take a token with a positive advantage. To maximize $\rho_t A_t$ we increase its probability, so the ratio grows. The problem is that **the gradient is never zero**: the objective always asks for more, and the policy moves further and further from the old one.

To break this incentive, we make the function **flat** when the ratio is too far from 1:

![[ppo_clipping.png|600]]

- **$A > 0$** → we increase the probability of the token. Above $1 + \epsilon$ the gradient is 0, so there is no reason to go further
- **$A < 0$** → we decrease the probability of the token. Below $1 - \epsilon$ the gradient is 0, so there is no reason to go further

This is what the formula does. For example, with $\epsilon = 0.2$ the clipped ratio stays between 0.8 and 1.2:

$$
J(\theta) = \mathbb{E}_t \left[ \min \left( \rho_t A_t, \; \text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon) \, A_t \right) \right]
$$

```python
ratio = torch.exp(log_probs - old_log_probs)
clipped = ratio.clamp(1 - eps, 1 + eps)

# Minus: the optimizer minimizes
loss = -torch.min(ratio * A, clipped * A).mean()
```

> [!warning] If you read the PPO paper
> This formula is called $L^{CLIP}$, but it is **not a loss**: it is an objective, to maximize. And $r_t$ is the **ratio**, not the reward.

> [!info] [Video 53:20](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3200s)

### KL penalty: stay close to the start

==**Second idea**: add a penalty when the policy is too different from the reference one.==

The reference policy $\pi_{\text{ref}}$ is the base model we started from, the SFT one. To measure how different two distributions are, we use the **KL divergence** (*Kullback-Leibler*, from the names of its two authors). It is 0 when they are identical, and grows when they are different:

$$
\text{KL}(P \parallel Q) = \sum_i p_i \log \frac{p_i}{q_i}
$$

We subtract it from the objective:

$$
J(\theta) = \mathbb{E}_t \left[ \rho_t A_t - \beta \, \text{KL} \left( \pi_\theta(\cdot \mid s_t) \parallel \pi_{\text{ref}}(\cdot \mid s_t) \right) \right]
$$

**The higher $\beta$ is, the closer we stay to the reference policy.** It is the same $\beta$ of the loss of [[Lecture 3 - LLM Training#DPO: skipping the reward model|DPO]]. There, with a high $\beta$, even a small deviation from the reference already gives a low loss, so there is little incentive to go further.

> [!info] [KL divergence 57:50](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3470s) · [Connection with DPO 60:00](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3600s)

### The three policies

| Policy | What it is | When it changes |
| --- | --- | --- |
| $\pi_\theta$ | The current policy, the one we are updating | At every update |
| $\pi_{\text{old}}$ | The one that generated the batch, used for **clipping** | At every new batch |
| $\pi_{\text{ref}}$ | The base model, used for the **KL penalty** | Never |

The full story:

1. Start with $\pi_{\text{ref}}$ and generate a batch. The policy that generated it is $\pi_{\text{old}}$
2. Do several updates of $\pi_\theta$ on that batch
3. Generate a new batch with the updated policy, which becomes the new $\pi_{\text{old}}$ and repeat

$\pi_{\text{ref}}$ stays fixed the whole time. ==Clipping and KL penalty are often used together: the first limits how much we move **from one batch to the next**, the second how much we move **in total**.== Some methods use only one of them.

> [!info] [Video 59:10](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=3550s)

### PPO, step by step

This is the whole method in one picture. $q$ is the prompt and $o$ the response. In yellow the models that we train, in blue the frozen ones:

![[ppo_overview.png|620]]

1. **Generate** → the policy model takes the prompt and writes one response
2. **Reward** → the reward model says how good the response is. The KL penalty with the reference model is added here, and the result is $r$
3. **Value** → in parallel, the value model estimates the expected final reward at each token, $v$
4. **Advantage** → $r$ and $v$ are combined to get the advantage $A$, with GAE (Generalized Advantage Estimation)
5. **Update** → the advantage is used to update the policy. The value model is updated at the same time, with its own loss, to predict the reward better

**The update of the policy** is the one of REINFORCE, with the advantage $A_t$ instead of the reward $R$, and the ratio $\rho_t$ because the answer was written by $\pi_{\text{old}}$:

$$
g = \mathbb{E}_t \left[ \rho_t \, A_t \, \nabla_\theta \log \pi_\theta(a_t \mid s_t) \right] \qquad \theta \leftarrow \theta + \alpha \, g
$$
with
$$
\rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
$$

A positive advantage makes the token more likely, a negative one less likely.

> [!note] Where do the KL penalty and the clipping go?
> **KL penalty** → there are many variations, and it can go in two places:
> - **In the reward**, before computing $A_t$, as in this picture: $r = R - \beta \, \text{KL}$. It is computed once, when the batch is generated, and it ends up inside the advantage
> - **In the objective**, after computing $A_t$, as in the [[#KL penalty: stay close to the start|formula above]]: $\rho_t A_t - \beta \, \text{KL}$. It is computed again at every update, because $\pi_\theta$ changes
>
> **Clipping** → always in the objective. It limits the ratio $\rho_t$, which is 1 when the batch is generated and changes only with the updates.

> [!info] Figure from [DeepSeekMath](https://arxiv.org/abs/2402.03300), Shao et al., 2024 · [Video 71:50](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4310s)

The same steps as code are in [[#9. PPO and GRPO in Pseudocode|section 9]].

### The limitation of PPO

| Problem | Solution in PPO |
| --- | --- |
| Gradients are noisy | Advantages, with the value function as baseline |
| No token-level credit assignment | The value function gives a value to each token |
| No limit on the size of the updates | Clipping and/or KL penalty |

==The limitation: we need to train a value function, and that is a lot of hassle.== It is another model to train at the same time as the policy. Can we do without it?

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

The rest is like PPO: the ratio, the clipping and the KL penalty. The full objective is:

$$
J(\theta) = \mathbb{E} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left\{ \min \left[ \rho_{i,t} \hat{A}_i, \; \text{clip}(\rho_{i,t}, 1 - \epsilon, 1 + \epsilon) \, \hat{A}_i \right] - \beta \, \text{KL}(\pi_\theta \parallel \pi_{\text{ref}}) \right\} \right]
$$

- **The two sums** → the average over the $G$ answers, and over the $|o_i|$ tokens of each answer $o_i$
- **min and clip** → the updates are not too far from one another
- **KL** → the model stays close enough to the reference one

The ratio $\rho_{i,t}$ has a $t$, because it changes at each token. The advantage $\hat{A}_i$ doesn't: it is the $A_i$ above, the same for all the tokens of the answer.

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

**The two objectives.** Here the ratio $\rho$ is written in full, $\pi_\theta / \pi_{\theta_{\text{old}}}$:

![[ppo_grpo_objectives.png|700]]

- **Similar** → the **ratio** between the current and the old policy, and the **clipping**
- **Different** → the **KL penalty**: GRPO has it in the objective, while here PPO has it inside the advantage $A_t$. This can change from method to method
- **Different** → the **advantage**: PPO computes it for each token with the value function, GRPO for each answer with the group

In the GRPO formula the advantage is written $\hat{A}_{i,t}$, with a $t$, because it could also be defined for each token. In practice it is the same for the whole answer, $\hat{A}_i$.

> [!info] [DeepSeekMath](https://arxiv.org/abs/2402.03300), Shao et al., 2024 · [Video 71:40](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4300s) · [The two formulas 74:30](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=4470s)

The same steps as code are in [[#9. PPO and GRPO in Pseudocode|section 9]].

### Why do the answers get longer?

While DeepSeek-R1-Zero was trained with GRPO, its answers became longer and longer. At first this helps, because more reasoning gives better results. But look at the last part: the accuracy on the left almost stops growing, and the length on the right doesn't.

![[grpo_length_plateau.png|650]]

One reason is hidden in the formula. GRPO divides by the length of the answer, so ==each token of a short answer counts a lot, and each token of a long answer counts very little.==

![[grpo_length_bias.png|420]]

The push is negative, so it is a punishment: a long wrong answer is **punished less** than a short wrong one. ==When the model can't find the right answer, it learns to prefer long wrong answers to short ones.== The length grows, but the accuracy doesn't.

**The solution** is to ==give every token the same weight, whatever the length of its answer.== Two methods do it in slightly different ways: **DAPO** divides by the total number of tokens of the group, **Dr. GRPO** removes the division. Here is Dr. GRPO (red) compared with GRPO (gray):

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

**Can we give a reward to each step?** Yes, the GRPO formula can express the advantages $A_t$ in terms of tokens $t$. This is called **process supervision**, but somebody has to label every step, and we need to train a special reward model. It is the kind of complexity we wanted to avoid.

> [!info] [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (process supervision), Lightman et al., 2023 · [Video 85:20](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5120s)

## 6. On-Policy Distillation

| **We want**       | On-policy training                       | Train on the model's own generations    |
| ----------------- | ---------------------------------------- | --------------------------------------- |
| **We want**       | Explicit credit assignment on each token | A loss on the next token prediction     |
| **We don't want** | Any additional training                  | Use a teacher that is already available |

Learning the next token predictions of a stronger model is called **distillation**: the stronger model is the **teacher**, and ours is the **student**.

- **Classic distillation** → the student learns from text that it didn't write, for example the teacher's answers
- **On-policy distillation (OPD)** → the student learns from **its own answers**, and the teacher says how good each token is

==The student writes, the teacher corrects token by token.==

> [!info] [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649), Agarwal et al., 2023 · [Video 88:40](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5323s)

### Reverse KL

To compare the predictions of the student and the teacher we use the [[#KL penalty: stay close to the start|KL divergence]]:

$$
\text{KL}(P \parallel Q) = \sum_i p_i \log \frac{p_i}{q_i}
$$

It is **not symmetric**, so the order matters. We can read it like this: ==in a world governed by P, how bad is it to approximate it with Q?==

- **Classic distillation** → the world is governed by the teacher: $\text{KL}(T \parallel S)$
- **On-policy distillation** → the student writes, so the world is governed by the student: $\text{KL}(S \parallel T)$. This is the **reverse KL**

$$
\text{KL}(S \parallel T) = \sum_i s_i \log \frac{s_i}{t_i}
$$

$s_i$ and $t_i$ are the probabilities that the student and the teacher give to the token $i$. When they disagree, there are two cases:

| Student $s_i$ | Teacher $t_i$ | Term in the sum | What it means |
| --- | --- | --- | --- |
| Low | High | Small | **Forgiving**: the student can miss some of the good options of the teacher |
| High | Low | Very big | **Heavy penalty**: the student likes something that the teacher finds unlikely |

So the student learns the **peaks** of the teacher's distribution, and not all of it. This is called **mode seeking**. The size matters too: the student is usually smaller than the teacher, so it can't copy everything.

```python
log_s = F.log_softmax(student_logits, dim=-1)
log_t = F.log_softmax(teacher_logits, dim=-1)

# Sum over the vocabulary, average over the tokens
loss = (log_s.exp() * (log_s - log_t)).sum(-1).mean()
```

> [!note]
> Today people use the reverse KL, but the original paper tried a mix of both.

> [!info] [Video 90:25](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5425s)

### How it works

1. The **student** generates an answer to the prompt
2. The **teacher** reads it, and for each token we ask: *how much does this token make sense to you?*
3. The **reverse KL** penalizes the tokens that are unlikely for the teacher

Let's go back to the four answers. The highlighted tokens are the ones that are penalized:

| | Step 1 | Step 2 | Answer |
| --- | --- | --- | --- |
| 1 | Teddy stays in the box | The box moves to the kitchen | Kitchen |
| 2 | Teddy ==climbs== out of the box | Teddy walks to the kitchen | Kitchen |
| 3 | Teddy stays in the box | The box ==stays== in the room | Room |
| 4 | Teddy ==climbs== out of the box | Teddy ==stays== in the room | Room |

`Teddy` is fine, the teacher would write it too. Then the student writes `climbs`, which has a low probability for the teacher, and this is where the penalty goes.

**Why is `walks` not penalized in answer 2?** Because the teacher predicts the next token given the **context**, that is all the tokens before it:

$$
p(x_{t+1} \mid x_1, x_2, \dots, x_t)
$$

Now the context says that Teddy climbs out of the box, so it is not surprising that he also walks. ==A token is penalized at the moment it starts going wrong, and the rest of the sentence is usually fine.==

> [!info] [Video 94:10](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5650s)

### Pros and limitations

**Pros**

- **Works well in practice** → the signal is dense, one for each token, and the model improves on its own answers
- **Compute-efficient** → with the same amount of compute, it improves more than SFT
- **No reward model** → there is nothing to hack. If the loss goes to 0, the student is equal to the teacher, and that is what we want

![[opd_compute.png|600]]

The green line is on-policy distillation, the dashed one is what we would expect with more SFT. With LoRA, where we train fewer weights, the gain is even larger.

**Limitations**

- **We need a teacher in the first place** → if our model is already the best one, nobody can teach it
- **The performance is bounded by the teacher** → GRPO learns from true labels. Here we learn from the output of another model, which may be wrong or not cover all the domains we need

There is an extension for each of these two limitations.

> [!info] [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), Thinking Machines, 2025 · [Video 96:40](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5800s)

### Self-distillation: no teacher needed

==**Idea**: keep the same student model as a teacher, but with a **hint**.==

The teacher only has to read the student's answer and give its probabilities. So nothing prevents us from adding something useful to its prompt, like the solution:

```text
Teddy is in a sealed box. The box moves to the kitchen.
Where is Teddy?

Hint: Teddy remains in the box throughout the process,
which means he ends up in the kitchen.
Now solve it yourself:
```

The model is the same, but the one with the hint gives better probabilities, and the student learns from them.

> [!info] [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734), Zhao et al., 2026 · [Video 99:20](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=5960s)

### Multiple teachers: one expert for each domain

==**Idea**: use a teacher that is an expert in the domain of the prompt.==

1. **SFT** → start from one model
2. **Experts** → train a copy of it on each domain (maths, code, search...)
3. **Distillation** → one student learns from all of them, each time from the expert of that domain

![[multi_teacher_opd.png|600]]

Why not train a single model on all the domains with RL? Because while it learns a new one, it can **forget** the others. [[Lecture 3 - LLM Training#8. A Real Example: GLM-5|GLM-5]] uses on-policy distillation for this reason too: the model learns again from its previous versions.

> [!info] [Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2606.30406), Ma et al., 2026 · [Video 102:10](https://www.youtube.com/watch?v=3Vaj0Oka_t4&t=6130s)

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