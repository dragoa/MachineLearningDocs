Based on **Stanford CME 295: Transformers & Large Language Models**, which is also the source of the figures: [Video](https://www.youtube.com/watch?v=GaIeu3npx04) · [Slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture2.pdf) · [Syllabus](https://cme295.stanford.edu/syllabus/)

The main question: ==how do we go from the Transformer of 2017 to the LLMs we use today?== The core is the same as in [[Lecture 1 - Transformers]]. What changed is the scale, and many details that make this scale affordable:

| Problem | Solution | Idea |
| ------- | -------- | ---- |
| Which part of the Transformer do we keep? | [[#1. Transformer Model Families\|Decoder-only]] | One simple task: predict the next token |
| How big should the model be? | [[#3. Scaling Laws\|Scaling laws]] | Balance parameters and data |
| Big models are expensive to run | [[#4. Mixture of Experts (MoE)\|Mixture of experts]] | Use only a part of it for each token |
| Attention ignores the order of the tokens | [[#5. Position Embeddings\|RoPE]] | Rotate queries and keys by their position |
| Long texts are expensive too | [[#6. Cheaper Attention\|Cheaper attention]] | Look at fewer tokens, store less for each |
| The model gives probabilities, not text | [[#8. Decoding: Choosing the Next Token\|Decoding]] | Choose the next token |
| How do we get better answers? | [[#10. Prompting and Reasoning\|Prompting]] | Give examples, let the model reason |

## 1. Transformer Model Families

The original Transformer has an encoder and a decoder. Later models kept both, or only one of them:

| Family | Attention | Good at | Examples |
| ------ | --------- | ------- | -------- |
| **Encoder-only** | Bidirectional: each token sees all the others | Understanding text: classification, embeddings | BERT |
| **Decoder-only** | Causal: each token sees itself and the past | Generating text | GPT, and most LLMs today |
| **Encoder-decoder** | Bidirectional on the input, causal on the output | Text to text, such as translation | T5, original Transformer |

### Encoder-only: BERT

**BERT** (*Bidirectional Encoder Representations from Transformers*) turns each token into a vector that depends on the whole sentence. We then use these vectors to make predictions.

It introduced a recipe in two steps:

**1. Pretraining** → learn the language from a lot of text without labels, using two proxy tasks:

- **Masked Language Model (MLM)** → hide some tokens and predict them from both sides
- **Next Sentence Prediction (NSP)** → given two sentences, does the second really follow the first?

![[bert_masked_language_model.png|550]]

**2. Finetuning** → continue the training on our task (for example sentiment extraction), with a small labeled dataset.

==The `[CLS]` token at the start is not a real word. Its output vector is used to represent the whole input,== so for classification we only add a small layer on top of it.

- **Pros** → strong results, and finetuning needs little data
- **Cons** → each task needs its own finetuning, and it is not made to generate text

> [!info] [BERT](https://arxiv.org/abs/1810.04805), Devlin et al., 2018 · [Video 5:10](https://www.youtube.com/watch?v=GaIeu3npx04&t=310s)

### Decoder-only: GPT

**GPT** (*Generative Pre-trained Transformer*) keeps only the decoder, and has a single task: ==predict the next token.==

![[gpt_next_token.png|550]]

The strength is that almost any task can be written as text to continue:

| Task | Input | The model continues with |
| ---- | ----- | ------------------------ |
| Sentiment | `This teddy bear is great! Sentiment:` | `positive` |
| Translation | `cute in French is` | `mignon` |
| Question | `The capital of France is` | `Paris` |

So we don't need a new output layer for each task, as with BERT.

> [!info] [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf), Radford et al., 2018 · [Video 14:24](https://www.youtube.com/watch?v=GaIeu3npx04&t=864s)

### Why did decoder-only win?

![[encoder_decoder_vs_decoder_only.png|600]]

- **Simpler** → one stack of identical blocks, with no cross-attention
- **General** → the input and the output are one single sequence, so every task has the same format
- **Easy to train at scale** → any text is training data: each token is the label for the ones before it

The price is that the input is read with causal attention too, so its first tokens cannot see the last ones. In practice, with large models, this matters less than the simplicity.

> [!info] [Video 16:16](https://www.youtube.com/watch?v=GaIeu3npx04&t=976s)

## 2. What Is an LLM?

==A **language model** assigns probabilities to sequences of tokens. A **large** language model does the same with billions of parameters.==

"Large" refers to three things:

- **Model** → from billions to more than a trillion parameters
- **Training data** → from hundreds of billions to trillions of tokens
- **Compute** → many GPUs working together, for weeks or months

Today the term almost always means a **decoder-only Transformer**. Without the encoder, cross-attention has nothing to look at, so each block has only two layers:

![[llm_decoder_only.png|300]]

By this definition BERT is not an LLM: it is small by today's standards, and it doesn't generate text.

> [!info] [Video 26:51](https://www.youtube.com/watch?v=GaIeu3npx04&t=1611s)

## 3. Scaling Laws

### Bigger is better

If we increase compute, data or parameters, the test loss goes down in a very regular way. On a logarithmic scale it is almost a straight line:

![[scaling_laws.png|650]]

- **It is predictable** → we can train small models and estimate how good a large one will be
- **It is slow** → doubling the data lowers the loss by only about 6% ($2^{-0.095} \approx 0.94$). This is why each generation of models is so much bigger
- **Bigger models learn more from each token** → after reading the same text, a large model has a lower loss than a small one

> [!note] FLOPs or FLOPS?
> **FLOPs** counts the operations: how much work it takes to train a model, around 10²⁵ for a large LLM. **FLOPS** is operations *per second*: how fast a GPU is. It is distance against speed.

> [!info] [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361), Kaplan et al., 2020 · [Video 19:57](https://www.youtube.com/watch?v=GaIeu3npx04&t=1197s)

### The Chinchilla law

Compute is limited, so there is a choice: a bigger model that reads less text, or a smaller model that reads more?

==For a fixed compute budget, the best balance is about **20 training tokens per parameter**.==

| Model | Parameters | Training tokens | Tokens per parameter |
| ----- | ---------- | --------------- | -------------------- |
| Gopher | 280B | 300B | about 1 |
| **Chinchilla** | 70B | 1.4T | **20** |

The two models used about the same compute, but Chinchilla was better, although it is 4 times smaller. ==The large models of that time were not too small, they were **undertrained**.==

> [!note] It only looks at training
> The rule minimizes the training cost. A model is then used for months, and a smaller one is cheaper every time it answers. So today many models are trained with far more than 20 tokens per parameter.

> [!info] [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), Hoffmann et al., 2022 · [Video 23:00](https://www.youtube.com/watch?v=GaIeu3npx04&t=1380s)

## 4. Mixture of Experts (MoE)

In a normal model, every token goes through all the parameters. But do we need the whole model to process a comma?

Think of a **hospital**: there are many specialists, but at the reception they send you only to the one or two that you need.

==A **mixture of experts** splits a layer into many parallel networks, the **experts**, and a small **router** (or gate) decides which ones to use.==

![[mixture_of_experts.png|480]]

- **Dense MoE** → uses all the experts and takes the weighted average. No compute is saved
- **Sparse MoE** → uses only the best $k$ experts. ==This is the one used in LLMs==

$$
\hat{y} = \sum_{i \in \text{top-}k} G(x)_i \, E_i(x)
$$

$G(x)_i$ is the weight that the router gives to expert $i$, and $E_i(x)$ is the output of that expert.

**A real example, Mixtral 8x7B:** it has 8 experts and uses 2 for each token. It holds 47B parameters, but each token uses only 13B. ==We get the capacity of a large model at the running cost of a small one.== The memory is not reduced: all the experts must be loaded.

### Where does it go in the Transformer?

- **It replaces the feed-forward network** → that is where most of the parameters are. Attention stays the same
- ==**Routing is done for each token**== → two tokens of the same sentence can use different experts
- **Each layer has its own router and experts**

The router is just a linear layer, trained together with the rest of the model:

```python
import torch
import torch.nn as nn

class SparseMoE(nn.Module):
    def __init__(self, d=512, n_experts=8, k=2):
        super().__init__()
        self.k = k
        self.gate = nn.Linear(d, n_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d, 4 * d),
                nn.GELU(),
                nn.Linear(4 * d, d),
            )
            for _ in range(n_experts)
        )

    def forward(self, x):  # x: tokens × d
        scores, chosen = self.gate(x).topk(self.k)
        weights = scores.softmax(dim=-1)
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            # tokens that chose expert i
            token, rank = torch.where(chosen == i)
            w = weights[token, rank].unsqueeze(-1)
            out[token] += w * expert(x[token])
        return out
```

> [!info] [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538), Shazeer et al., 2017 · [Mixtral of Experts](https://arxiv.org/abs/2401.04088), Jiang et al., 2024 · [Video 30:49](https://www.youtube.com/watch?v=GaIeu3npx04&t=1849s)

### Routing collapse

At the start, some experts are chosen slightly more often, just by chance. They get more updates, become better, and so they are chosen even more. ==The router ends up using always the same few experts: this is **routing collapse**, and the others are wasted.==

The remedy is an extra term in the loss, which is low when the tokens are spread evenly:

$$
\text{loss}_{\text{balance}} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i
$$

- $N$ → number of experts
- $f_i$ → fraction of the tokens sent to expert $i$
- $P_i$ → average probability that the router gives to expert $i$
- $\alpha$ → how much this term counts, compared with the main loss

With 8 experts and $\alpha = 1$, it is **1** if all are used equally and **8** if one expert takes everything.

> [!info] [Switch Transformers](https://arxiv.org/abs/2101.03961), Fedus et al., 2021 · [Video 36:36](https://www.youtube.com/watch?v=GaIeu3npx04&t=2196s)

### What do experts specialize in?

Here each color is the expert chosen for that token, in the first layer of Mixtral:

![[moe_token_routing.png|420]]

It would be nice to find a "maths expert" and a "history expert", but the choice depends more on the kind of token. For example, the spaces that indent the code mostly go to the same expert.

### MoE today

- **Shared experts** → always active, for every token. They learn what everybody needs, so the others don't have to repeat it
- **Many small experts** → hundreds instead of 8, with several active at once. Each can be more specialized

| | MiMo-V2.6 Pro | GLM-5 | DeepSeek V4.1 Flash |
| --- | --- | --- | --- |
| Total experts | 384 | 256 | 384 |
| Used for each token | 8 | 8 | 6 |
| Shared experts | none | 1 | 1 |
| Parameters | 1.02T | 744B | 552B |

> [!info] [DeepSeekMoE](https://arxiv.org/abs/2401.06066), Dai et al., 2024 · [Video 40:00](https://www.youtube.com/watch?v=GaIeu3npx04&t=2400s)

## 5. Position Embeddings

Attention ignores the order of the tokens, so we have to add it. The original Transformer adds a position vector to each embedding, **once**, before the first layer.

Two things can be improved:

- **Where** → position matters when a token decides where to look, so inside **attention**
- **What** → what matters is usually not the absolute position (*token 57*), but the **distance** between two tokens (*2 tokens before*)

### Adding a bias to the scores

The simplest idea is to add to each attention score a number that depends on the distance:

$$
\text{softmax}\left(\frac{q_m \cdot k_n}{\sqrt{d_k}} + \text{bias}(m, n)\right)
$$

Here $m$ is the position of the query and $n$ the position of the key.

- **T5** → the bias is **learned**. Distances are grouped in buckets, and each head learns one value per bucket
- **ALiBi** → the bias is **fixed**: the further the token, the larger the penalty

> [!info] [T5](https://arxiv.org/abs/1910.10683), Raffel et al., 2019 · [ALiBi](https://arxiv.org/abs/2108.12409), Press et al., 2021 · [Video 60:00](https://www.youtube.com/watch?v=GaIeu3npx04&t=3600s)

### RoPE (Rotary Position Embeddings)

==**RoPE** is the default choice today. It adds nothing: it **rotates** the query and the key by an angle that depends on their position.==

![[rope_rotation.png|480]]

A token at position $m$ is rotated by $m\theta$. Attention compares $q$ and $k$ with a dot product, which depends on the angle between them. If both rotate, only the **difference** counts: $(n - m)\,\theta$.

**Example.** Take a query and a key that point in the same direction, and rotate by $\theta = 30°$ per position. The angle is made up to keep it easy:

| Query at | Key at | Distance | Angle between them | Score |
| -------- | ------ | -------- | ------------------ | ----- |
| 1 | 2 | 1 | 30° | 0.87 |
| 11 | 12 | 1 | 30° | **0.87** |
| 1 | 4 | 3 | 90° | 0 |

==Same distance, same score, no matter where the two tokens are in the text.==

But with a single angle, a distance of 12 would make a full turn (360°) and look like a distance of 0. The solution is the same **clock** idea as in the sinusoidal embeddings. We split the vector into pairs of numbers, and rotate each pair at its own speed:

$$
R_{\theta_i, m} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}
\qquad \theta_i = 10000^{-2(i-1)/d}
$$

- Fast pairs tell apart nearby tokens, slow pairs tell apart distant ones
- There is **nothing to learn**: the angles are fixed
- It is applied to $q$ and $k$ in **every** attention layer, but not to $v$: position decides where to look, not what we take
- Overall, the possible influence of a token decreases with the distance

> [!info] [RoFormer](https://arxiv.org/abs/2104.09864), Su et al., 2021 · [Video 62:06](https://www.youtube.com/watch?v=GaIeu3npx04&t=3726s)

## 6. Cheaper Attention

In attention every token looks at all the previous ones. If the text is twice as long, the work is **four times** as much. There are two ways to reduce the cost: look at fewer tokens, or store less for each token.

### Sliding window attention

==With **sliding window** (or **local**) attention, each token only looks at a fixed number of neighbors.==

![[sliding_window_attention.png|600]]

Doesn't this forget distant words, like an RNN? Less than it seems, because layers are **stacked**. If each token sees one token back:

- **Layer 1** → token 5 knows about token 4
- **Layer 2** → token 5 looks at token 4 again, but now token 4 already knows about token 3

So the visible part grows with each layer, as the receptive field of a CNN does. Many models also alternate local layers with **global** ones, where each token sees everything.

> [!info] [Longformer](https://arxiv.org/abs/2004.05150), Beltagy et al., 2020 · [Mistral 7B](https://mistral.ai/news/announcing-mistral-7b), 2023 · [Video 70:14](https://www.youtube.com/watch?v=GaIeu3npx04&t=4214s)

### KV cache

When the model generates text, each new token must look at all the previous ones, so it needs their keys and values. These never change, because a token cannot see what comes after it. ==So we compute them once and save them: this is the **KV cache**.==

| Step | New token | Computed now | Read from the cache |
| ---- | --------- | ------------ | ------------------- |
| 1 | `A` | Q, K, V of `A` | nothing |
| 2 | `teddy` | Q, K, V of `teddy` | K, V of `A` |
| 3 | `bear` | Q, K, V of `bear` | K, V of `A` and `teddy` |

Queries are not saved: each one is used only once, by its own token.

The problem moves from **time** to **memory**. The cache grows with every token, and we need one for each head of each layer.

> [!info] [Video 73:30](https://www.youtube.com/watch?v=GaIeu3npx04&t=4410s)

### Sharing keys and values: MQA and GQA

To make the cache smaller, several heads can share the same keys and values. Each head keeps its own query. With $h$ heads and $G$ groups:

![[grouped_query_attention.png|520]]

| Method | Keys and values | Trade-off |
| ------ | --------------- | --------- |
| **MQA** (Multi-Query) | One for all the heads | Smallest cache, quality can drop |
| **GQA** (Grouped-Query) | One per group of heads | ==Close to MHA with much less memory: the common choice today== |
| **MHA** (Multi-Head) | One per head | Best quality, largest cache |

For example, Mistral 7B has 32 heads but only 8 groups, so its cache is 4 times smaller.

> [!info] [MQA](https://arxiv.org/abs/1911.02150), Shazeer, 2019 · [GQA](https://arxiv.org/abs/2305.13245), Ainslie et al., 2023 · [Video 76:32](https://www.youtube.com/watch?v=GaIeu3npx04&t=4592s)

## 7. Normalization

Two changes compared with the original Transformer.

**1. Where → from post-norm to pre-norm**

```text
Post-norm (2017):  output = Norm(x + Layer(x))
Pre-norm (today):  output = x + Layer(Norm(x))
```

The residual connection is there to let $x$, and its gradient, pass untouched. In post-norm the normalization sits on that path. ==In pre-norm the path is free, and deep models are easier to train.==

**2. How → from LayerNorm to RMSNorm**

- **LayerNorm** → subtracts the mean, then divides by the standard deviation
- **RMSNorm** → only divides by the size of the vector. It is simpler, faster and works just as well

$$
\text{RMSNorm}(x) = \gamma \, \frac{x}{\text{RMS}(x)} \qquad \text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2}
$$

$\gamma$ is learned. ==What helps the training is keeping the **scale** under control, not centering the values at zero.==

> [!info] [Pre-norm](https://arxiv.org/abs/2002.04745), Xiong et al., 2020 · [RMSNorm](https://arxiv.org/abs/1910.07467), Zhang and Sennrich, 2019 · [Video 78:13](https://www.youtube.com/watch?v=GaIeu3npx04&t=4693s)

### Then and now

| Part | Transformer (2017) | Typical LLM today |
| ---- | ------------------ | ----------------- |
| Structure | Encoder-decoder | Decoder-only |
| Feed-forward | One network | Often mixture of experts |
| Position | Sinusoidal, added to the input | RoPE, inside attention |
| Attention range | Global | Often local and global mixed |
| Heads | MHA | GQA |
| Normalization | Post-norm, LayerNorm | Pre-norm, RMSNorm |

## 8. Decoding: Choosing the Next Token

The model doesn't output a word, but a probability for each token of the vocabulary. ==**Decoding** is how we choose one of them.==

### Greedy and beam search

**Greedy decoding** → always take the most likely token. Simple, but the best choice now is not always the best in the end. With made-up numbers:

| First token | Best second token | Whole sequence |
| ----------- | ----------------- | -------------- |
| `the` (**0.6**) | 0.3 | 0.6 × 0.3 = 0.18 |
| `a` (0.4) | 0.9 | 0.4 × 0.9 = **0.36** |

Greedy starts with `the` and never finds the better sentence.

**Beam search** → keep the $k$ most likely sequences at each step, and choose the best one at the end.

![[beam_search.png|520]]

It finds more likely sequences, but it costs more compute. And both methods share a limit: the most likely text is often flat and repetitive, and always the same.

> [!info] [Video 83:12](https://www.youtube.com/watch?v=GaIeu3npx04&t=4992s)

### Sampling: top-k and top-p

==**Sampling** picks the next token at random, following the probabilities.== A token with probability 0.3 is chosen 30% of the time, so the answers change and are more creative.

But the vocabulary has tens of thousands of tokens. Each unlikely one has almost no chance, but all together they do, and one absurd token can ruin the text. So we cut them out first:

- **Top-k** → keep only the $k$ most likely tokens
- **Top-p** → keep the smallest group of tokens whose probabilities reach $p$ together

For example, with these probabilities (made up):

| Token | Probability | Running total | Top-k with k = 2 | Top-p with p = 0.9 |
| ----- | ----------- | ------------- | ----- | ------- |
| `kind` | 0.64 | 0.64 | ✓ | ✓ |
| `smart` | 0.24 | 0.88 | ✓ | ✓ |
| `fluffy` | 0.09 | 0.97 | | ✓ |
| `airplane` | 0.03 | 1.00 | | |

==Top-p adapts to the situation:== if the model is sure it keeps one or two tokens, if it is unsure it keeps many. Top-k always keeps the same number.

> [!info] [Video 86:30](https://www.youtube.com/watch?v=GaIeu3npx04&t=5190s)

### Temperature

The **temperature** $T$ controls how adventurous the model is. We divide the scores by $T$ before the softmax:

$$
P(w_i) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}
$$

![[temperature_effect.png|550]]

The same tokens as before, with scores 3, 2, 1 and 0:

| Token | T = 0.5 | T = 1 | T = 2 |
| ----- | ------- | ----- | ----- |
| `kind` | 0.86 | 0.64 | 0.46 |
| `smart` | 0.12 | 0.24 | 0.28 |
| `fluffy` | 0.02 | 0.09 | 0.17 |
| `airplane` | 0.00 | 0.03 | 0.10 |

- **Low T** → the favorite takes almost everything. Good for summaries, data extraction, or when the model evaluates other answers
- **High T** → the probabilities get closer. Good for brainstorming and creative writing
- **T = 0** → by convention, greedy decoding

In PyTorch:

```python
import torch

def sample(logits, T=1.0, k=50, p=0.9):
    # Temperature
    probs = torch.softmax(logits / T, dim=-1)

    # Top-k: sorted from the most likely
    k = min(k, probs.size(-1))
    probs, tokens = probs.topk(k)

    # Top-p: drop a token if p was already reached
    total_before = probs.cumsum(dim=-1) - probs
    probs[total_before >= p] = 0

    # The remaining weights don't need to sum to 1
    choice = torch.multinomial(probs, num_samples=1)
    return tokens[choice]

logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
sample(logits)  # 0, 1 or 2, never 3
```

> [!note] Same answer every time with T = 0?
> Not always. Computers round decimal numbers, so the order of a sum matters: `(0.1 + 1e20) - 1e20` gives `0.0`, while `0.1 + (1e20 - 1e20)` gives `0.1`. On a server, our request is processed together with those of other users, and the size of that group can change the order of the operations. The differences are tiny, but enough to change a token when two are almost tied.

> [!info] [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), He et al., 2025 · [Video 88:59](https://www.youtube.com/watch?v=GaIeu3npx04&t=5339s)

### Guided decoding

Sometimes the output must follow a precise format, such as JSON that another program will read. We can ask for it in the prompt and hope, or enforce it.

==With **guided decoding**, at each step we remove the tokens that would break the format, and choose among the others.==

![[guided_decoding.png|550]]

After `{` only a field name is allowed, then only `:`, and so on. The **format** is guaranteed, but not the **content**: the JSON will be valid, but the age in it can still be wrong.

> [!info] [Video 93:30](https://www.youtube.com/watch?v=GaIeu3npx04&t=5610s)

## 9. Context Window

==The **context window** (or context length) is the maximum number of tokens the model can handle at once: the prompt **plus** what it generates.==

![[context_length.png|550]]

For the largest models, as of September 2026, the context is about **1 million tokens**, with up to about **100,000** generated.

To get a feeling for these numbers, in English a token is about 3/4 of a word, and a page is about 500 tokens:

| Tokens | Pages | Like |
| ------ | ----- | ---- |
| 10,000 | 20 | A technical report |
| 100,000 | 200 | A book |
| 1,000,000 | 2,000 | An encyclopedia |

### Context rot

A text that fits in the window is not always used well. A common test is the **needle in a haystack**: hide one fact in a very long document, and ask the model to find it.

![[needle_in_a_haystack.png|650]]

This is GPT-4 in 2023. Green means that the fact was found. Problems appear with long documents (right side), mostly when the fact is in the first half but not at the very beginning.

==**Context rot**: the longer the input, the less reliable the answers.== Newer models are better, but it is still a good idea to give the model only what it needs, instead of everything we have.

> [!info] [Context Rot](https://research.trychroma.com/context-rot), Hong et al., 2025 · [Needle in a Haystack](https://github.com/gkamradt/LLMTest_NeedleInAHaystack), Kamradt, 2023 · [Video 96:01](https://www.youtube.com/watch?v=GaIeu3npx04&t=5761s)

## 10. Prompting and Reasoning

These techniques improve the answers **without training**: the weights don't change, only the way we ask does.

### In-context learning

- **Zero-shot** → we only ask the question
- **Few-shot** → we first show some solved examples

```text
Zero-shot
  How old will bear A be next year?

Few-shot
  Q: How old is bear A?
  A: 4.
  Q: How old is bear B?
  A: 3.
  How old will bear A be next year?
```

==The examples show the task and the format we expect, and the model continues the pattern.== Few-shot is usually better, but someone has to write the examples, and a longer prompt is slower and more expensive.

> [!info] [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3), Brown et al., 2020 · [Video 100:11](https://www.youtube.com/watch?v=GaIeu3npx04&t=6011s)

### Chain of thought

==Let the model write the **reasoning** before the answer.==

```text
Direct
  A: 5.

Chain of thought
  A: The bear was born in 2020 and it is 4 now.
     Next year it will be one year older,
     so it will be 5.
```

**Why does it work?** The model does a fixed amount of work for each token. If the answer is the first token, there is no room to think. With a reasoning, a hard problem becomes many easy steps, and each step can read the previous ones.

It also shows how the model got there, which helps to find mistakes. The cost is more tokens, so more time and money.

> [!info] [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903), Wei et al., 2022 · [Video 101:42](https://www.youtube.com/watch?v=GaIeu3npx04&t=6102s)

### Self-consistency

Ask the same question several times, with sampling, and keep the **most common answer**:

![[self_consistency.png|550]]

==There are many ways to reason correctly, and they lead to the same answer. Mistakes tend to be different from each other.== The attempts can run in parallel, but we pay for all of them.

> [!info] [Self-Consistency](https://arxiv.org/abs/2203.11171), Wang et al., 2022 · [Video 102:31](https://www.youtube.com/watch?v=GaIeu3npx04&t=6151s)

## 11. Key Takeaways

- Modern LLMs are **decoder-only** Transformers, trained to predict the next token
- **Scaling laws**: more compute, data and parameters lower the loss in a predictable way. Data and parameters must grow together (Chinchilla, about 20 tokens per parameter)
- **MoE** routes each token to a few experts, so the model can be large but cheap to run
- **RoPE** rotates queries and keys, so attention depends on the distance between tokens
- **Sliding window** looks at fewer tokens, while **GQA** makes the KV cache smaller
- **Temperature**, **top-k** and **top-p** control the randomness, while **guided decoding** controls the format
- The **context window** includes prompt and output, and a longer input is not always better
- **Few-shot**, **chain of thought** and **self-consistency** improve the answers without training, but cost more tokens

Look next: [[Lecture 3 - LLM Training]]
