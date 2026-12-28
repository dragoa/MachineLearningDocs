Based on **Stanford CME 295: Transformers & Large Language Models**, which is also the source of the figures: [Video](https://www.youtube.com/watch?v=114i2Kz-LZA) · [Slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture1.pdf) · [Syllabus](https://cme295.stanford.edu/syllabus/)

The main question: ==how do we go from raw text to a model that can understand it and generate more of it?== Each step fixes a problem left by the previous one:

| Problem | Solution | Idea |
| ------- | -------- | ---- |
| Models only understand numbers | [[#2. Tokenization\|Tokenization]] | Split the text into units, the tokens |
| Tokens need a meaningful representation | [[#Word2vec (2013)\|Word2vec]] | One learned vector per token |
| Same vector in every sentence, word order ignored | [[#RNNs\|RNN / LSTM]] | A hidden state sums up the past |
| Distant words are forgotten, training is slow | [[#4. Attention\|Attention]] | Direct links to the tokens that matter |
| The recurrence is still slow: do we need it? | [[#5. Transformer Architecture\|Transformer]] | No, attention is all you need |

We follow the same example all the way: translating `A cute teddy bear is reading.` into French.

## 1. How Did We Get Here?

| Period | What changed |
| ------ | ------------ |
| **2010s** | One model per task, mostly RNNs: one for sentiment, one for translation, one for named entities |
| **2017** | *Attention Is All You Need* introduces the **Transformer** |
| **2022** | ChatGPT brings conversational LLMs to the general public |
| **Now** | Agentic era: coding agents such as Claude Code, Cursor, Codex, Antigravity |

==The Transformer was a turning point because it **scales**: more data, more compute and more parameters keep giving better results, far more than with earlier architectures.==

NLP tasks fall into three families, and it helps to keep them in mind:

- **Classification** → text in, one label out (sentiment extraction)
- **"Multi"-classification** → text in, one label per token out (named entity recognition, noun/verb tagging)
- **Generation** → text in, text out (translation, chatbots)

## 2. Tokenization

==Tokenization is the process of splitting text into indivisible units called **tokens**.== Each token will then be represented by a vector of numbers.

![[tokenization.png|650]]

- **Vocabulary** ($V$): the set of all tokens the model is allowed to use
- **Sequence length** ($n$): how many tokens the text is split into

The two pull against each other: small units give a small vocabulary but long sequences, and large units do the opposite. ==Longer sequences mean slower computations.==

### Word, character or subword?

| Level | Our sentence becomes | Tokens | Pros | Cons |
| ----- | -------------------- | ------ | ---- | ---- |
| **Word** | `A` `cute` `teddy` `bear` `is` `reading` `.` | 7 | Simple, interpretable | Large vocabulary, ignores word roots, risk of unknown words |
| **Character** | `A` `_` `c` `u` `t` `e` `_` ... | 29 | Small vocabulary, robust to casing and typos | Very long sequences, a single letter means little |
| **Subword** | `A` `cute` `ted` `##dy` `bear` `is` `read` `##ing` `.` | 9 | Reuses word roots, learned from data | Extra training step, depends on the training corpus |

With word-level tokenization, `bear` and `bears` are two unrelated tokens: nothing guarantees that their vectors will be similar. With subwords they can share the token `bear`.

==**Subword tokenization is by far the most used today**, and the most common algorithm is **BPE**.==

### BPE (Byte Pair Encoding)

BPE learns the vocabulary from a corpus:

1. Start from a basic vocabulary, for example all the letters
2. Find the **most frequent pair** of adjacent tokens
3. Merge it into a new token and add it to the vocabulary
4. Repeat until the vocabulary reaches the desired size

Take a tiny corpus with `bear` ×5, `bears` ×3, `read` ×4, `reading` ×2:

```text
Merge 1:  e + a    → ea      (seen 14 times)
Merge 2:  b + ea   → bea     (8)
Merge 3:  bea + r  → bear    (8)
Merge 4:  r + ea   → rea     (6)
Merge 5:  rea + d  → read    (6)

bears   → bear | s
reading → read | i | n | g
beard   → bear | d      ← never seen, still works
```

Frequent pieces become single tokens, so common text ends up with short sequences.

> [!note] The tokenizer's corpus must match the goal
> If the model has to handle several languages, the tokenizer must be trained on all of them. Otherwise those languages get split into many small pieces, and sequences become longer. Vocabularies of current LLMs are in the order of **hundreds of thousands** of tokens.

> [!info] [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909), Sennrich et al., 2015 · [Video 16:54](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1014s)

### Special tokens

Some tokens do not represent text, but give the model information about the sequence:

- `[UNK]` → unknown, for a piece that is not in the vocabulary (`tedi bear` → `[UNK]` `bear`)
- `[BOS]` → beginning of sequence, tells the model to start generating
- `[EOS]` → end of sequence, the model outputs it when it has finished
- `[PAD]` → padding, brings all sequences in a batch to the same length, since hardware works best with [[Tensor|tensors]] of regular shape

The list is not exhaustive (chat models also mark *user* and *assistant* turns) and the names change between models, e.g. `<|end_of_text|>`.

## 3. Representing Tokens

### One-hot encoding

The naive option is a vector of size $V$, with a `1` at the token's position and `0` everywhere else.

The problem: ==all one-hot vectors are orthogonal, so the dot product between any two different tokens is 0.== `teddy bear` is as far from `soft` as it is from `book`. We want similar tokens to have similar vectors:

![[token_embeddings.png|650]]

These learned vectors are called **embeddings**.

### Word2vec (2013)

==Word2vec learns embeddings through a **proxy task**: a task we do not really care about, but that forces the network to learn something useful.==

![[word2vec_proxy_tasks.png|500]]

- **CBOW** (top) → predict the middle word from its context
- **Skip-gram** (bottom) → predict the context from the middle word

The network is tiny, with one hidden layer. To keep things simple, let's use "predict the next word" as the proxy task:

![[word2vec_network.png|330]]

1. **Input**: one-hot vector of `A`, size $V$
2. **Hidden layer**: a small vector of size $d$, with $d$ much smaller than $V$
3. **Output**: one probability per token (softmax), size $V$
4. **Loss**: compare with the one-hot vector of the true next word, `cute`, using [[Loss Function|cross-entropy]]. Here `cute` received 0.4, so the loss is $-\log(0.4) \approx 0.92$
5. Update the weights, then repeat over the whole corpus

==Once training is finished we throw away the predictions and **keep the hidden layer: that is the embedding**.== The result captures real relationships, for example Paris is to France what Berlin is to Germany.

**Limitations:**
- **Not context-aware** → one fixed vector per word. `bank` is the same in *river bank* and in *going to the bank*
- **Word order does not count** → *the child hugs the teddy bear* and *the teddy bear hugs the child* use exactly the same embeddings

> [!info] [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), Mikolov et al., 2013 · [Video 37:55](https://www.youtube.com/watch?v=114i2Kz-LZA&t=2275s)

### RNNs

==A Recurrent Neural Network reads one token at a time and keeps a **hidden state**, a vector that summarizes the sentence so far.==

![[rnn.png|600]]

At every step, the inputs are the current token **and** the previous hidden state, so word order now matters. But there are two problems:

- **Long-range dependencies** → the whole past is squeezed into a single vector that keeps being overwritten, so distant words get lost. This is tied to the **vanishing gradient** problem: during [[Backpropagation|backpropagation]] the signal shrinks as it travels back through many steps
- **Slow** → step 10 needs the hidden state of step 9, so the computation cannot be parallelized over the sequence

> [!info] [Recurrent Neural Networks cheatsheet](https://stanford.edu/~shervine/teaching/cs-230/cheatsheet-recurrent-neural-networks/), Amidi, 2018 · [Video 48:24](https://www.youtube.com/watch?v=114i2Kz-LZA&t=2904s)

### LSTM (1997)

Long Short-Term Memory adds a second state, the **cell state** $c$, meant to carry information for longer. Gates ($\Gamma$) decide what to forget, what to add and what to output.

![[lstm_cell.png|400]]

It reduces the problem, but does not remove it.

> [!info] [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735), Hochreiter & Schmidhuber, 1997

## 4. Attention

Attention was introduced in **2014** for translation. To produce the next French word, it would help to look directly at the English word being translated, instead of hoping that it survived inside the hidden state.

![[attention_seq2seq.png|700]]

==Attention gives the model **direct connections** to the tokens it has already seen, and lets it learn which ones matter.== To produce `lit` (*reads*), the strongest link goes to `reading`.

> [!info] [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473), Bahdanau et al., 2014 · [Video 55:15](https://www.youtube.com/watch?v=114i2Kz-LZA&t=3315s)

The 2017 paper goes one step further with **self-attention**: we drop the recurrence, and ==the representation of each token is computed as a function of **all the tokens** in the sequence.==

### Query, Key, Value

Each token gets three vectors:

- **Query** ($q$) → what this token is looking for
- **Key** ($k$) → what each token offers, compared with the query
- **Value** ($v$) → the content that is actually passed on

![[query_key_value.png|650]]

Say we want a good representation of `teddy bear`. Its query asks *"what describes me?"*. The key of `cute` matches well, so the value of `cute` gets a large weight in the result.

$$
\text{new representation of } i = \sum_{j} \underbrace{\text{weight}(q_i, k_j)}_{\text{how relevant is } j \text{ to } i} \; v_j
$$

==🟠 The key idea is that attention is a **weighted average of the values**, where the weights depend on how similar the query is to each key.==

**What is V, exactly?** Think of a search on YouTube:

- **Query** → what you type
- **Key** → the title of each video, compared with what you typed
- **Value** → the video itself, what you actually watch

The title is only used to find the video. In the same way, $Q$ and $K$ are only used to decide the weights. ==Q and K decide **how much** to take from each token, V is **what** we take.== The output is made only of values.

### How do we compute Q, K and V?

We start from $X$, the matrix of the embeddings, with one row per token. Then we multiply it by three weight matrices:

$$
Q = XW_Q \qquad K = XW_K \qquad V = XW_V
$$

There are two kinds of matrices here, and it is easy to mix them up:

| Matrices | Where they come from | When they change |
| -------- | -------------------- | ---------------- |
| $W_Q$, $W_K$, $W_V$ | **Learned**: they are weights, like those of any other layer | Only during training. Then they are fixed, and the same for all tokens and sentences |
| $Q$, $K$, $V$ | **Computed**: embeddings × weights | Every time, because each sentence has a different $X$ |

**How are the weights learned?** Nobody chooses them. They follow the usual training loop:

1. Start with random numbers
2. The model predicts the next token
3. The [[Loss Function|loss]] measures how wrong the prediction is
4. [[Backpropagation]] tells how to change every weight, including $W_Q$, $W_K$ and $W_V$
5. The optimizer updates them, and we repeat

If looking at `cute` helps to predict better, training pushes $W_Q$ and $W_K$ to make the query of `teddy bear` and the key of `cute` more similar. ==Nobody tells the model that nouns should look for adjectives: it discovers it because it reduces the loss.==

**Why three different matrices?** Because ==what a token is looking for is not what it offers.== `teddy bear` looks for a description, but what it offers to the others is an object. If we compared the embeddings directly ($XX^T$), each token would simply match the tokens similar to itself.

### The formula

With matrices we compute everything for all the tokens at once.

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Reading it from the inside out:

1. $QK^T$ → an $n \times n$ matrix: the cell $(i, j)$ is the dot product between query $i$ and key $j$
2. $\sqrt{d_k}$ → keeps the scores on a reasonable scale
3. **softmax** → turns each **row** into weights that sum to 1
4. $\times V$ → for each token, the weighted average of all the values

> [!note] Why divide by √dₖ?
> If the components of $q$ and $k$ are independent, with mean 0 and variance 1, their dot product has variance $d_k$. With $d_k = 64$ the scores would have a standard deviation of $\sqrt{64} = 8$. Such large values push the softmax to put almost all the weight on one token, where gradients are close to zero. Dividing by $\sqrt{d_k}$ brings the standard deviation back to 1.

> [!info] [Attention Is All You Need](https://arxiv.org/abs/1706.03762), section 3.2 · [Video 59:58](https://www.youtube.com/watch?v=114i2Kz-LZA&t=3598s) · [Formula derived step by step, 64:52](https://www.youtube.com/watch?v=114i2Kz-LZA&t=3892s)

### Example from the paper

This is what a trained Transformer does with a real sentence:

> *The Law will never be perfect, but **its** application should be just*

To understand `its`, we need to know what it refers to. Let's follow one head:

1. **Query** of `its` → *"what do I refer to?"*
2. **Keys** → the query is compared with the key of every token, and the key of `Law` is the best match
3. **Weights** → after the softmax, `Law` gets about 93%, `application` 3%, and the other tokens almost nothing
4. **Values** → we mix the values with these weights:

```text
new its ≈ 0.93 × V(Law) + 0.03 × V(application) + ...
```

==The starting embedding of *its* is the same in every sentence. After attention, its vector also carries the meaning of *Law*.==

![[attention_its_law.png|600]]

The lines start from `its` and show where it looks. Each color is a different head:

- **Purple** → the head above, almost only on `Law`: what `its` refers to
- **Brown** → split between `application` (about 51%) and `Law` (about 41%): it links the two

The percentages are estimated from the color intensity in the figure.

> [!note] Is the model really asking questions?
> No, the question is our way to read it. For the model, query, key and value are only vectors of 64 numbers, computed with $W_Q$, $W_K$ and $W_V$. What we can really observe are the weights, which are the lines in the figure. Nobody programmed this link: it was learned during training.

> [!info] [Attention Is All You Need](https://arxiv.org/abs/1706.03762), figure 4 (encoder, layer 5 of 6)

In PyTorch:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # n × n
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)  # rows sum to 1
    return weights @ V, weights  # n × d_v

X = torch.randn(10, 512)  # 10 tokens, random embeddings

# The three learned matrices
W_Q = nn.Linear(512, 64, bias=False)
W_K = nn.Linear(512, 64, bias=False)
W_V = nn.Linear(512, 64, bias=False)

Q, K, V = W_Q(X), W_K(X), W_V(X)  # each is 10 × 64
output, weights = scaled_dot_product_attention(Q, K, V)
# output: 10 × 64, weights: 10 × 10
```

This function is already available as `F.scaled_dot_product_attention(Q, K, V)`

### Dimensions

![[attention_dimensions.png|450]]

| Matrix | Shape | Note |
| ------ | ----- | ---- |
| $X$ | $n \times d_{\text{model}}$ | One row per token |
| $W_Q$, $W_K$ | $d_{\text{model}} \times d_k$ | $d_q$ must equal $d_k$, otherwise the dot product is not defined |
| $W_V$ | $d_{\text{model}} \times d_v$ | |
| $QK^T$ | $n \times n$ | Every token against every token |
| Output | $n \times d_v$ | Same shape as $V$ |

### Multi-head attention

Instead of computing attention once, we do it $h$ times **in parallel**, each time with its own $W_Q$, $W_K$, $W_V$. Then we concatenate the results and use a last matrix $W_O$ to go back to size $d_{\text{model}}$.

![[scaled_dot_product_multi_head.png|600]]

==Each head can learn a different kind of relationship between tokens, like the multiple filters of a convolutional layer.==

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, h=8):
        super().__init__()
        self.h, self.d_k = h, d_model // h  # 512 / 8 = 64
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, x):
        # (B, n, d_model) → (B, h, n, d_k)
        B, n, _ = x.shape
        return x.view(B, n, self.h, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        Q = self.split_heads(self.W_Q(query))
        K = self.split_heads(self.W_K(key))
        V = self.split_heads(self.W_V(value))
        out, _ = scaled_dot_product_attention(Q, K, V, mask)
        B, _, n, _ = out.shape
        # Concatenate the h heads
        out = out.transpose(1, 2).reshape(B, n, -1)
        return self.W_O(out)
```

- `W_Q` holds the projections of all 8 heads in one matrix, and `split_heads` separates them
- Input and output have the same shape, so layers can be stacked one on top of the other

## 5. Transformer Architecture

The original Transformer was built for **machine translation** and has two parts:

- **Encoder** (left) → computes meaningful representations of the source text
- **Decoder** (right) → uses them to generate the translation, one token at a time

![[transformer_architecture.png|420]]

> [!info] [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017 · [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/), Harvard NLP (the paper line by line in PyTorch) · [Video 70:39](https://www.youtube.com/watch?v=114i2Kz-LZA&t=4239s)

### Input: token + position

Each token is looked up in a table of learned embeddings, of size $V \times d_{\text{model}}$. But in self-attention every token is connected directly to all the others, so ==**the model has lost the word order**. We put it back by adding a **position embedding** to each token embedding.==

There are two ways to get it:

- **Learned** → one trainable vector per position. Natural, but if we trained with up to 500 positions, we have nothing for token 501
- **Hardcoded** → sines and cosines of different frequencies, defined for any position:

$$
PE_{(pos,\,2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right) \qquad PE_{(pos,\,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

Think of a **clock**: the hour, minute and second hands turn at different speeds, and together they identify the exact time. Here each pair of dimensions is a hand, and together they identify the position.

![[positional_encoding.png|600]]

On the right we can see a useful property: ==positions close to each other have similar vectors (high dot product), distant ones do not.==

> [!info] [Transformer Architecture: The Positional Encoding](https://kazemnejad.com/blog/transformer_architecture_positional_encoding/), Kazemnejad, 2019

### Encoder

A block with two layers, repeated $N$ times:

1. **Self-attention** → each token looks at all the tokens of the source sentence
2. **Feed-forward network (FFN)** → applied to each token separately. It expands the vector from $d_{\text{model}}$ to a larger $d_{FF}$, applies a [[Activation Functions|nonlinear activation]], then goes back to $d_{\text{model}}$

The output is one **context-aware** vector per token.

### Decoder

A block with three layers, also repeated $N$ times:

1. **Masked self-attention** → each token looks at itself and at the tokens generated before it
2. **Cross-attention** → connects the translation with the source text
3. **Feed-forward network** → same as in the encoder

The three attention layers use the same formula. What changes is where Q, K and V come from:

| Layer | Query | Key and Value | Can look at |
| ----- | ----- | ------------- | ----------- |
| Encoder self-attention | Source | Source | Whole source |
| Decoder masked self-attention | Translation | Translation | Itself and previous tokens |
| **Cross-attention** | **Translation** | **Encoder output** | Whole source |

==In cross-attention the query comes from the decoder, while keys and values come from the encoder.== The token being generated is asking *"which source words are useful to me now?"*. Every decoder block receives the output of the **last** encoder block.

### Output

A linear layer projects the decoder's vector from $d_{\text{model}}$ to $V$, and a softmax turns it into one probability per token. ==Generating text is therefore a **classification problem**, where the classes are the tokens of the vocabulary.==

> [!note] Two different uses of softmax
> Inside attention, softmax gives weights over the **tokens of the sequence**. At the end of the decoder, it gives probabilities over the **vocabulary**.

### Original hyperparameters

| Symbol | Meaning | Base model in the paper |
| ------ | ------- | ----------------------- |
| $N$ | Stacked blocks, in both encoder and decoder | 6 |
| $d_{\text{model}}$ | Embedding size | 512 |
| $h$ | Attention heads | 8 |
| $d_k = d_v$ | Size per head | 64 |
| $d_{FF}$ | Hidden size of the FFN | 2048 |
<br>

## 6. Training Tricks

### Masking

During training we already have the full translation, and we predict all its tokens in parallel. Without a mask, the decoder could simply look at the next word and copy it.

![[causal_mask.png|220]]

Each row is a token, and yellow marks what it is allowed to see. ==The scores of future tokens are set to minus infinity before the softmax, so their weight becomes 0.== For this reason it is also called **causal** self-attention.

```python
n = 10
mask = torch.tril(torch.ones(n, n))  # lower triangle
_, weights = scaled_dot_product_attention(Q, K, V, mask)
```

### Residual connections (the "Add")

The output of a layer is $x + f(x)$ instead of just $f(x)$. ==The layer **adjusts** its input rather than replacing it.== The idea comes from [[ResNet]], and helps gradients flow through deep networks.

![[residual_connection.png|320]]

> [!info] [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), He et al., 2015 · [Video 82:17](https://www.youtube.com/watch?v=114i2Kz-LZA&t=4937s)

### Layer normalization (the "Norm")

Normalizes the activations of each token over its features. It keeps values on a consistent scale between layers, for faster and more stable convergence. Unlike [[Regularization|batch normalization]], it does not depend on the other examples in the batch.

In the original paper, each layer is therefore:

```text
output = LayerNorm(x + Layer(x))
```

> [!info] [Layer Normalization](https://arxiv.org/abs/1607.06450), Ba et al., 2016

### Dropout

Randomly turns off some units during training, so the model does not rely too much on a few features and generalizes better (see [[Regularization]]). The original Transformer uses a rate of 0.1.

> [!info] [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf), Srivastava et al., 2014

### Label smoothing

After *"what a nice ..."*, the word `day` is right, but `class` and `evening` are valid too. Asking for 100% on `day` makes the model overconfident. ==Label smoothing gives the correct token a little less than 100%, and spreads the rest over the vocabulary.==

$$
q'(k) = (1-\epsilon)\,\delta_{k,y} + \epsilon\, u(k)
$$

Where:
- $\delta_{k,y}$ = 1 for the correct token $y$, 0 for all the others
- $u(k)$ = uniform distribution, $1/V$ for each token
- $\epsilon$ = amount of smoothing, 0.1 in the paper

It reduces overfitting, and improves accuracy and **BLEU**, a common metric for translation.

> [!info] [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567), Szegedy et al., 2015

## 7. End-to-End Example

Let's put everything together and translate `A cute teddy bear is reading.`

==The **encoder** reads the whole sentence once. The **decoder** then writes the translation, one token at a time.==

### The encoder reads

| Step | What happens | Result |
| ---- | ------------ | ------ |
| 1. Tokenize | `[BOS]` `A` `cute` `teddy bear` `is` `reading` `.` `[EOS]` | 8 tokens |
| 2. Embed | Each token becomes a vector, and we add its position | 8 × 512 |
| 3. Self-attention | Tokens exchange information: `teddy bear` learns that it is `cute` | 8 × 512 |
| 4. Feed-forward | Each vector is processed on its own | 8 × 512 |
| 5. Repeat | Steps 3 and 4, for 6 blocks in total | 8 × 512 |

==The shape never changes: 8 tokens in, 8 vectors out. What changes is the content, because each vector now also knows its context.==

These 8 vectors are all that the decoder sees of the English sentence.

### The decoder writes

Say it has already written `Un`, and it has to find the next token. Its input is `[BOS]` `Un`:

1. **Masked self-attention** → *"what have I written so far?"* `Un` looks at `[BOS]` and at itself
2. **Cross-attention** → *"what should I translate now?"* The query comes from `Un`, while keys and values come from the 8 encoder vectors. The best match should be `teddy bear`
3. **Feed-forward** → processes the result, and the 3 steps are repeated for 6 blocks
4. **Linear + softmax** → takes the vector of the last token, `Un`, and gives a probability to every token of the vocabulary
5. **Pick** → the most likely token is `ours en peluche`

Then we add the new token to the input, and start again:

| Round | Decoder input | Next token |
| ----- | ------------- | ---------- |
| 1 | `[BOS]` | `Un` |
| 2 | `[BOS]` `Un` | `ours en peluche` |
| 3 | `[BOS]` `Un` `ours en peluche` | `mignon` |
| 4 | `[BOS]` `Un` `ours en peluche` `mignon` | `lit` |
| 5 | `[BOS]` `Un` `ours en peluche` `mignon` `lit` | `[EOS]` → stop |

==This is called **autoregressive** generation: each predicted token becomes part of the input for the next one.==

The order is not the same as in English: *cute teddy bear* becomes *ours en peluche mignon*. This works because cross-attention can look at any word of the source, not only at the next one.

### What changes during training?

During training we already know the correct translation, so there is no need to go one token at a time. The decoder receives the whole bottom row, and predicts the whole top row in one pass:

![[transformer_decoding.png|550]]

Each token has to predict the one that follows it: `[BOS]` → `Un`, `Un` → `ours en peluche`, and so on. This is why we need the mask: without it, `Un` could simply look at the next token and copy it.

> [!info] [Video 87:28](https://www.youtube.com/watch?v=114i2Kz-LZA&t=5248s)

## 8. What Really Matters?

If we boil the Transformer down, two components do most of the work:

- **Attention** → lets tokens exchange information
- **Feed-forward network** → holds the largest share of the parameters (about 2/3 of each encoder block), so most of the learning capacity

The rest are tricks that help training, plus of course the **quality of the data**. Modern LLMs drop many of these pieces and keep repeating a smaller set of them.

### Key takeaways

- **Tokenization** decides the units, and subword (BPE) is the standard. It is a trade-off between vocabulary size and sequence length
- **Word2vec** gives meaningful but fixed vectors. **RNNs** add order, but forget and are slow
- **Self-attention** is a weighted average of values, with weights given by query-key similarity
- Attention alone ignores order, so we add **position embeddings**
- The **encoder** understands, the **decoder** generates, and **cross-attention** connects them
- Text generation is next-token classification, repeated until `[EOS]`

Look next: [[Lecture 2 - Large Language Models]]
