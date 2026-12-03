# Scaled Dot-Product Attention and Transformer Architectures: A Compact Primer

**Authors:** A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, I. Polosukhin (Compact Pedagogical Synthesis)

## Abstract

Sequence transduction models historically relied on recurrent neural networks (RNNs) and convolutional encoders that process tokens sequentially, creating severe bottlenecks for parallelization and long-range credit assignment. This primer synthesizes the Transformer architecture, which dispenses with recurrence entirely in favor of Scaled Dot-Product Attention and Multi-Head Self-Attention. By computing pairwise interactions across all sequence positions in constant path length $O(1)$, Transformers enable massive GPU parallelism and achieve state-of-the-art translation quality on WMT 2014 English-to-German (28.4 BLEU) and English-to-French (41.8 BLEU) benchmarks at a fraction of the training compute required by recurrent baselines.

## 1. Introduction and Motivation

Before self-attention dominated deep learning, sequence-to-sequence tasks such as neural machine translation relied on Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks. Recurrent networks compute a hidden state $h_t$ as a sequential function of the previous hidden state $h_{t-1}$ and the current input token $x_t$.

This sequential dependency introduces two fundamental bottlenecks:

1. **Lack of Parallelization Across Time:** Computing step $t$ must wait for step $t-1$, preventing full utilization of modern matrix-multiplication accelerators during training on long documents.
2. **Long-Range Information Decay:** Signals between two tokens separated by $n$ positions must traverse $O(n)$ sequential operations, amplifying vanishing gradients and making distant syntactic or semantic links difficult to learn.

Self-attention resolves both limitations by directly connecting every pair of tokens in a single parallel matrix operation, reducing maximum path length between any two positions from $O(n)$ to $O(1)$.

## 2. Scaled Dot-Product Attention

Given an input sequence of $n$ token embeddings, linear projection matrices transform each embedding into three vectors: a **Query** ($Q \in \mathbb{R}^{n \times d_k}$), a **Key** ($K \in \mathbb{R}^{n \times d_k}$), and a **Value** ($V \in \mathbb{R}^{n \times d_v}$). Queries represent what information a token is looking for, keys represent what information each token advertises, and values carry the payload aggregated once attention weights are formed.

The compatibility score between all queries and keys is computed via a scaled matrix dot product, normalized through a row-wise softmax, and multiplied by the value matrix:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### Why Scale by $\frac{1}{\sqrt{d_k}}$?

Assume components of $q$ and $k$ are independent zero-mean, unit-variance random variables. Their unscaled dot product $q \cdot k = \sum_{j=1}^{d_k} q_j k_j$ has mean $0$ and variance $d_k$:

$$\text{Var}(q \cdot k) = d_k \implies \text{Var}\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1$$

For large key dimensions such as $d_k = 64$ or $d_k = 128$, unscaled dot products grow large in magnitude, pushing the softmax function into flat saturation regions where gradients approach zero. Dividing by $\sqrt{d_k}$ restores unit variance and keeps gradient flow healthy throughout deep stacks.

From a complexity standpoint, self-attention performs $O(n^2 \cdot d)$ operations per layer compared to $O(n \cdot d^2)$ for recurrent layers. Whenever sequence length $n$ is smaller than representation dimension $d$ (which holds for most sentence-level workloads), self-attention is both faster and drastically more parallelizable.

## 3. Multi-Head Attention and Positional Encoding

A single attention head averages all contextual cues into a single weighted sum, which can blur distinct relationships (such as subject-verb agreement versus coreference resolution). **Multi-Head Attention** runs $h$ parallel attention projections in lower-dimensional subspaces ($d_k = d_v = d_{\text{model}} / h$), allowing the model to attend simultaneously to syntactic, semantic, and positional patterns:

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$

Here $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$, and $W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$ are learned parameter matrices.

### Injecting Order via Sinusoidal Positional Encoding

Because pure self-attention is permutation-equivariant, it has no built-in notion of token order. To inject relative and absolute position information without recurrence, sinusoidal encodings are added directly to the input embeddings:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

Each dimension oscillates at a geometrically spaced wavelength from $2\pi$ to $10000 \cdot 2\pi$, enabling any fixed relative offset $PE_{pos+k}$ to be expressed as a linear transformation of $PE_{pos}$.

## 4. Encoder-Decoder Architecture Pipeline

The full Transformer stacks $N = 6$ identical encoder layers and $N = 6$ identical decoder layers connected via residual connections and Layer Normalization:

1. **Input Tokenization & Embedding:** Discrete source tokens are mapped to dense vectors of dimension $d_{\text{model}} = 512$.
2. **Positional Encoding Injection:** Sinusoidal position vectors are summed with token embeddings.
3. **Encoder Self-Attention Block:** Multi-Head Self-Attention computes global context across all source tokens, followed by a residual connection and LayerNorm ($\text{LayerNorm}(x + \text{Sublayer}(x))$).
4. **Position-Wise Feed-Forward Network (FFN):** Each position independently passes through a two-layer MLP with ReLU activation:
   $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
5. **Masked Decoder Self-Attention:** During autoregressive target generation, future positions are masked with $-\infty$ before softmax to preserve causality.
6. **Encoder-Decoder Cross-Attention:** Decoder queries attend over the final encoder keys and values to align target tokens with source context.
7. **Linear Projection & Softmax Output:** A final linear layer and softmax predict next-token probabilities across the vocabulary.

## 5. Experimental Benchmarks and Practical Takeaways

Evaluated on standard WMT 2014 machine translation benchmarks, Transformers outperform both recurrent and convolutional architectures while drastically cutting training cost:

| Model | WMT14 En-De (BLEU) | WMT14 En-Fr (BLEU) | Training Cost (FLOPs) | Max Path Length |
| :--- | :---: | :---: | :---: | :---: |
| ByteNet (CNN) | 23.75 | - | - | $O(\log_k n)$ |
| GNMT + RL (LSTM) | 24.60 | 39.92 | $2.3 \times 10^{19}$ | $O(n)$ |
| ConvS2S (CNN) | 25.16 | 40.46 | $9.6 \times 10^{18}$ | $O(n/k)$ |
| MoE (LSTM) | 26.03 | 40.56 | $2.0 \times 10^{19}$ | $O(n)$ |
| **Transformer (Base)** | **27.30** | **38.10** | **$3.3 \times 10^{18}$** | **$O(1)$** |
| **Transformer (Big)** | **28.40** | **41.80** | **$2.3 \times 10^{19}$** | **$O(1)$** |

### Limitations and Key Takeaways

- **Quadratic Memory & Compute Scaling:** Standard dense attention scales as $O(n^2)$ with sequence length $n$, motivating sparse, linear, and FlashAttention variants for ultra-long contexts.
- **Data Efficiency Trade-offs:** Without inductive biases like local convolution or recurrence, Transformers benefit strongly from warmup schedules, label smoothing, and large pretraining corpora.
- **Core Insight:** Replacing sequential recurrence with parallel Scaled Dot-Product Attention ($QK^T / \sqrt{d_k}$) and Multi-Head subspaces unlocked the scaling laws behind modern large language models.
