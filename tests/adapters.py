from __future__ import annotations

import os
import math
from collections import Counter
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import regex
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.
    """
    return in_features @ weights.transpose(-1, -2)


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer

    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
    """
    return weights[token_ids]


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
    """
    # Example:
    # If your state dict keys match, you can use `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # You can also manually assign the weights
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    x1 = run_linear(d_in=d_model, d_out=d_ff, weights=w1_weight, in_features=in_features)
    x3 = run_linear(d_in=d_model, d_out=d_ff, weights=w3_weight, in_features=in_features)
    gated = run_silu(x1) * x3
    return run_linear(d_in=d_ff, d_out=d_model, weights=w2_weight, in_features=gated)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... values d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    d_k = Q.shape[-1]
    scale = d_k ** -0.5
    scores = (Q @ K.transpose(-1, -2)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = run_softmax(scores, dim=-1)
    return attn @ V


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    head_dim = d_model // num_heads
    seq_len = in_features.shape[-2]

    q = run_linear(d_in=d_model, d_out=d_model, weights=q_proj_weight, in_features=in_features)
    k = run_linear(d_in=d_model, d_out=d_model, weights=k_proj_weight, in_features=in_features)
    v = run_linear(d_in=d_model, d_out=d_model, weights=v_proj_weight, in_features=in_features)

    q = q.view(*q.shape[:-1], num_heads, head_dim).transpose(-3, -2)
    k = k.view(*k.shape[:-1], num_heads, head_dim).transpose(-3, -2)
    v = v.view(*v.shape[:-1], num_heads, head_dim).transpose(-3, -2)

    causal_mask = torch.ones(seq_len, seq_len, device=in_features.device, dtype=torch.bool).tril()
    attn_out = run_scaled_dot_product_attention(Q=q, K=k, V=v, mask=causal_mask)
    attn_out = attn_out.transpose(-3, -2).contiguous().view(*in_features.shape[:-1], d_model)

    return run_linear(d_in=d_model, d_out=d_model, weights=o_proj_weight, in_features=attn_out)


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    head_dim = d_model // num_heads
    seq_len = in_features.shape[-2]

    if token_positions is None:
        token_positions = torch.arange(seq_len, device=in_features.device)
    token_positions = token_positions.to(in_features.device)

    q = run_linear(d_in=d_model, d_out=d_model, weights=q_proj_weight, in_features=in_features)
    k = run_linear(d_in=d_model, d_out=d_model, weights=k_proj_weight, in_features=in_features)
    v = run_linear(d_in=d_model, d_out=d_model, weights=v_proj_weight, in_features=in_features)

    q = q.view(*q.shape[:-1], num_heads, head_dim).transpose(-3, -2)
    k = k.view(*k.shape[:-1], num_heads, head_dim).transpose(-3, -2)
    v = v.view(*v.shape[:-1], num_heads, head_dim).transpose(-3, -2)

    q = run_rope(
        d_k=head_dim,
        theta=theta,
        max_seq_len=max_seq_len,
        in_query_or_key=q,
        token_positions=token_positions,
    )
    k = run_rope(
        d_k=head_dim,
        theta=theta,
        max_seq_len=max_seq_len,
        in_query_or_key=k,
        token_positions=token_positions,
    )

    causal_mask = torch.ones(seq_len, seq_len, device=in_features.device, dtype=torch.bool).tril()
    attn_out = run_scaled_dot_product_attention(Q=q, K=k, V=v, mask=causal_mask)
    attn_out = attn_out.transpose(-3, -2).contiguous().view(*in_features.shape[:-1], d_model)
    return run_linear(d_in=d_model, d_out=d_model, weights=o_proj_weight, in_features=attn_out)


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    in_dtype = in_query_or_key.dtype
    x = in_query_or_key.float()

    if token_positions.dim() == 1:
        token_positions = token_positions.unsqueeze(0)

    token_positions = token_positions.to(device=x.device)

    half = d_k // 2
    dim_indices = torch.arange(half, device=x.device, dtype=torch.float32)
    freqs = 1.0 / (theta ** (2.0 * dim_indices / d_k))

    angles = token_positions.float().unsqueeze(-1) * freqs
    while angles.dim() < x.dim() - 1:
        angles = angles.unsqueeze(1)

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x_even = x[..., ::2]
    x_odd = x[..., 1::2]

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    out = torch.empty_like(x)
    out[..., ::2] = out_even
    out[..., 1::2] = out_odd
    return out.to(dtype=in_dtype)


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    x = in_features

    ln1 = run_rmsnorm(
        d_model=d_model,
        eps=1e-5,
        weights=weights["ln1.weight"],
        in_features=x,
    )
    attn_out = run_multihead_self_attention_with_rope(
        d_model=d_model,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        theta=theta,
        q_proj_weight=weights["attn.q_proj.weight"],
        k_proj_weight=weights["attn.k_proj.weight"],
        v_proj_weight=weights["attn.v_proj.weight"],
        o_proj_weight=weights["attn.output_proj.weight"],
        in_features=ln1,
    )
    x = x + attn_out

    ln2 = run_rmsnorm(
        d_model=d_model,
        eps=1e-5,
        weights=weights["ln2.weight"],
        in_features=x,
    )
    ffn_out = run_swiglu(
        d_model=d_model,
        d_ff=d_ff,
        w1_weight=weights["ffn.w1.weight"],
        w2_weight=weights["ffn.w2.weight"],
        w3_weight=weights["ffn.w3.weight"],
        in_features=ln2,
    )
    x = x + ffn_out

    return x


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    x = run_embedding(
        vocab_size=vocab_size,
        d_model=d_model,
        weights=weights["token_embeddings.weight"],
        token_ids=in_indices,
    )

    for layer_idx in range(num_layers):
        prefix = f"layers.{layer_idx}."
        block_weights = {
            "attn.q_proj.weight": weights[f"{prefix}attn.q_proj.weight"],
            "attn.k_proj.weight": weights[f"{prefix}attn.k_proj.weight"],
            "attn.v_proj.weight": weights[f"{prefix}attn.v_proj.weight"],
            "attn.output_proj.weight": weights[f"{prefix}attn.output_proj.weight"],
            "ln1.weight": weights[f"{prefix}ln1.weight"],
            "ffn.w1.weight": weights[f"{prefix}ffn.w1.weight"],
            "ffn.w2.weight": weights[f"{prefix}ffn.w2.weight"],
            "ffn.w3.weight": weights[f"{prefix}ffn.w3.weight"],
            "ln2.weight": weights[f"{prefix}ln2.weight"],
        }
        x = run_transformer_block(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            max_seq_len=context_length,
            theta=rope_theta,
            weights=block_weights,
            in_features=x,
        )

    x = run_rmsnorm(
        d_model=d_model,
        eps=1e-5,
        weights=weights["ln_final.weight"],
        in_features=x,
    )

    logits = run_linear(
        d_in=d_model,
        d_out=vocab_size,
        weights=weights["lm_head.weight"],
        in_features=x,
    )
    return logits


def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.
    """
    x = in_features
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return (x / rms) * weights


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    sigmoid = 1.0 / (1.0 + torch.exp(-in_features))
    return in_features * sigmoid


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    data = torch.as_tensor(dataset, dtype=torch.long)
    max_start = data.shape[0] - context_length
    starts = torch.randint(0, max_start, (batch_size,))
    offsets = torch.arange(context_length)

    x = data[starts[:, None] + offsets[None, :]]
    y = data[starts[:, None] + offsets[None, :] + 1]

    return x.to(device), y.to(device)


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    shifted = in_features - torch.max(in_features, dim=dim, keepdim=True).values
    exp = torch.exp(shifted)
    return exp / torch.sum(exp, dim=dim, keepdim=True)


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    shifted = inputs - torch.max(inputs, dim=-1, keepdim=True).values
    log_denom = torch.log(torch.sum(torch.exp(shifted), dim=-1, keepdim=True))
    log_probs = shifted - log_denom

    target_indices = targets.to(inputs.device)
    row_indices = torch.arange(inputs.shape[0], device=inputs.device)
    nll = -log_probs[row_indices, target_indices]
    return torch.mean(nll)


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    params = list(parameters)
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return

    total_norm_sq = torch.zeros((), device=grads[0].device)
    for grad in grads:
        total_norm_sq = total_norm_sq + torch.sum(grad * grad)
    total_norm = torch.sqrt(total_norm_sq)

    clip_coef = max_l2_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for grad in grads:
            grad.mul_(clip_coef)


def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    """
    class AdamW(torch.optim.Optimizer):
        def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
            if lr < 0.0:
                raise ValueError(f"Invalid learning rate: {lr}")
            if eps < 0.0:
                raise ValueError(f"Invalid epsilon value: {eps}")
            if not 0.0 <= betas[0] < 1.0:
                raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
            if not 0.0 <= betas[1] < 1.0:
                raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
            if weight_decay < 0.0:
                raise ValueError(f"Invalid weight_decay value: {weight_decay}")

            defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
            super().__init__(params, defaults)

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for group in self.param_groups:
                lr = group["lr"]
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                weight_decay = group["weight_decay"]

                for param in group["params"]:
                    if param.grad is None:
                        continue

                    grad = param.grad
                    if grad.is_sparse:
                        raise RuntimeError("AdamW does not support sparse gradients")

                    state = self.state[param]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(param)
                        state["exp_avg_sq"] = torch.zeros_like(param)

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    state["step"] += 1
                    step = state["step"]

                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bias_correction1 = 1.0 - beta1**step
                    bias_correction2 = 1.0 - beta2**step

                    param.mul_(1.0 - lr * weight_decay)

                    denom = exp_avg_sq.sqrt() / math.sqrt(bias_correction2)
                    denom = denom.add(eps)
                    step_size = lr / bias_correction1
                    param.addcdiv_(exp_avg, denom, value=-step_size)

            return loss

    return AdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters

    if it > cosine_cycle_iters:
        return min_learning_rate

    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + cosine * (max_learning_rate - min_learning_rate)


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
        },
        out,
    )


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    checkpoint = torch.load(src, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["iteration"])


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """Given a vocabulary, a list of merges, and a list of special tokens,
    return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
        special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
            be split into multiple tokens, and will always be kept as a single token.

    Returns:
        A BPE tokenizer that uses the provided vocab, merges, and special tokens.
    """
    return _BPETokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """
    
    # NEW ADDED
    with open(input_path, encoding="utf-8") as f:
        text = f.read()

    pretoken_counts: Counter[tuple[bytes, ...]] = Counter()

    special_pattern = None
    if special_tokens:
        sorted_specials = sorted(set(special_tokens), key=lambda x: (-len(x), x))
        special_pattern = regex.compile("|".join(regex.escape(token) for token in sorted_specials))

    if special_pattern is None:
        for pretoken in _GPT2_PRETOKEN_PATTERN.findall(text):
            pretoken_bytes = pretoken.encode("utf-8")
            tokenized_pretoken = tuple(bytes([b]) for b in pretoken_bytes)
            pretoken_counts[tokenized_pretoken] += 1
    else:
        cursor = 0
        for match in special_pattern.finditer(text):
            if match.start() > cursor:
                for pretoken in _GPT2_PRETOKEN_PATTERN.findall(text[cursor : match.start()]):
                    pretoken_bytes = pretoken.encode("utf-8")
                    tokenized_pretoken = tuple(bytes([b]) for b in pretoken_bytes)
                    pretoken_counts[tokenized_pretoken] += 1

            special_bytes = match.group(0).encode("utf-8")
            pretoken_counts[(special_bytes,)] += 1
            cursor = match.end()

        if cursor < len(text):
            for pretoken in _GPT2_PRETOKEN_PATTERN.findall(text[cursor:]):
                pretoken_bytes = pretoken.encode("utf-8")
                tokenized_pretoken = tuple(bytes([b]) for b in pretoken_bytes)
                pretoken_counts[tokenized_pretoken] += 1

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    vocab_values = set(vocab.values())
    next_token_id = 256
    for token in special_tokens:
        token_bytes = token.encode("utf-8")
        if token_bytes not in vocab_values:
            vocab[next_token_id] = token_bytes
            vocab_values.add(token_bytes)
            next_token_id += 1

    def get_word_pair_counter(word: tuple[bytes, ...]) -> Counter[tuple[bytes, bytes]]:
        return Counter(zip(word, word[1:]))

    word_pair_templates: dict[tuple[bytes, ...], Counter[tuple[bytes, bytes]]] = {
        word: get_word_pair_counter(word) for word in pretoken_counts
    }
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = {}
    for word, freq in pretoken_counts.items():
        for pair, pair_count in word_pair_templates[word].items():
            pair_counts[pair] += pair_count * freq
            pair_to_words.setdefault(pair, set()).add(word)

    merges: list[tuple[bytes, bytes]] = []
    num_merges_to_add = max(0, vocab_size - len(vocab))

    while len(merges) < num_merges_to_add and pair_counts:
        best_pair = max(pair_counts.items(), key=lambda x: (x[1], x[0]))[0]
        merges.append(best_pair)

        merged_token = best_pair[0] + best_pair[1]
        if merged_token not in vocab_values:
            vocab[next_token_id] = merged_token
            vocab_values.add(merged_token)
            next_token_id += 1

        affected_words = list(pair_to_words.get(best_pair, set()))
        if not affected_words:
            pair_counts.pop(best_pair, None)
            continue

        merged_word_counts: Counter[tuple[bytes, ...]] = Counter()
        left, right = best_pair

        for word in affected_words:
            freq = pretoken_counts.pop(word, 0)
            if freq == 0:
                continue

            for pair, pair_count in word_pair_templates[word].items():
                updated = pair_counts[pair] - (pair_count * freq)
                if updated > 0:
                    pair_counts[pair] = updated
                else:
                    pair_counts.pop(pair, None)

                words_for_pair = pair_to_words.get(pair)
                if words_for_pair is not None:
                    words_for_pair.discard(word)
                    if not words_for_pair:
                        pair_to_words.pop(pair, None)

            i = 0
            new_word: list[bytes] = []
            while i < len(word):
                if i < len(word) - 1 and word[i] == left and word[i + 1] == right:
                    new_word.append(merged_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            merged_word_counts[tuple(new_word)] += freq

        for new_word, add_freq in merged_word_counts.items():
            previous_freq = pretoken_counts.get(new_word, 0)
            pretoken_counts[new_word] = previous_freq + add_freq

            if new_word not in word_pair_templates:
                word_pair_templates[new_word] = get_word_pair_counter(new_word)

            if previous_freq == 0:
                for pair in word_pair_templates[new_word]:
                    pair_to_words.setdefault(pair, set()).add(new_word)

            for pair, pair_count in word_pair_templates[new_word].items():
                pair_counts[pair] += pair_count * add_freq

    return vocab, merges


_GPT2_PRETOKEN_PATTERN = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


class _BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None,
    ) -> None:
        self.id_to_token = dict(vocab)
        self.token_to_id = {token: token_id for token_id, token in self.id_to_token.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

        self.special_tokens = special_tokens or []
        self.special_to_id: dict[str, int] = {}
        for token in self.special_tokens:
            token_id = self.token_to_id.get(token.encode("utf-8"))
            if token_id is not None:
                self.special_to_id[token] = token_id

        self._word_cache: dict[bytes, list[int]] = {}

        if self.special_tokens:
            sorted_specials = sorted(set(self.special_tokens), key=lambda x: (-len(x), x))
            pattern = "|".join(regex.escape(token) for token in sorted_specials)
            self._special_pattern = regex.compile(pattern)
        else:
            self._special_pattern = None

    def _split_by_special_tokens(self, text: str) -> list[tuple[str, bool]]:
        if self._special_pattern is None:
            return [(text, False)]

        pieces: list[tuple[str, bool]] = []
        last_index = 0
        for match in self._special_pattern.finditer(text):
            if match.start() > last_index:
                pieces.append((text[last_index : match.start()], False))
            pieces.append((match.group(0), True))
            last_index = match.end()

        if last_index < len(text):
            pieces.append((text[last_index:], False))

        return pieces

    def _merge_word_bytes(self, word_bytes: bytes) -> list[bytes]:
        if not word_bytes:
            return []

        tokens: list[bytes] = [bytes([b]) for b in word_bytes]
        if len(tokens) == 1:
            return tokens

        while len(tokens) > 1:
            best_rank: int | None = None
            best_pair: tuple[bytes, bytes] | None = None

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is None:
                    continue
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            merged_token = best_pair[0] + best_pair[1]
            merged_tokens: list[bytes] = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == best_pair[0] and tokens[i + 1] == best_pair[1]:
                    merged_tokens.append(merged_token)
                    i += 2
                else:
                    merged_tokens.append(tokens[i])
                    i += 1
            tokens = merged_tokens

        return tokens

    def _encode_non_special_text(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for pretoken in _GPT2_PRETOKEN_PATTERN.findall(text):
            pretoken_bytes = pretoken.encode("utf-8")
            cached = self._word_cache.get(pretoken_bytes)
            if cached is None:
                merged = self._merge_word_bytes(pretoken_bytes)
                cached = [self.token_to_id[token] for token in merged]
                self._word_cache[pretoken_bytes] = cached
            token_ids.extend(cached)
        return token_ids

    def encode(self, text: str) -> list[int]:
        token_ids: list[int] = []
        for piece, is_special in self._split_by_special_tokens(text):
            if not piece:
                continue
            if is_special:
                token_ids.append(self.special_to_id[piece])
            else:
                token_ids.extend(self._encode_non_special_text(piece))
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        decoded = bytearray()
        for token_id in token_ids:
            decoded.extend(self.id_to_token[token_id])
        return decoded.decode("utf-8", errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        for chunk in iterable:
            yield from self.encode(chunk)
