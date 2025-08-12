import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from dataclasses import dataclass, field
from typing import Dict
from enum import Enum

# ===================================================================
# 1. ENUMS FOR TYPE SAFETY
# ===================================================================


class EncoderType(str, Enum):
    """Defines the type of encoder to use in the model."""

    AXIAL = "axial"
    FULL = "full"


class AxialAttentionType(str, Enum):
    """Defines the type of attention for the axial encoder."""

    LINEAR = "linear"
    FULL = "full"


class DecodeAcrossType(str, Enum):
    """Defines how the decoder attends to the encoder's output."""

    NONE = "none"
    ROWS = "rows"
    COLS = "cols"
    BOTH = "both"
    ELEMENTS = "elements"


# ===================================================================
# 2. CONFIGURATION DATACLASSES
# ===================================================================


@dataclass
class ModelConfig:
    """Configuration for the ObjectMatrixTransformer model architecture."""

    initialization_seed: int = 42
    element_input_dim: int = 1
    row_feature_dim: int = 0
    col_feature_dim: int = 0
    embed_dim: int = 128
    num_heads_encoder: int = 16
    num_heads_decoder: int = 4
    num_encoder_layers: int = 5
    num_decoder_layers: int = 2
    num_objects: int = 6
    dim_feedforward_encoder: int = 128
    dim_feedforward_decoder: int = 64
    dropout: float = 0.2
    decode_across: DecodeAcrossType = DecodeAcrossType.NONE
    encoder_type: EncoderType = EncoderType.AXIAL
    axial_attention_type: AxialAttentionType = AxialAttentionType.LINEAR
    output_dim_global: int = 1
    output_dim_row: int = 1
    output_dim_col: int = 1



@dataclass
class LossWeightsConfig:
    """Configuration for the weights of different loss components."""
    p: float = 1.0
    z: float = 1.0
    a: float = 0.


@dataclass
class TrainingConfig:
    """Configuration for the training loop and hyperparameters."""

    seed: int = 42
    learning_rate: float = 3e-4
    batch_size: int = 256
    device: str = "cuda:0"
    num_desired_steps: int = 4000
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    train_slice: slice = slice(None, None, None)
    val_slice: slice = slice(None, None, None)
    test_slice: slice = slice(None, None, None)
    P_scale: float = 1.0
    A_scale: float = 1.0
    Z_scale: float = 1.0
    P_class_cutoff: float = 0.


@dataclass
class SurrogateConfig:
    """Top-level configuration for the entire experiment."""

    simulation: str
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_folder: str = "surrogates/test"


class MatrixFeatureEmbedder(nn.Module):
    """
    Embeds matrix elements, row features, and column features into a common dimension.

    For each element at position (r, c), the final embedding is the sum of:
    1. The projected embedding of the element itself.
    2. The projected embedding of the features for row r.
    3. The projected embedding of the features for column c.
    """

    def __init__(self, element_input_dim, row_input_dim, col_input_dim, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

        # Create linear layers for each feature type.
        # If a feature dimension is 0 or None, it won't be used.
        self.element_embedding = (
            nn.Linear(element_input_dim, embed_dim) if element_input_dim > 0 else None
        )
        self.row_embedding = nn.Linear(row_input_dim, embed_dim) if row_input_dim > 0 else None
        self.col_embedding = nn.Linear(col_input_dim, embed_dim) if col_input_dim > 0 else None

    def forward(self, x_elements, x_rows=None, x_cols=None):
        """
        Args:
            x_elements (torch.Tensor): The main matrix tensor.
                                       Shape: (B, R, C, I_element)
            x_rows (torch.Tensor, optional): Features for each row.
                                              Shape: (B, R, I_row). Defaults to None.
            x_cols (torch.Tensor, optional): Features for each column.
                                              Shape: (B, C, I_col). Defaults to None.
        Returns:
            torch.Tensor: Combined and flattened embeddings. Shape: (B, R*C, D_embed)
            int: Number of rows (R).
            int: Number of columns (C).
        """
        B, R, C, _ = x_elements.shape

        # 1. Embed the element features
        if self.element_embedding:
            # emb_elements has shape (B, R, C, D_embed)
            emb_elements = self.element_embedding(x_elements)
        else:
            emb_elements = torch.zeros(B, R, C, self.embed_dim, device=x_elements.device)

        # 2. Embed the row features and broadcast
        if self.row_embedding and x_rows is not None:
            # emb_rows has shape (B, R, D_embed)
            emb_rows = self.row_embedding(x_rows)
            # Broadcast to (B, R, C, D_embed) by adding a 'C' dimension
            emb_rows = emb_rows.unsqueeze(2).expand(-1, -1, C, -1)
        else:
            emb_rows = torch.zeros_like(emb_elements)

        # 3. Embed the column features and broadcast
        if self.col_embedding and x_cols is not None:
            # emb_cols has shape (B, C, D_embed)
            emb_cols = self.col_embedding(x_cols)
            # Broadcast to (B, R, C, D_embed) by adding an 'R' dimension
            emb_cols = emb_cols.unsqueeze(1).expand(-1, R, -1, -1)
        else:
            emb_cols = torch.zeros_like(emb_elements)

        # 4. Combine the embeddings by summation
        combined_emb = emb_elements + emb_rows + emb_cols

        # 5. Flatten for the transformer encoder
        # Output shape: (B, R*C, D_embed)
        flat_emb = rearrange(combined_emb, "b r c d -> b (r c) d")

        return flat_emb, R, C


# --- Existing LinearAttention ---
class LinearAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, hidden_multiplier=3):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        if self.head_dim * nhead != self.d_model:
            raise ValueError("embed_dim must be divisible by nhead")
        self.qkv_proj = nn.Linear(d_model, d_model * hidden_multiplier)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.hidden_multiplier = hidden_multiplier

    def forward(self, query, key, value, need_weights=False, attn_mask=None):
        B, N, D = query.shape
        q, k, v = self.qkv_proj(query).chunk(self.hidden_multiplier, dim=-1)
        q = rearrange(q, "b n (h d) -> b h n d", h=self.nhead)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.nhead)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.nhead)
        q_prime = F.softmax(q, dim=-1)
        k_prime = F.softmax(k, dim=-2)  # Corrected dim for K' feature map
        context = torch.einsum("b h n d, b h n e -> b h d e", k_prime, v)
        out = torch.einsum("b h n d, b h d e -> b h n e", q_prime, context)
        out = rearrange(out, "b h n d -> b n (h d)")
        out = self.out_proj(out)
        out = self.dropout(out)
        return out, None


# --- RelativeAttentionBias2D (Needed for Full Attention) ---
class RelativeAttentionBias2D(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.bias_self = nn.Parameter(torch.randn(1, num_heads, 1, 1))
        self.bias_row = nn.Parameter(torch.randn(1, num_heads, 1, 1))
        self.bias_col = nn.Parameter(torch.randn(1, num_heads, 1, 1))
        self.bias_diff = nn.Parameter(torch.randn(1, num_heads, 1, 1))

    def get_bias(self, R, C, device):
        N = R * C
        rows_idx = torch.arange(R, device=device)
        cols_idx = torch.arange(C, device=device)
        coords = torch.stack(torch.meshgrid(rows_idx, cols_idx, indexing="ij"), dim=-1)
        coords_flat = coords.view(N, 2)
        rel_coords = coords_flat[:, None, :] - coords_flat[None, :, :]
        same_row_mask = rel_coords[:, :, 0] == 0
        same_col_mask = rel_coords[:, :, 1] == 0
        identity_mask = same_row_mask & same_col_mask
        bias_matrix = self.bias_diff.expand(-1, -1, N, N).clone()
        bias_matrix = torch.where(
            same_col_mask & ~identity_mask, self.bias_col.expand(-1, -1, N, N), bias_matrix
        )
        bias_matrix = torch.where(
            same_row_mask & ~identity_mask, self.bias_row.expand(-1, -1, N, N), bias_matrix
        )
        bias_matrix = torch.where(identity_mask, self.bias_self.expand(-1, -1, N, N), bias_matrix)
        return bias_matrix

    def forward(self, R, C):
        return self.get_bias(R, C, self.bias_self.device)


# --- Full Attention Encoder Layer (Standard Transformer Encoder Layer) ---
class FullAttentionEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.gelu if activation == "gelu" else F.relu

    def forward(self, src, attn_bias=None):  # attn_bias for relative pos with same row/col
        src_norm = self.norm1(src)
        attn_output, _ = self.self_attn(
            src_norm,
            src_norm,
            src_norm,
            attn_mask=attn_bias,
            need_weights=False,
        )
        src = src + self.dropout1(attn_output)
        src_norm = self.norm2(src)
        ff_output = self.linear2(self.dropout(self.activation(self.linear1(src_norm))))
        src = src + self.dropout2(ff_output)
        return src


# --- Axial Transformer Encoder Layer (using nn.MultiheadAttention for "full" axial) ---
class AxialTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="gelu",
        attention_type="full",
    ):  # attention_type is for the axial steps
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.attention_type = attention_type  # This refers to attention *within* an axis

        if attention_type == "full":  # Use standard quadratic attention for axial steps
            AttentionModule = nn.MultiheadAttention
            attn_kwargs_row = {"batch_first": True, "dropout": dropout}
            attn_kwargs_col = {"batch_first": True, "dropout": dropout}
        elif attention_type == "linear":  # Use LinearAttention for axial steps
            AttentionModule = LinearAttention
            attn_kwargs_row = {"dropout": dropout}  # LinearAttention is batch_first by default
            attn_kwargs_col = {"dropout": dropout}
        else:
            raise ValueError(
                f"Unknown attention_type: {attention_type}. Choose 'full' or 'linear'."
            )

        self.row_attn = AttentionModule(d_model, nhead, **attn_kwargs_row)
        self.dropout_row = nn.Dropout(dropout)
        self.norm_row = nn.LayerNorm(d_model)

        self.col_attn = AttentionModule(d_model, nhead, **attn_kwargs_col)
        self.dropout_col = nn.Dropout(dropout)
        self.norm_col = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout_ffn1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout_ffn2 = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.activation = F.gelu if activation == "gelu" else F.relu

    def forward(self, src, R, C):
        B, N, D = src.shape
        if N != R * C:
            raise ValueError(f"Input sequence length N ({N}) does not match R*C ({R*C})")

        res_row = src
        src_norm_row = self.norm_row(src)
        src_rows = rearrange(src_norm_row, "b (r c) d -> (b r) c d", r=R, c=C)

        row_attn_output, _ = self.row_attn(
            src_rows,
            src_rows,
            src_rows,
            need_weights=False,
        )
        row_attn_output = rearrange(row_attn_output, "(b r) c d -> b (r c) d", b=B, r=R, c=C)
        src = res_row + self.dropout_row(row_attn_output)

        res_col = src
        src_norm_col = self.norm_col(src)
        src_cols = rearrange(src_norm_col, "b (r c) d -> (b c) r d", r=R, c=C)
        col_attn_output, _ = self.col_attn(
            src_cols,
            src_cols,
            src_cols,
            need_weights=False,
        )
        col_attn_output = rearrange(col_attn_output, "(b c) r d -> b (r c) d", b=B, c=C)
        src = res_col + self.dropout_col(col_attn_output)

        res_ffn = src
        src_norm_ffn = self.norm_ffn(src)
        ffn_output = self.linear2(self.dropout_ffn1(self.activation(self.linear1(src_norm_ffn))))
        src = res_ffn + self.dropout_ffn2(ffn_output)
        return src


# --- Main Model: ObjectMatrixTransformer (MODIFIED) ---
class ObjectMatrixTransformer(nn.Module):
    def __init__(
        self,
        element_input_dim,
        embed_dim,
        output_dim_global,
        output_dim_row,
        output_dim_col,
        row_feature_dim=0,
        col_feature_dim=0,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dim_feedforward_encoder=2048,
        dim_feedforward_decoder=2048,
        num_heads_decoder=8,
        num_heads_encoder=8,
        dropout=0.1,
        num_objects=2,
        decode_across="none",
        encoder_type="axial",
        axial_attention_type="full",
        P_scale = 1.,
        A_scale = 1.,
        Z_scale = 1.,
        initialization_seed=42,
    ):
        super().__init__()

        # Set the random seed for reproducibility
        torch.manual_seed(initialization_seed)

        self.embed_dim = embed_dim
        self.num_objects = num_objects
        self.num_heads_encoder = num_heads_encoder
        self.num_heads_decoder = num_heads_decoder
        self.encoder_type = encoder_type
        self.decode_across = decode_across

        # 1. Embedder (MODIFIED)
        self.embedder = MatrixFeatureEmbedder(
            element_input_dim=element_input_dim,
            row_input_dim=row_feature_dim,
            col_input_dim=col_feature_dim,
            embed_dim=embed_dim,
        )

        # --- The rest of the __init__ method is UNCHANGED ---
        # 2. Encoder
        if self.encoder_type == "axial":
            self.encoder_layers = nn.ModuleList(
                [
                    AxialTransformerEncoderLayer(
                        embed_dim,
                        self.num_heads_encoder,
                        dim_feedforward_encoder,
                        dropout,
                        attention_type=axial_attention_type,
                    )
                    for _ in range(num_encoder_layers)
                ]
            )
            self.relative_bias_2d = None  # Not used for axial
        elif self.encoder_type == "full":
            self.encoder_layers = nn.ModuleList(
                [
                    FullAttentionEncoderLayer(
                        embed_dim, self.num_heads_encoder, dim_feedforward_encoder, dropout
                    )
                    for _ in range(num_encoder_layers)
                ]
            )
            self.relative_bias_2d = RelativeAttentionBias2D(self.num_heads_encoder)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}. Choose 'axial' or 'full'.")

        # 3. Object Queries
        self.object_queries = nn.Parameter(torch.randn(1, num_objects, embed_dim))

        # 4. Decoder Part
        self.decoder_layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=embed_dim,
                    nhead=self.num_heads_decoder,
                    dim_feedforward=dim_feedforward_decoder,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                )
                for _ in range(num_decoder_layers)
            ]
        )

        # 5. Prediction Heads
        self.global_head = nn.Sequential(
            nn.Linear(embed_dim, 20),
            nn.ReLU(),
            nn.Linear(20, output_dim_global)
        )

        self.pool_row_base = lambda x, R, C: x.view(-1, R, C, self.embed_dim).mean(dim=2)
        self.pool_col_base = lambda x, R, C: x.view(-1, R, C, self.embed_dim).mean(dim=1)
        self.gamma_row_head = nn.Linear(embed_dim, embed_dim)
        self.beta_row_head = nn.Linear(embed_dim, embed_dim)
        self.gamma_col_head = nn.Linear(embed_dim, embed_dim)
        self.beta_col_head = nn.Linear(embed_dim, embed_dim)
        self.final_row_head = nn.Sequential(
            nn.Linear(embed_dim, 20), nn.ReLU(), nn.Linear(20, output_dim_row)
        )
        self.final_col_head = nn.Sequential(
            nn.Linear(embed_dim, 20), nn.ReLU(), nn.Linear(20, output_dim_col)
        )

        # Layer Norms
        self.norm_memory = nn.LayerNorm(embed_dim)
        self.norm_query = nn.LayerNorm(embed_dim)
        self.norm_row_base = nn.LayerNorm(embed_dim)
        self.norm_col_base = nn.LayerNorm(embed_dim)

        # Scales
        self.P_scale = P_scale
        self.A_scale = A_scale
        self.Z_scale = Z_scale

    def forward(self, X, Xrows=None, Xcols=None):
        memory, R, C = self.embedder(X, Xrows, Xcols)  # (B, N, D)

        batch_size, N, D = memory.shape
        if N == 0:
            dev = self.global_head[-1].weight.device
            pred_global = torch.zeros(batch_size, self.num_objects, device=dev)
            preds_rows = torch.zeros(
                batch_size, self.num_objects, R, self.final_row_head[-1].out_features, device=dev
            )
            preds_cols = torch.zeros(
                batch_size, self.num_objects, C, self.final_col_head[-1].out_features, device=dev
            )
            return pred_global, preds_rows, preds_cols

        attn_bias_for_full_encoder = None

        if self.encoder_type == "axial":
            for layer in self.encoder_layers:
                memory = layer(
                    memory,
                    R,
                    C,
                )
        elif self.encoder_type == "full":
            attn_bias_for_full_encoder = self.relative_bias_2d(R, C)
            attn_bias_for_full_encoder = attn_bias_for_full_encoder.expand(
                batch_size, self.num_heads_encoder, N, N
            )
            attn_bias_for_full_encoder = attn_bias_for_full_encoder.reshape(
                batch_size * self.num_heads_encoder, N, N
            )

            for layer in self.encoder_layers:
                memory = layer(
                    memory,
                    attn_bias=attn_bias_for_full_encoder,
                )

        memory = self.norm_memory(memory)
        row_features_base = self.pool_row_base(memory, R, C)
        col_features_base = self.pool_col_base(memory, R, C)
        row_features_base = self.norm_row_base(row_features_base)
        col_features_base = self.norm_col_base(col_features_base)
        global_features_base = memory.mean(dim=1).unsqueeze(1)

        if self.decode_across == "rows":
            memory_decoder = row_features_base
        elif self.decode_across == "cols":
            memory_decoder = col_features_base
        elif self.decode_across == "both":
            memory_decoder = torch.cat((row_features_base, col_features_base), dim=1)
        elif self.decode_across == "elements":
            memory_decoder = memory
        elif self.decode_across == "none":
            memory_decoder = global_features_base
        else:
            raise ValueError(f"Unknown decode_across type: {self.decode_across}")

        queries = self.object_queries.expand(batch_size, -1, -1)
        decoded_queries = queries

        for layer in self.decoder_layers:
            decoded_queries = layer(
                tgt=decoded_queries,
                memory=memory_decoder,
            )
        decoded_queries = self.norm_query(decoded_queries)

        pred_global = self.global_head(decoded_queries)

        gamma_r = self.gamma_row_head(decoded_queries)
        beta_r = self.beta_row_head(decoded_queries)
        gamma_c = self.gamma_col_head(decoded_queries)
        beta_c = self.beta_col_head(decoded_queries)

        unsqueezed_row_base = row_features_base.unsqueeze(1)
        unsqueezed_col_base = col_features_base.unsqueeze(1)
        unsqueezed_gamma_r = gamma_r.unsqueeze(2)
        unsqueezed_beta_r = beta_r.unsqueeze(2)
        unsqueezed_gamma_c = gamma_c.unsqueeze(2)
        unsqueezed_beta_c = beta_c.unsqueeze(2)

        modulated_rows = unsqueezed_row_base * unsqueezed_gamma_r + unsqueezed_beta_r
        modulated_cols = unsqueezed_col_base * unsqueezed_gamma_c + unsqueezed_beta_c

        preds_rows = self.final_row_head(modulated_rows)
        preds_cols = self.final_col_head(modulated_cols)

        return pred_global, preds_rows, preds_cols


# --- Example Usage (MODIFIED) ---
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    element_input_dim = 4
    row_feature_dim = 16  # NEW: Dimension for row-specific features
    col_feature_dim = 8  # NEW: Dimension for column-specific features
    embed_dim = 64
    num_heads = 8
    num_encoder_layers = 2
    num_decoder_layers = 2
    dim_feedforward = 128
    dropout = 0.1
    num_objects = 2
    output_dim_row = 2
    output_dim_col = 2

    batch_size = 4
    R_val = 5
    C_val = 6

    # Create dummy inputs for all three feature types
    dummy_elements = torch.randn(batch_size, R_val, C_val, element_input_dim).to(device)
    dummy_rows = torch.randn(batch_size, R_val, row_feature_dim).to(device)
    dummy_cols = torch.randn(batch_size, C_val, col_feature_dim).to(device)

    print("\n--- Testing Model with Element, Row, and Column Features ---")
    model_with_features = ObjectMatrixTransformer(
        element_input_dim=element_input_dim,
        row_feature_dim=row_feature_dim,  # NEW
        col_feature_dim=col_feature_dim,  # NEW
        embed_dim=embed_dim,
        num_heads_encoder=num_heads,
        num_heads_decoder=num_heads,
        output_dim_row=output_dim_row,
        output_dim_col=output_dim_col,
        num_encoder_layers=num_encoder_layers,
        dim_feedforward_encoder=dim_feedforward,
        dim_feedforward_decoder=dim_feedforward,
        dropout=dropout,
        num_objects=num_objects,
        num_decoder_layers=num_decoder_layers,
        encoder_type="axial",
        axial_attention_type="full",
    ).to(device)

    # Pass all three tensors to the model
    pred_g, pred_r, pred_c = model_with_features(
        dummy_elements, x_rows=dummy_rows, x_cols=dummy_cols
    )
    print(f"Output Shapes with all features: G={pred_g.shape}, R={pred_r.shape}, C={pred_c.shape}")

    print("\n--- Testing Model with only Element Features (backward compatibility) ---")
    # The model still works even if you don't provide row/col features
    # Note: `input_dim` is now `element_input_dim` in the constructor
    model_elements_only = ObjectMatrixTransformer(
        element_input_dim=element_input_dim,
        row_feature_dim=0,  # Set to 0 to disable
        col_feature_dim=0,  # Set to 0 to disable
        embed_dim=embed_dim,
        num_heads_encoder=num_heads,
        output_dim_row=output_dim_row,
        output_dim_col=output_dim_col,
        encoder_type="full",
    ).to(device)

    pred_g_eo, pred_r_eo, pred_c_eo = model_elements_only(
        dummy_elements,
        x_rows=None,  # Pass None
        x_cols=None,  # Pass None
    )
    print(
        f"Output Shapes with element features only: G={pred_g_eo.shape}, R={pred_r_eo.shape}, C={pred_c_eo.shape}"
    )
