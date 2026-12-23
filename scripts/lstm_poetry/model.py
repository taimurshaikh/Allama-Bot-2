"""Character-level LSTM language model for Urdu poetry (v0 baseline)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


HiddenState = Tuple[torch.Tensor, torch.Tensor]


class CharLSTM(nn.Module):
    """Embedding → multi-layer LSTM → dropout → linear vocab head.

    Softmax is applied inside ``CrossEntropyLoss`` / sampling, not here.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_size: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        """Initialize the CharLSTM.

        Args:
            vocab_size: Vocabulary size.
            embedding_dim: Character embedding width.
            hidden_size: LSTM hidden/cell size.
            num_layers: Stacked LSTM layers.
            dropout: Dropout between LSTM layers and before the output head.
            pad_id: Embedding padding index.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_p = dropout
        self.pad_id = pad_id

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=pad_id
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)
        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal LSTM + modest embedding/linear init (RNN best practice)."""
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        if self.embedding.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.embedding.padding_idx].zero_()

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                # Forget-gate bias → 1 helps early retention (standard LSTM trick).
                hidden = param.shape[0] // 4
                param.data[hidden : 2 * hidden].fill_(1.0)

        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> HiddenState:
        """Return zero ``(h0, c0)`` for a fresh sequence."""
        shape = (self.num_layers, batch_size, self.hidden_size)
        h0 = torch.zeros(shape, device=device)
        c0 = torch.zeros(shape, device=device)
        return h0, c0

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[HiddenState] = None,
    ) -> Tuple[torch.Tensor, HiddenState]:
        """Forward pass.

        Args:
            x: Token ids, shape ``(batch, seq_len)``.
            hidden: Optional prior ``(h, c)``; zeros if omitted.

        Returns:
            ``logits`` of shape ``(batch, seq_len, vocab_size)`` and final hidden.
        """
        emb = self.embedding(x)
        output, hidden_out = self.lstm(emb, hidden)
        output = self.dropout(output)
        logits = self.fc(output)
        return logits, hidden_out
