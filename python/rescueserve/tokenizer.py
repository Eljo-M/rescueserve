"""Offline deterministic byte-level tokenizer (zero network dependency).

Designed for air-gapped disaster response deployments where external tokenizer
downloads are unavailable. Maps UTF-8 bytes to token IDs [16, 271] and reserves
[0, 15] for control tokens.
"""

from __future__ import annotations

from typing import List


class OfflineByteTokenizer:
    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    CRITICAL_ID = 3
    URGENT_ID = 4
    ROUTINE_ID = 5
    BYTE_OFFSET = 16

    def __init__(self, vocab_size: int = 2048) -> None:
        if vocab_size < 272:
            raise ValueError("vocab_size must be at least 272 for byte-level encoding.")
        self.vocab_size = vocab_size

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        raw = text.encode("utf-8", errors="replace")
        tokens = [self.BOS_ID] if add_bos else []
        tokens.extend(b + self.BYTE_OFFSET for b in raw)
        return tokens

    def decode(self, token_ids: List[int], skip_special: bool = True) -> str:
        out_bytes = bytearray()
        for tid in token_ids:
            if tid < self.BYTE_OFFSET:
                if skip_special:
                    continue
            elif tid < self.BYTE_OFFSET + 256:
                out_bytes.append(tid - self.BYTE_OFFSET)
        return out_bytes.decode("utf-8", errors="replace")
