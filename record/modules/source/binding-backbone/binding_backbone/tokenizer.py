"""Byte-level tokenizer.

Each byte value 0-255 is its own token id; id 256 is a padding token (PAD_ID).
Vocabulary size 257.

Why bytes: a small vocabulary, no tokenizer to train and no vocabulary choices to
debug. Sequences are longer than with a subword tokenizer, which is a fair trade
for small models.
"""

from typing import List


class CharTokenizer:
    PAD_ID: int = 256
    VOCAB_SIZE: int = 257

    def encode(self, text) -> List[int]:
        """Token ids of a text: a str is encoded to UTF-8 first; bytes are taken as they are."""
        if isinstance(text, str):
            return list(text.encode("utf-8"))
        if isinstance(text, (bytes, bytearray, memoryview)):
            return list(bytes(text))
        raise TypeError(f"text must be a str or bytes, got {type(text).__name__}")

    def decode(self, ids: List[int]) -> str:
        """Decode byte ids back to text. Pad tokens (and any id outside 0-255) are dropped.

        Invalid UTF-8, for example a sequence cut in the middle of a multi-byte character, is replaced with
        U+FFFD rather than raising.
        """
        bytes_only = bytes(b for b in ids if 0 <= b < 256)
        return bytes_only.decode("utf-8", errors="replace")
