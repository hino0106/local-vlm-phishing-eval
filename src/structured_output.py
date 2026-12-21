"""Constrain the local classifier's answer with the LM Format Enforcer core."""

import logging
from importlib.metadata import version
from itertools import batched


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "prediction": {"type": "string", "enum": ["legitimate", "phishing", "uncertain"]},
        "confidence": {"type": "integer", "enum": list(range(101))},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        "uncertainties": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
    },
    "required": ["prediction", "confidence", "evidence", "uncertainties"],
    "additionalProperties": False,
}


def redact_enforcer_error(record):
    # The library's fallback log can contain model-generated text.
    if record.getMessage().startswith("Unknown LMFormatEnforcer Problem. Prefix:"):
        record.msg = "LM Format Enforcer terminated an invalid token sequence."
        record.args = ()
        record.exc_info = None
        record.exc_text = None
    return True


class AnswerConstraint:
    def __init__(self, tokenizer, eos_token_ids):
        from lmformatenforcer import TokenEnforcerTokenizerData

        self.tokenizer = tokenizer
        self.eos = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
        self.finished = {*self.eos, tokenizer.pad_token_id}
        self.version = version("lm-format-enforcer")
        logging.getLogger().addFilter(redact_enforcer_error)

        # Decode with a probe prefix to keep spaces that some tokenizers omit at
        # the beginning of a string. Batch the vocabulary pass once per load.
        anchor = tokenizer.encode("0", add_special_tokens=False)
        anchor_length = len(tokenizer.decode(anchor, clean_up_tokenization_spaces=False))
        regular_ids = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
        pieces = []
        for group in batched(regular_ids, 4096):
            leading = tokenizer.batch_decode([anchor + [i] for i in group], clean_up_tokenization_spaces=False)
            alone = tokenizer.batch_decode([[i] for i in group], clean_up_tokenization_spaces=False)
            for token, with_prefix, standalone in zip(group, leading, alone, strict=True):
                fragment = with_prefix[anchor_length:]
                pieces.append((token, fragment, len(fragment) > len(standalone)))
        self.data = TokenEnforcerTokenizerData(pieces, self.decode_prefix, self.eos, False, len(tokenizer))

    def decode_prefix(self, tokens):
        return self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False).rstrip("\ufffd")

    def prefix_filter(self, input_width):
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer

        enforcer = TokenEnforcer(self.data, JsonSchemaParser(ANSWER_SCHEMA))

        def allowed_tokens(_batch_index, sequence):
            generated = sequence[input_width:].tolist()
            if generated and generated[-1] in self.finished:
                return self.eos
            return enforcer.get_allowed_tokens(generated).allowed_tokens

        return allowed_tokens
