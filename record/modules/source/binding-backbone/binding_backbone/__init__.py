"""Binding backbone: small trained models of one task, and the tools to knock out, or swap, their attention heads.

    from binding_backbone import load, models, KnockOuts
    model, tokenizer, documents = load()            # the default model; its held-out documents, {separation: Documents}
    d = documents[235]
    probe = KnockOuts(model, d.ids, d.query)
    probe.sweep()                                   # every head knocked out alone at the byte before the answer
    probe.path_patch((3, 5), 12, d.donors("next"), mlps=[0, 1, 2])   # what L3H5 reads at byte 12

    [row["name"] for row in models(in_package=True)]             # the models inside the package
    model, tokenizer, documents = load("one-gap-55/1338")        # one trained on a single separation
"""
from binding_backbone.files import (
    Backbone, checkpoint_path, corpus_matches_training_run, corpus_path, Documents, load, load_run, read_corpus,
    read_record, read_run_manifest, record_path, run_manifest_path,
)
from binding_backbone.heads import (
    attention_weights, head_outputs, head_outputs_at, KnockOut, KnockOuts, mean_attention, REPLACE_MODES, top_keys,
)
from binding_backbone.model import TinyTransformer
from binding_backbone.registry import default_model, model_file, model_row, models
from binding_backbone.tokenizer import CharTokenizer

__version__ = "0.4.0"
__all__ = [
    "attention_weights", "Backbone", "CharTokenizer", "checkpoint_path", "corpus_matches_training_run", "corpus_path",
    "default_model", "Documents", "head_outputs", "head_outputs_at", "KnockOut", "KnockOuts", "load", "load_run",
    "mean_attention", "model_file", "model_row", "models", "read_corpus", "read_record", "read_run_manifest",
    "record_path", "REPLACE_MODES", "run_manifest_path", "TinyTransformer", "top_keys",
]
