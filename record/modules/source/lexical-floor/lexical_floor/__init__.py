"""Lexical floor: what a character bag of each row's own text scores, with whole groups held out.

    from lexical_floor import lexical_floor, compare
    result = lexical_floor(texts, labels, groups)            # result["folds"]: the grouped fold of every row
    report = compare(my_held_out_scores, labels, groups, result)

The headline is `result["fold_mean_auroc"]`, the mean of the AUROCs inside each grouped fold. The penalty of each
fold is chosen on that fold's training rows (the setting "l2": None); a number fixes it, and 1e-4 is the research
record's setting. Beating the floor is beating this bag of n-grams on these rows, and no more. `compare` is fair
only when every score of yours comes from a model trained without that row's fold, on `result["folds"]` (or
`floor_folds(groups)`, the same folds before any fit).

Exported here: the tool's own functions (the floor, the comparison, the lines the command prints, the readers of
its input and the folds) and the few needed to check a printed number by hand (`grouped_kfold`,
`permuted_grouping`, `auroc_rank`, `corrected_t`, `within_group_auroc`, `within_fold_ranks`,
`cluster_bootstrap_auroc_ci`). The kit underneath stays importable from its own modules: `lexical_floor.tfidf`
(hashed TF-IDF), `lexical_floor.logistic` (the converged logistic, numpy and torch), `lexical_floor.metrics`
(AUROC and its intervals), `lexical_floor.grouped_folds`, `lexical_floor.ngrams`, and `lexical_floor.selfcheck`
(the shipped measurement and the check that makes a part of it again).

Only numpy is needed. torch is imported only when something asks for it: the setting backend="torch" (the
reference fit the numpy one is ported from) and the torch functions of `lexical_floor.logistic`; without it they
say how to install it. The CodeTraceBench steps (`lexical_floor.ctb_download`, `lexical_floor.ctb_adapter`,
`lexical_floor.ctb_rows`) need pandas, pyarrow, zstandard and huggingface_hub, so they are not imported here.
"""
from lexical_floor.floor import (
    floor_folds, gap_line, lexical_floor, read_rows, read_scores, report_lines, resolve_settings, write_folds,
)
from lexical_floor.comparison import compare, compare_lines, within_fold_ranks
from lexical_floor.ngrams import top_ngram_lines
from lexical_floor.grouped_folds import grouped_kfold, permuted_grouping
from lexical_floor.metrics import auroc_rank, cluster_bootstrap_auroc_ci, corrected_t, within_group_auroc

__version__ = "0.4.0"
__all__ = [
    "lexical_floor", "compare", "report_lines", "compare_lines", "top_ngram_lines", "gap_line",
    "read_rows", "read_scores", "write_folds", "floor_folds", "resolve_settings",
    "grouped_kfold", "permuted_grouping", "auroc_rank", "corrected_t", "within_group_auroc", "within_fold_ranks",
    "cluster_bootstrap_auroc_ci",
]
