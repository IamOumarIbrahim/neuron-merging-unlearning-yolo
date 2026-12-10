"""Result tables and statistics (module M09, spec Sections 4, 9.8, 11 and 12).

===============  ==================================================================
``collect``      every finished run and evaluation on the data root -> one tidy table;
                 every expected job (block generators) without a finished output
``stats``        t-intervals, paired t-tests, TOST, Holm, Spearman with a seed-level
                 bootstrap, the hierarchical bootstrap and relapse (spec 9.8)
``tables``       the result CSV files in ``results/``: headline tables, hypotheses,
                 curves, relapse and mechanism
===============  ==================================================================

Rules shared by every function here:

* Every value comes from a file on disk. A missing run stays missing (NaN), it is
  never filled.
* Pairs are joined on (model, flip type, rate, seed), never by position.
* Shares (mAP, BLP, TCR, ...) are reported in percentage points (columns ``*_pts``).
* Nothing here selects anything: the test split only gets reported.
* The data root is only read. No output holds an absolute path.
"""
