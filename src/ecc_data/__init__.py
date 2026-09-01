"""ecc-data — the data engine (Phase 2).

The golden generator is a free, infinite, perfectly-labelled data source: sample arbitrary
widths/depths (`sampler`), emit each design at four representation levels (`representations`,
P2.3), synthesise NL specs (`nl`, P2.4), build underspecification (`underspec`, P2.5) and
repair (`mutate`, P2.6) tasks, and freeze **width-disjoint** splits to `splits.lock`
(`splits`, P2.8) with a published leakage audit (`leakage`). The full 200k build and the
local-model NL paraphrase run on the aicoe server.
"""

from __future__ import annotations
