"""Outcome-blind LLM reviewers and prior-topic comparisons, including Phase 7."""
from unittest.mock import patch
from phase7 import quality,quality_replay
from .material import prior_labels
from .common import *


def run(args,device):
    fs=read(DATA/"families.json")
    if args==["provenance"]:
        with patch.multiple(quality,DATA=DATA,OUT=OUT,historic_topics=prior_labels):
            quality.provenance(fs)
    elif args==["rebuild"]:
        with patch.multiple(quality_replay,OUT=OUT):
            quality_replay.run([],device)
    else:
        m,=args
        with patch.multiple(quality,DATA=DATA,OUT=OUT,rows_csv=lambda n,r:table(n.removesuffix(".csv"),r)):
            quality.screen(fs,m,device)
