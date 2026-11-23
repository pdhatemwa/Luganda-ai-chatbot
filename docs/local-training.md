# Local translation workflow

Use [the NLLB training and evaluation guide](nllb-training.md) for current
English-to-Luganda training, checkpoint recovery and paired evaluation.
`translation.py train` now delegates to the monitored NLLB pipeline.

The historical committed trainer used fixed steps and saved only a final adapter.
It could not resume an interrupted optimizer run. The graph beginning at loss
5.546 came from the separate, uncommitted Qwen `train_salt.py` pipeline and is not
an NLLB baseline. Keep that active job and its existing artifacts unchanged.
