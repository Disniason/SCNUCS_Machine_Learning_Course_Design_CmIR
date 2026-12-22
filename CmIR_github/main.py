"""Entry point of the project -- the only one.

    python CmIR/main.py

    # on a server, the very same command under nohup:
    nohup python CmIR/main.py > cmir.log 2>&1 &

No command line arguments are accepted: every hyper-parameter (dataset, epochs,
batch size, learning rate, device, output paths, ...) is set in
``CmIR/config.py``.  All logic lives in the three decoupled layers
(``model/``, ``train/``, ``datasets/``); this file only launches
``train/pipeline.py``.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):  # python CmIR/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train.pipeline import main
else:  # python -m CmIR.main
    from .train.pipeline import main

if __name__ == "__main__":
    main()
