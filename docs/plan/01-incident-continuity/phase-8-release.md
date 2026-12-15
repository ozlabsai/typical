# 8. Verify three private Hugging Face releases

[Overview](overview.md)

**Goal** Reproduce the experiment from pinned private artifacts.

**Changes** Use the existing model bundle in site/typically_deploy.py as the reference. Prepare a dataset card and two model cards with the results and synthetic limitations. Confirm the destination namespace, write access and private visibility before sending files. Use new repositories. Stop on a public or unrelated existing destination. On retry verify ownership and hashes before reusing anything.

**Shape** Proposed names under one authorized namespace are typical-he-incident-synthetic, typical-small-he-incident-pairs and typical-small-he-incident-history. The dataset contains only allowlisted synthetic tables, split cases, keys, prepared rows and checksums. Each model contains best.pt, README.md and MANIFEST.json. Record the actual training base SHA independently of the deploy helper's upload-time lookup.

**Static** Run [local checks](testing.md). Review staged file lists and cards. Exclude credentials, raw logs, workspace archives and auxiliary datasets. Confirm manifests match the exact evaluated weights.

**Runtime** Check all three private flags remotely. Download each pinned commit into a fresh cache. Verify hashes, dataset counts and episode isolation. Use inference/typical/core.py to reload both models with the recorded revision and 1,024-token limit. Compare labels and probabilities against a fixed Hebrew replay on the same backend. Return three private links, commit IDs and verification results. Keep every release explicitly experimental.
