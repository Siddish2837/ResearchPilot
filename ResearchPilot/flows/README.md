# Exported flows

Naming: `NN_short-name_vX.json`, for example `00_hello-llm_v1.json` or `01_arxiv-retrieval_v2.json`.

Export only after a checkpoint works. If an edit breaks the flow, import the last good export.

Before committing, open the JSON and search for `api_key`. It must be empty or point to a Global Variable, never the real key.
