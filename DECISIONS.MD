07.12.2026 - Catalin Albu - I've decided the initial folder structure for the RAG system. We still need to add the folders for UI and backend. For now we will use it programatically.

07.12.2026 - Alexandra Viorel - I chose JSONL because each line contains one complete chunk, so it is easy to read, index or inspect a single result. Besides this, the company name is stored into a metadata field for each JSONL record, so that a chunk can be directly passed to an LLM, without looking up in another file for the company name.

07.12.2026 - Alexandra Viorel - For development, I've used the Morgan Stanley filing, which is also a November filing, and this will be excluded from the final evaluation.

07.12.2026 - Alexandra Viorel - The limit for paragraph chunks I decided to use is 200. For example a 218 word paragraph was splitted into 2 chunks. This limit can be exceeded if splitting into separate chunks means cutting a sentence in half.
