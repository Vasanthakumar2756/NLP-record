APP_TITLE = "Research Paper Question Answering System"
APP_DESCRIPTION = (
    "Upload a research paper, build a semantic index, and ask grounded questions with "
    "retrieved evidence, confidence scores, and section-aware citations."
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QA_MODEL = "deepset/roberta-base-squad2"

CHUNK_SIZE = 170
CHUNK_OVERLAP = 35
