DEMO_PAPER_TEXT = """
Title: Retrieval Grounded Question Answering for Scientific Papers

Abstract
This paper presents a lightweight research paper question answering system that combines semantic retrieval with extractive question answering. Instead of asking a language model to answer from the whole document at once, the system first identifies the most relevant paragraphs and then answers only from those paragraphs. This design improves faithfulness and keeps the answer tied to the original paper.

Introduction
Scientific papers are information-dense, long, and difficult to scan quickly. Researchers often want direct answers to questions such as the main contribution, the dataset used, the reported accuracy, or the study limitations. Traditional keyword search helps find documents but does not always provide precise answers. Recent question answering systems perform well on short contexts, yet they degrade when the context becomes too large or noisy.

Problem Statement
The central problem is how to answer user questions over a full research paper while remaining grounded in the source document. A usable product must retrieve relevant context, preserve section cues, and surface citations that help the user verify the answer.

Methodology
The proposed system follows four steps. First, it extracts text from a research paper PDF and preserves page order. Second, it splits the document into overlapping chunks of roughly 150 to 200 words. Third, it converts each chunk into an embedding using a sentence transformer model. Fourth, it ranks chunks by cosine similarity and passes the top chunks to an extractive question answering model.

Retrieval Layer
The retrieval layer uses the all MiniLM L6 v2 embedding model. Chunks are normalized and compared to the question embedding with cosine similarity. Top ranked chunks are returned together with their page number and section label.

Question Answering Layer
The answering layer uses a RoBERTa model fine tuned on SQuAD 2.0. For each retrieved chunk, the model predicts an answer span and a confidence score. The final response is chosen from the chunk with the highest confidence.

Dataset
The experiments use a benchmark set of 120 computer science papers gathered from open access conference proceedings. For each paper, five human written questions were prepared, covering contribution, dataset, performance, method, and limitations.

Evaluation
The system is evaluated with exact match, token level F1, and citation usefulness. Citation usefulness measures whether the cited chunk genuinely supports the predicted answer when read by a human evaluator.

Results
The retrieval grounded system achieved 0.81 exact match, 0.88 token F1, and 0.91 citation usefulness. In comparison, a baseline that used only keyword search achieved 0.63 exact match and 0.70 token F1.

Limitations
The system remains sensitive to poor PDF extraction and to papers with tables or equations embedded as images. It also performs best when the user question aligns with information that is explicitly stated in the text.

Future Work
Future work will add table aware parsing, multi paper retrieval, and answer synthesis across several supporting chunks. Another useful extension is a conversational mode that remembers previous questions while preserving citations.

Conclusion
The paper shows that a compact retrieval grounded pipeline can deliver reliable answers over long scientific documents. By separating retrieval from answering, the system becomes easier to inspect, easier to debug, and more faithful to the source paper.
"""
