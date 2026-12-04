'''Converts the documnets.csv into a dictionary of Document objects, keyed by document ID.'''
import csv
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents_by_id(csv_path: Path) -> dict[str, Document]:
    documents = {}

    with csv_path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            document_id = row["Document ID"]
            documents[document_id] = Document(
                page_content=row["Full Text"],
                metadata={
                    "document_id": document_id,
                    "title": row["Title"],
                    "source_url": row["Link"],
                },
            )

    return documents

def split_passages(documents: list[Document], tokenizer) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=224,
        chunk_overlap=32,
        length_function=lambda text: len(
            tokenizer.encode(text, add_special_tokens=False)
        ),
    )

    passages = []
    for document in documents:
        for index, passage in enumerate(splitter.split_documents([document])):
            document_id = passage.metadata["document_id"]
            passage.metadata["passage_id"] = f"{document_id}:{index}"
            passages.append(passage)

    return passages