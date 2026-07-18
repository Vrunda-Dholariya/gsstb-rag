from src.ingest import load_all_pdfs
from src.vectorstore import build_index

chunks=load_all_pdfs("data/pdfs")
build_index(chunks)