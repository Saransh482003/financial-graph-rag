import pymupdf4llm
import os
import json

OUTPUT_DIR = "./essentials"
FILE_DIR = "./data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

pdf_files = os.listdir(FILE_DIR)
output_json_path = os.path.join(OUTPUT_DIR, "group_chunks.json")

file_data = []
for pdf in pdf_files:
    pdf_path = os.path.join(FILE_DIR, pdf)
    md_text = pymupdf4llm.to_markdown(pdf_path)
    file_data.append((pdf_path, md_text))

data_to_save = []
for pdf_path, md_text in file_data:
    data_to_save.append({
        "text": md_text,
        "source": os.path.basename(pdf_path)
    })

with open(output_json_path, "w", encoding="utf-16") as f:
    json.dump(data_to_save, f, ensure_ascii=False, indent=4)

print(f"Successfully saved structured data to {output_json_path}")