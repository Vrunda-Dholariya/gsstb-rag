import fitz

doc = fitz.open("data/pdfs/Std10_Maths.pdf")
page=doc[3]
text=page.get_text()
print("---First 500 char of PAGE 4 ---")
print(text[:500])