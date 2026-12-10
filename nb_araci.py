"""build_0N.py betiklerinin ortak yardımcısı: hücre listesinden notebook üretir."""
import nbformat as nbf


def defter_yaz(hucreler, dosya):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "cifar10", "display_name": "Python (cifar10)", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(h[3:]) if h.startswith("#MD") else nbf.v4.new_code_cell(h.strip("\n"))
                for h in hucreler]
    nbf.write(nb, dosya)
    print(dosya, "oluşturuldu")
