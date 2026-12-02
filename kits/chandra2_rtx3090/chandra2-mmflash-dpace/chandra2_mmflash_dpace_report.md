# Chandra-OCR-2 MMFlash D-PACE Training Report (Session E1)

- **Verdict:** `PASS_EXPORT_APPROVED`
- **Reason:** All 5 unseen OCR domains non-regressing at B=16; mean OOD E[tau] 1.6090 -> 5.0041 (+3.3952)
- **Mean OOD E[tau] (B=16):** `1.6090 -> 5.0041` (`+3.3952`)

| Domain | Base E[tau] | Tuned E[tau] | Delta | Pass |
|---|---:|---:|---:|---|
| `de_docs` | 1.4727 | 3.5727 | +2.1000 | `True` |
| `en_papers` | 1.5000 | 5.1778 | +3.6778 | `True` |
| `handwriting_forms` | 1.9200 | 5.9200 | +4.0000 | `True` |
| `math_latex` | 1.0182 | 2.3091 | +1.2909 | `True` |
| `tables_html` | 2.1339 | 8.0410 | +5.9071 | `True` |
