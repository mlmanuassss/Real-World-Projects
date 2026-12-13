# Project 10: Receipt and invoice extractor

Reads the OCR text of a receipt and returns company, date, address and total through a Claude tool call with a schema. Data: ICDAR 2019 SROIE receipts (626 train, 347 test, CC BY), downloaded by the first cell. The code reads `ANTHROPIC_API_KEY` from the environment.

| System (200 unseen receipts) | All four fields right |
|---|---|
| hand written rules | 7.0% |
| claude-haiku-5-5, 3 examples | 80.0% |
| claude-sonnet-5-5, 3 examples | 82.0% (not significant, range -1.5 to +5.5) |

Traps shown: strict vs forgiving scorer (80.0% vs 85.0%), a page check that catches 0 of 40 errors, a second model that catches 14 of 40, and the model inventing a total for 95 of 100 receipts where the total was removed. Reading the receipt photo was not tested.
