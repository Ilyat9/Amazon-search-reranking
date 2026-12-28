# E-Commerce Search Relevance Reranking (Amazon ESCI)

Search relevance reranking pipeline on `amazon-science/esci-data` (`product_locale == 'us'`, `small_version == 1`, Apache-2.0).

## Dataset & Splits
- `train_sub`: 335,658 rows / 16,710 queries
- `val`: 83,995 rows / 4,178 queries (`GroupShuffleSplit` by `query_id`, overlap = 0)
- `test`: 181,701 rows / 8,956 queries (held out until final evaluation)

## Baselines (val `NDCG@10`)
- Random (5 seeds): `0.5743`
- BM25 (4 fields, `train_sub` IDF): `0.6777`
- 4-class LogisticRegression (L2 -> expected gain): `0.7015`
