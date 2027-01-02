## 2027-01-02: Start the embedding server only for searches that use it

- `leann serve` started the embedding server whenever it opened an index, and the server
  then stayed in memory until its idle timeout. Pure keyword (`vector_weight: 0`) and
  `use_grep` requests waited for a model they never use. With
  `recompute_embeddings: false` a local model was loaded twice: in the server and in the
  process itself, which embeds the query. The LlamaIndex retrievers did the same with
  `recompute_embeddings=False`.
- `leann serve` and the LlamaIndex retrievers now apply these settings when they open the
  index, so these searches no longer start the server, and keyword and grep requests load
  no model.
