from qdrant_client import QdrantClient, models
import constants

if __name__ == "__main__":
    client = QdrantClient(url="http://localhost:6333")
    
    results, next_offset = client.scroll(
        collection_name="cybersecurity_chunks_rag_only",
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source",
                    match=models.MatchValue(value="AWS"),
                ),
                models.FieldCondition(
                    key="metadata.page_start",
                    match=models.MatchValue(value=18),
                ),
            ]
        ),
        limit=100,
        with_payload=True,
        with_vectors=False,
    )
    
    for point in results:
        print(point.id)
        print(point.payload["metadata"])
        print(point.payload["page_content"])


    # client.delete_payload(
    #     collection_name="cybersecurity_chunks",
    #     keys=['metadata."Header 1"'],                 # the metadata key(s) to remove
    #     points=models.Filter(),          # empty filter = all points
    # )



    # client = QdrantClient(path="db/dbrag")   # or constants.persist_directory_rag_only if it points here
    # collection = "cybersecurity_chunks"
    # KEYS = ["Header 1"]                      # add "Header 2", "Header 3" if needed
    
    # offset = None
    # while True:
    #     points, offset = client.scroll(
    #         collection_name=collection,
    #         limit=256,
    #         offset=offset,
    #         with_payload=True,
    #         with_vectors=False,
    #     )
    #     for p in points:
    #         payload = dict(p.payload)
    #         meta = payload.get("metadata")
    #         if isinstance(meta, dict):
    #             for k in KEYS:
    #                 meta.pop(k, None)
    #         client.overwrite_payload(
    #             collection_name=collection,
    #             payload=payload,
    #             points=[p.id],
    #         )
    #     if offset is None:
    #         break

    # # verify
    # pts, _ = client.scroll(collection, limit=1, with_payload=True)
    # print(pts[0].payload)

    client.close()