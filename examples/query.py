"""Truy van khai bao: hoi nhieu dieu kien tren do thi bang mot doi tuong JSON (docs/TRUY_VAN.md)."""
import tempfile

from toy import Concepts

from syngraph import ChainConfig, DurableStore
from syngraph.query import run_query

ideas = Concepts("company", "person", "product")
CONFIG = ChainConfig(relations=(("text", "text"),), threshold=0.9, hop_decay=0.8, max_hops=3,
                     beam=4, per_node_limit=4, max_results=10)


def step(link, direction="out", **options):
    """Mot buoc chi di theo lien ket da khai ("relations": [] bo canh "giong nhau")."""
    return {"relations": [], "links": [link], "direction": direction, **options}


# Dong nghiep cua Lan: toi cong ty Lan lam, roi nguoc lai nhung nguoi lam o do (tru Lan).
COLLEAGUES = {"from": {"keys": ["lan"]},
              "steps": [step("works_at"), step("works_at", "in", new_only=True)]}


def main():
    with tempfile.TemporaryDirectory() as folder, \
            DurableStore(folder, CONFIG, dim=ideas.dim, k=8) as graph:
        for key, kind in (("acme", "company"), ("lan", "person"), ("minh", "person"),
                          ("rocket", "product")):
            graph.upsert(key, {"text": ideas.vector(kind)}, {"kind": kind})
        graph.link_many([("lan", "acme", "works_at"), ("minh", "acme", "works_at"),
                         ("acme", "rocket", "makes")])
        for key, score in run_query(graph, COLLEAGUES)["results"]:
            print(f"{key} {score:.2f}")


if __name__ == "__main__":
    main()
