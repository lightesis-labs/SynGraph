"""Do thi tri thuc: quan he do ban khai bao (co loai, co huong), di theo dung loai muon hoi."""
import tempfile

from toy import Concepts

from syngraph import ChainConfig, DurableStore

ideas = Concepts("company", "person", "product")
CONFIG = ChainConfig(relations=(("text", "text"),), threshold=0.9, hop_decay=0.8, max_hops=3,
                     beam=4, per_node_limit=4, max_results=10)


def main():
    with tempfile.TemporaryDirectory() as folder:
        with DurableStore(folder, CONFIG, dim=ideas.dim, k=8) as graph:
            for key, kind in (("acme", "company"), ("lan", "person"), ("rocket", "product")):
                graph.upsert(key, {"text": ideas.vector(kind)})
            graph.link_many([("lan", "acme", "works_at"), ("acme", "rocket", "makes")])
            # relations=[]: bo canh "giong nhau", chi di theo lien ket da khai.
            for key, score in graph.expand({"lan": 1.0}, relations=[],
                                           links=["works_at", "makes"]):
                print(f"{key} {score:.2f}")


if __name__ == "__main__":
    main()
