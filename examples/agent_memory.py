"""Bo nho cho tro ly AI: luu dieu da biet, tim theo nghia, moi nguoi dung chi thay cua minh."""
import tempfile

from toy import Concepts

from syngraph import ChainConfig, DurableStore

ideas = Concepts("coffee", "tea", "meeting", "morning")
CONFIG = ChainConfig(relations=(("text", "text"),), threshold=0.4, hop_decay=0.8, max_hops=2,
                     beam=4, per_node_limit=4, max_results=10)


def main():
    with tempfile.TemporaryDirectory() as folder:
        with DurableStore(folder, CONFIG, dim=ideas.dim, k=8) as memory:
            memory.upsert("an-1", {"text": ideas.vector("coffee", "morning")}, {"user": "an"})
            memory.upsert("an-2", {"text": ideas.vector("meeting", "morning")}, {"user": "an"})
            memory.upsert("binh-1", {"text": ideas.vector("coffee")}, {"user": "binh"})
            for key, score in memory.search(ideas.vector("coffee"), "text", 5,
                                            where={"user": "an"}):
                print(f"{key} {score:.2f}")


if __name__ == "__main__":
    main()
