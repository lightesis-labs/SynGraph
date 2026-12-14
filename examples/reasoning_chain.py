"""Suy luan nhieu buoc: he qua cua viec nay giong ly do cua viec kia thi noi tiep, tu dong."""
import tempfile

from toy import Concepts

from syngraph import ChainConfig, DurableStore

ideas = Concepts("storm", "flood", "road_closed", "late_delivery")
CONFIG = ChainConfig(relations=(("consequence", "reason"),), threshold=0.7, hop_decay=0.8,
                     max_hops=3, beam=4, per_node_limit=4, max_results=10)


def event(reason, consequence):
    return {"reason": ideas.vector(reason), "consequence": ideas.vector(consequence)}


def main():
    with tempfile.TemporaryDirectory() as folder:
        with DurableStore(folder, CONFIG, dim=ideas.dim, k=8) as store:
            store.upsert("heavy-rain", event("storm", "flood"))
            store.upsert("flooded-street", event("flood", "road_closed"))
            store.upsert("detour", event("road_closed", "late_delivery"))
            for key, score, path in store.expand({"heavy-rain": 1.0}, paths=True):
                route = " -> ".join([path[0]["from"]] + [step["to"] for step in path]) \
                    if path else key
                print(f"{key} {score:.2f} via {route}")


if __name__ == "__main__":
    main()
