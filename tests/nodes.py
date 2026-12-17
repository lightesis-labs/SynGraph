"""Mot may chu that trong thu muc tam, dung cho cac bai kiem phan quyen va may du phong."""
import http.client
import json
import os
import threading

from support import ROOT  # noqa: F401  (dua bench/ vao duong dan)

from server.app import Server, read_settings

BASE = {"data": "data", "dim": 3, "k": 4, "relations": [["effect", "cause"]], "threshold": 0.7,
        "hop_decay": 0.5, "max_hops": 3, "beam": 4, "per_node_limit": 4, "max_results": 10,
        "port": 0}
X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
ADMIN = "admin-token"


class Node:
    def __init__(self, folder, token=ADMIN, **settings):
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self.path = os.path.join(folder, "config.json")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({**BASE, **settings}, f)
        self.token, self.server = token, None
        self.start()

    def start(self):
        self.server = Server(read_settings(self.path), self.token)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    @property
    def address(self):
        return self.server.server_address[:2]

    @property
    def url(self):
        return "http://%s:%s" % self.address

    def call(self, method, path, body=None, token=ADMIN):
        connection = http.client.HTTPConnection(*self.address, timeout=30)
        try:
            data = None if body is None else json.dumps(body)
            connection.request(method, path, data,
                               {"Authorization": f"Bearer {token}"} if token else {})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()
