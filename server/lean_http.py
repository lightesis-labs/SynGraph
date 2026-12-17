"""Doc dau yeu cau HTTP/1.x gon hon http.server.

http.server dua cac dong dau qua bo doc thu dien tu (email.parser), ton khoang 100 micro giay moi yeu cau,
nhieu hon ca phep di lien ket. May chu chi can tra cuu vai truong theo ten nen tach thang tung dong.
Gioi han do dai dong va so dong giu nhu thu vien chuan. Chat hon thu vien chuan o hai cho: dong noi tiep
(bat dau bang khoang trang) va hai Content-Length khac nhau bi tu choi thay vi doan.
"""
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler

MAX_LINE = 65536
MAX_HEADERS = 100


class Headers(dict):
    """Ten truong -> gia tri, khong phan biet hoa thuong; truong lap lai giu lan dau."""

    def get(self, name, default=None):
        return super().get(name.lower(), default)

    def __contains__(self, name):
        return super().__contains__(name.lower())


class LeanRequestHandler(BaseHTTPRequestHandler):
    def parse_request(self):
        self.command, self.request_version, self.close_connection = None, "HTTP/1.0", True
        self.requestline = str(self.raw_requestline, "iso-8859-1").rstrip("\r\n")
        words = self.requestline.split()
        if not words:
            return False
        if len(words) != 3:
            self.send_error(HTTPStatus.BAD_REQUEST, "bad request line")
            return False
        command, path, version = words
        if version not in ("HTTP/1.0", "HTTP/1.1"):
            status = HTTPStatus.HTTP_VERSION_NOT_SUPPORTED if version.startswith("HTTP/") \
                else HTTPStatus.BAD_REQUEST
            self.send_error(status, "unsupported HTTP version")
            return False
        self.request_version, self.command = version, command
        # Nhieu dau '/' o dau se bi doc thanh dia chi may khac (nhu http.server).
        self.path = "/" + path.lstrip("/") if path.startswith("//") else path
        self.headers = self._read_headers()
        if self.headers is None:
            return False
        modern = version == "HTTP/1.1" and self.protocol_version >= "HTTP/1.1"
        connection = self.headers.get("Connection", "").lower()
        self.close_connection = connection == "close" or not (modern or connection == "keep-alive")
        if modern and self.headers.get("Expect", "").lower() == "100-continue":
            return self.handle_expect_100()
        return True

    def _read_headers(self):
        """Headers, hoac None sau khi da tra loi loi."""
        headers = Headers()
        for _ in range(MAX_HEADERS + 1):
            line = self.rfile.readline(MAX_LINE + 1)
            if len(line) > MAX_LINE:
                self.send_error(HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE, "header line too long")
                return None
            if line in (b"\r\n", b"\n", b""):
                return headers
            name, colon, value = line.decode("iso-8859-1").partition(":")
            if not colon or not name or name != name.strip():
                self.send_error(HTTPStatus.BAD_REQUEST, "bad header line")
                return None
            # Cat gia tri dung nhu http.server (giu khoang trang cuoi), de ma "r " khong thanh "r".
            name, value = name.lower(), value.lstrip(" \t").rstrip("\r\n")
            first = dict.setdefault(headers, name, value)
            if name == "content-length" and first != value:
                self.send_error(HTTPStatus.BAD_REQUEST, "conflicting Content-Length")
                return None
        self.send_error(HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE, "too many headers")
        return None

    def send_reply(self, body):
        """Ket thuc phan dau va gui luon than trong mot lan ghi."""
        self._headers_buffer.append(b"\r\n")
        self._headers_buffer.append(body)
        self.flush_headers()
