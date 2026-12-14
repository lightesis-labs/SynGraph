"""Ve bieu do cua README tu so do trong results/*.json. Chay: python bench/make_charts.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIDTH, LABEL, BAR_END, ROW, TOP = 820, 300, 680, 38, 62
OURS, OTHER = "#7c3aed", "#94a3b8"


def read(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as f:
        return json.load(f)


def number(value, digits):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def bars(name, title, note, rows, unit):
    """rows: [(nhan, gia tri, so chu so le, la cua synGraph)]. Thanh ti le tuyen tinh."""
    height = TOP + ROW * len(rows) + 34
    largest = max(value for _, value, _, _ in rows)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
           f'width="{WIDTH}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
           f'<rect width="{WIDTH}" height="{height}" rx="12" fill="#ffffff"/>',
           f'<text x="20" y="28" font-size="18" font-weight="600" fill="#0f172a">{title}</text>',
           f'<text x="20" y="48" font-size="13" fill="#475569">{note}</text>']
    for i, (label, value, digits, ours) in enumerate(rows):
        y, length = TOP + ROW * i, max(2, (BAR_END - LABEL) * value / largest)
        color = OURS if ours else OTHER
        out += [f'<text x="{LABEL - 10}" y="{y + 19}" font-size="13" text-anchor="end" '
                f'fill="#0f172a">{label}</text>',
                f'<rect x="{LABEL}" y="{y + 4}" width="{length:.1f}" height="22" rx="4" '
                f'fill="{color}"/>',
                f'<text x="{LABEL + length + 8:.1f}" y="{y + 20}" font-size="13" '
                f'font-weight="600" fill="#0f172a">{number(value, digits)} {unit}</text>']
    out.append("</svg>")
    with open(os.path.join(ROOT, "docs", "images", name), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def main():
    redis = read("redis.json")
    bars("chart_traverse.svg", "Một câu hỏi đi 2 bước trên quan hệ mờ (ngắn hơn là tốt hơn)",
         "20.000 bản ghi × 3 vector 1024 chiều · cùng tập kết quả 100/100 câu · Redis: chỉ "
         "tính thời gian máy chủ",
         [("synGraph (đọc bảng tính sẵn)", redis["syngraph"]["traverse_ms"], 2, True),
          ("Redis 8, chỉ mục HNSW", redis["redis"]["hnsw"]["server_traverse_ms"], 1, False),
          ("Redis 8, quét chính xác", redis["redis"]["flat"]["server_traverse_ms"], 0, False)],
         "ms")
    large = read("scale_1m.json")
    bars("chart_search_1m.svg", "Một triệu bản ghi thật: tìm gần đúng đánh đổi độ trúng",
         "Cohere 768 chiều · thời gian trung vị một câu, ngắn hơn là tốt hơn · % = trúng 10 kết "
         "quả đầu",
         [(f"Gần đúng, trúng {number(100 * item['recall_at_10'], 0)}%", item["median_ms"], 0, True)
          for item in (large["approximate_search"][p] for p in ("4", "8", "16", "32", "64"))]
         + [("Chính xác 100%, CPU", large["exact_search_cpu"]["median_ms"], 0, False)], "ms")
    gpu = read("gpu.json")["sizes"]
    bars("chart_write.svg", "Thêm một bản ghi: CPU so với card NVIDIA (ngắn hơn là tốt hơn)",
         "1024 chiều, 4 quan hệ · RTX 4070, i5-13600K · trung vị 30 lần",
         [(f"{number(size['n'], 0)} bản ghi, {where}", size[key], 0, True)
          for size in gpu for where, key in (("CPU", "cpu_insert_ms"), ("card", "gpu_insert_ms"))],
         "ms")


if __name__ == "__main__":
    main()
