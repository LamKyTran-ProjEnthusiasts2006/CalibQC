"""Nhật ký kiểm tra trong SQLite: mỗi ảnh một dòng, kèm nhãn của người kiểm."""
import sqlite3
from datetime import datetime
from pathlib import Path

COLUMNS = {
    "created_at": "TEXT", "source": "TEXT", "image_id": "TEXT", "shift": "TEXT", "severity": "INTEGER",
    "method": "TEXT", "s": "REAL", "tau": "REAL", "u": "REAL", "theta": "REAL",
    "brightness": "REAL", "contrast": "REAL", "sharpness": "REAL", "glare": "REAL", "abnormal": "INTEGER",
    "decision": "TEXT", "reason": "TEXT", "seconds": "REAL", "true_label": "INTEGER",
    "review_label": "INTEGER", "reviewed_at": "TEXT",
}
ALERT_ABNORMAL = 0.2    # quá 20% ảnh bất thường trong cửa sổ gần nhất thì báo kiểm camera
ALERT_REVIEW_FACTOR = 2  # REVIEW gấp đôi ngân sách trong cửa sổ gần nhất thì báo


def _now():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)  # Gradio gọi từ nhiều luồng
        self.db.row_factory = sqlite3.Row
        cols = ", ".join(f"{k} {v}" for k, v in COLUMNS.items())
        self.db.execute(f"CREATE TABLE IF NOT EXISTS inspections (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
        self.db.commit()

    def add(self, record) -> int:
        data = {"created_at": _now(), **{k: v for k, v in record.items() if k in COLUMNS}}
        cur = self.db.execute(f"INSERT INTO inspections ({', '.join(data)}) VALUES ({', '.join('?' * len(data))})",
                              list(data.values()))
        self.db.commit()
        return cur.lastrowid

    def set_review(self, inspection_id, label):
        """label: 1 có lỗi, 0 không lỗi. Bấm lại thì ghi đè."""
        self.db.execute("UPDATE inspections SET review_label = ?, reviewed_at = ? WHERE id = ?",
                        (int(label), _now(), int(inspection_id)))
        self.db.commit()

    def _rows(self, sql, args=()):
        return [dict(r) for r in self.db.execute(sql, args)]

    def get(self, inspection_id):
        rows = self._rows("SELECT * FROM inspections WHERE id = ?", (int(inspection_id),))
        return rows[0] if rows else None

    def queue(self, limit=200):
        """Ảnh REVIEW chưa ai kiểm, bất định cao nhất trước."""
        return self._rows("SELECT * FROM inspections WHERE decision = 'REVIEW' AND review_label IS NULL "
                          "ORDER BY u DESC LIMIT ?", (limit,))

    def recent(self, limit=50):
        return self._rows("SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (limit,))

    def summary(self, window=50, budget=0.1) -> dict:
        total = self.db.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        counts = {k: 0 for k in ("PASS", "FAIL", "REVIEW")}
        counts.update({r["decision"]: r["n"] for r in self._rows(
            "SELECT decision, COUNT(*) AS n FROM inspections GROUP BY decision")})
        reviewed = self._rows("SELECT review_label FROM inspections WHERE review_label IS NOT NULL")
        last = self.recent(window)
        abnormal = sum(r["abnormal"] or 0 for r in last) / len(last) if last else 0.0
        review_recent = sum(r["decision"] == "REVIEW" for r in last) / len(last) if last else 0.0
        alerts = []
        if abnormal > ALERT_ABNORMAL:
            alerts.append(f"Ảnh bất thường: {100 * abnormal:.0f}% trong {len(last)} ảnh gần nhất. Kiểm tra camera và ánh sáng.")
        if review_recent > ALERT_REVIEW_FACTOR * budget:
            alerts.append(f"REVIEW {100 * review_recent:.0f}% trong {len(last)} ảnh gần nhất, vượt ngân sách "
                          f"{100 * budget:.0f}%. Người kiểm sẽ không theo kịp.")
        return {"total": total, "counts": counts, "review_rate": counts["REVIEW"] / total if total else 0.0,
                "reviewed": len(reviewed), "defects_caught": sum(r["review_label"] == 1 for r in reviewed),
                "abnormal_rate_window": abnormal, "review_rate_window": review_recent, "alerts": alerts}
