"""Sổ tay luyện thi AI Residency — app học tập chạy local.

Chạy:  streamlit run app/app.py      (hoặc nhấp đúp run_app.bat trên Windows)
Toàn bộ nội dung là file trong thư mục dự án; tiến độ lưu ở progress/progress.json.
"""
from __future__ import annotations

import ast
import csv
import html
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[1]
BOOK, PLAN, LABS, MANIM, CARDS = (ROOT / p for p in ("book", "plan", "labs", "manim", "flashcards"))
PROGRESS_FILE = ROOT / "progress" / "progress.json"

STREAMS = {
    "chuong": "Chương học",
    "A": "A · Dự án nghiên cứu",
    "B": "B · Coding",
    "C": "C · Tiếng Anh và trình bày",
    "chung": "Chung",
}
LEITNER_DAYS = {1: 0, 2: 1, 3: 3, 4: 7, 5: 14}   # hộp → số ngày tới lần ôn sau

st.set_page_config(page_title="Sổ tay Residency", page_icon=":material/hub:", layout="wide")
st.markdown(f"<style>{(ROOT / 'app' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def kicker(text: str) -> None:
    """Nhãn nhỏ chữ đơn cách phía trên tiêu đề trang."""
    st.markdown(f'<div class="rb-kicker">{text}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- dữ liệu
@st.cache_data(show_spinner=False)
def _yaml_cached(path: str, mtime: float):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_yaml(path: Path):
    """Đọc YAML, cache theo thời điểm sửa file (sửa file là tự nạp lại)."""
    return _yaml_cached(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _read_text_cached(path: str, mtime: float) -> str:
    return Path(path).read_text(encoding="utf-8")


def read_text(path: Path) -> str:
    return _read_text_cached(str(path), path.stat().st_mtime)


def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        data = json.loads(PROGRESS_FILE.read_text(encoding="utf-8"))
    else:
        data = {}
    data.setdefault("done", {})        # task id → ngày hoàn thành
    data.setdefault("cards", {})       # card id → {"box": int, "due": "YYYY-MM-DD"}
    data.setdefault("minitest", {})    # chương → điểm
    data.setdefault("notes", {})       # task id → {"text", "task", "week", "updated"}
    return data


def save_progress(data: dict) -> None:
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PROGRESS_FILE)


def today() -> dt.date:
    return dt.date.today()


def as_date(x) -> dt.date:
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x))


def weeks() -> list[dict]:
    ws = load_yaml(PLAN / "weeks.yaml")["weeks"]
    for w in ws:
        w["start"] = as_date(w["start"])
        w["end"] = w["start"] + dt.timedelta(days=6)
    return ws


WEEKDAYS = {1: "Thứ Hai", 2: "Thứ Ba", 3: "Thứ Tư", 4: "Thứ Năm", 5: "Thứ Sáu", 6: "Thứ Bảy", 7: "Chủ nhật"}


def task_days(t: dict) -> dict[int, float]:
    """{thứ: giờ} của một việc (1 = Thứ Hai). Việc chưa có trường days coi như cả tuần một khối, đặt ở Thứ Hai."""
    return {int(d): float(h) for d, h in (t.get("days") or {1: t["hours"]}).items()}


def part_key(t: dict, day: int) -> str:
    """Khóa tiến độ của một buổi; việc chỉ có một buổi dùng luôn id của việc."""
    return t["id"] if len(task_days(t)) == 1 else f"{t['id']}#{day}"


def done_hours(t: dict, progress: dict) -> float:
    if t["id"] in progress["done"]:
        return t["hours"]
    return sum(h for d, h in task_days(t).items() if part_key(t, d) in progress["done"])


def is_done(t: dict, progress: dict) -> bool:
    return t["id"] in progress["done"] or all(part_key(t, d) in progress["done"] for d in task_days(t))


def overdue_parts(progress: dict) -> list[tuple[dict, dict, int, dt.date, float]]:
    """Các buổi đã qua ngày (trước hôm nay) mà chưa tích: (tuần, việc, thứ, ngày, giờ)."""
    out = []
    for w in weeks():
        if w["start"] >= today():
            break
        for t in w["tasks"]:
            if t["id"] in progress["done"]:
                continue
            for d, h in sorted(task_days(t).items()):
                date = w["start"] + dt.timedelta(days=d - 1)
                if date < today() and part_key(t, d) not in progress["done"]:
                    out.append((w, t, d, date, h))
    return out


def current_week_index(ws: list[dict]) -> int:
    t = today()
    for i, w in enumerate(ws):
        if w["start"] <= t <= w["end"]:
            return i
    return 0 if t < ws[0]["start"] else len(ws) - 1


def chapters() -> list[dict]:
    return load_yaml(BOOK / "chapters.yaml")["chapters"]


def mock_tests() -> list[dict]:
    return load_yaml(BOOK / "chapters.yaml").get("mock_tests", [])


# ----------------------------------------------------------------- hiển thị markdown
IMG_RE = re.compile(r"^!\[(?P<alt>.*)\]\((?P<src>[^)]+)\)\s*$")


@st.cache_resource(show_spinner=False, max_entries=24)
def _video_bytes(path: str, mtime: float) -> bytes:
    """Đọc video một lần rồi giữ trong RAM (tối đa 24 video, khoảng 40 MB)."""
    return Path(path).read_bytes()


def video(path: Path, **kw) -> None:
    st.video(_video_bytes(str(path), path.stat().st_mtime), format="video/mp4", **kw)


def scene_title(chapter_manim: str | None, cls: str) -> str:
    cat = load_yaml(MANIM / "catalog.yaml") or {}
    for sc in cat.get(chapter_manim or "", {}).get("scenes", []):
        if sc["cls"] == cls:
            return sc["title"]
    return cls


def lazy_video(path: Path, title: str, key: str) -> None:
    """Video trong sách: chỉ tải khi bấm, để mở một mục có nhiều video vẫn nhanh."""
    k = f"vid_{key}"
    with st.container(border=True):
        st.caption(f"Minh họa Manim · {title}")
        if st.session_state.get(k):
            video(path, autoplay=True)
        else:
            st.button("▶ Xem video", key=f"btn_{k}", on_click=st.session_state.__setitem__, args=(k, True))


def render_markdown(text: str, chapter_manim: str | None) -> None:
    """Hiện markdown; dòng '% manim: Cảnh' thành video, dòng ảnh ![..](..) thành st.image."""
    buf: list[str] = []
    in_code = False

    def flush():
        if buf:
            st.markdown("\n".join(buf))
            buf.clear()

    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("% manim:"):
            flush()
            scene = line.split(":", 1)[1].strip()
            video_path = MANIM / "videos" / (chapter_manim or "") / f"{scene}.mp4"
            if video_path.exists():
                lazy_video(video_path, scene_title(chapter_manim, scene), f"{chapter_manim}_{scene}")
            else:
                st.info(f"Chưa có video cho cảnh {scene}. Render ở trang Manim.")
            continue
        m = IMG_RE.match(line) if not in_code else None
        if m:
            flush()
            path = (BOOK / m["src"]).resolve()
            if path.exists():
                st.image(str(path), caption=m["alt"])
            continue
        buf.append(line)
    flush()


@st.cache_data(show_spinner=False)
def split_sections(md: str) -> tuple[str, list[tuple[str, str]]]:
    """Tách chương thành (tiêu đề, [(tên mục, nội dung)]) theo các dòng '## '."""
    title, sections, cur_name, cur = "", [], None, []
    in_code = False
    for line in md.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        if not in_code and line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if not in_code and line.startswith("## "):
            if cur_name is not None:
                sections.append((cur_name, "\n".join(cur)))
            cur_name, cur = line[3:].strip(), []
        else:
            cur.append(line)
    if cur_name is not None:
        sections.append((cur_name, "\n".join(cur)))
    return title, sections


# ----------------------------------------------------------------- ghi chú của từng việc
def note_text(t: dict, progress: dict) -> str:
    return (progress["notes"].get(t["id"]) or {}).get("text", "")


def save_note(t: dict, w: dict, progress: dict, area_key: str) -> None:
    """Lưu ghi chú của một việc (dùng chung cho mọi buổi của việc đó); để trống là xóa."""
    text = st.session_state.get(area_key, "").strip()
    if text:
        progress["notes"][t["id"]] = {"text": text, "task": t["text"], "stream": t["stream"],
                                      "week": w["id"], "updated": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}
    else:
        progress["notes"].pop(t["id"], None)
    save_progress(progress)


def note_editor(t: dict, w: dict, progress: dict, key: str, height: int = 120) -> None:
    area = f"nt_{key}"
    if area not in st.session_state:
        st.session_state[area] = note_text(t, progress)
    st.text_area("Ghi chú", key=area, height=height, label_visibility="collapsed",
                 placeholder="Ý chính, chỗ còn vướng, link tài liệu… (Ctrl+Enter để lưu)",
                 on_change=save_note, args=(t, w, progress, area))
    st.caption("Tự lưu khi bấm ra ngoài ô hoặc Ctrl+Enter. Xem tất cả ở trang Ghi chú.")


def task_row(t: dict, w: dict, progress: dict, label: str, value: bool, key: str, on_change, args) -> None:
    """Một việc: ô tích + nút ghi chú; bấm nút thì ô ghi chú mở ngay dưới việc."""
    open_key = f"nopen_{key}"
    note = note_text(t, progress)
    c1, c2 = st.columns([12, 2], vertical_alignment="center")
    c1.checkbox(label, value=value, key=key, on_change=on_change, args=args)

    def flip():
        st.session_state[open_key] = not st.session_state.get(open_key, False)
        st.session_state.pop(f"nt_{key}", None)          # mở lại thì nạp bản ghi chú mới nhất

    is_open = st.session_state.get(open_key, False)
    c2.button("Đóng" if is_open else ("Ghi chú ●" if note else "Ghi chú"), key=f"nbtn_{key}",
              on_click=flip, type="tertiary", icon=":material/edit_note:", use_container_width=True)
    if is_open:
        with st.container(key=f"note_{key}"):
            note_editor(t, w, progress, key)
    elif note:
        first = note.splitlines()[0]
        more = "…" if len(first) > 140 or "\n" in note else ""
        st.markdown(f'<div class="rb-note-peek">{html.escape(first[:140])}{more}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- trang: Tuần này
@st.fragment
def page_week(progress: dict) -> None:
    ws = weeks()
    idx = current_week_index(ws)
    labels = [f"{w['title']}  ({w['start']:%d/%m} – {w['end']:%d/%m})" for w in ws]
    pick = st.selectbox("Tuần", range(len(ws)), index=idx, format_func=lambda i: labels[i])
    w = ws[pick]
    kicker(f"Tuần {pick:02d} / {len(ws) - 1:02d} · {w['start']:%d.%m} → {w['end']:%d.%m.%Y}")
    st.title(w["title"].split(" — ", 1)[-1])
    if pick == idx and ws[idx]["start"] <= today() <= ws[idx]["end"]:
        st.caption(f"Tuần hiện tại · hôm nay {today():%d/%m/%Y}")

    tasks = w["tasks"]
    done = [t for t in tasks if is_done(t, progress)]
    h_total = sum(t["hours"] for t in tasks)
    h_done = sum(done_hours(t, progress) for t in tasks)
    nxt = next((m for m in mock_tests() if as_date(m["date"]) >= today()), None)
    c1, c2, c3 = st.columns(3)
    c1.metric("Việc đã xong", f"{len(done)}/{len(tasks)}")
    c2.metric("Giờ đã học", f"{h_done:g}/{h_total:g} giờ")
    if nxt:
        c3.metric(f"Tới {nxt['name']}", f"{(as_date(nxt['date']) - today()).days} ngày")
    st.progress(h_done / h_total if h_total else 0.0)

    def toggle(t: dict, day: int | None, key: str):
        """day=None: tích cả việc (xem theo luồng); day=n: tích một buổi (xem theo ngày)."""
        on = st.session_state[key]
        parts = [part_key(t, d) for d in task_days(t)]
        if day is None:
            for k in {t["id"], *parts}:
                progress["done"].pop(k, None)
            if on:
                progress["done"][t["id"]] = today().isoformat()
        else:
            k = part_key(t, day)
            if on:
                progress["done"][k] = today().isoformat()
            else:
                progress["done"].pop(k, None)
                if k != t["id"] and t["id"] in progress["done"]:
                    # việc từng được tích cả khối: bỏ tích một buổi thì giữ các buổi còn lại
                    progress["done"].pop(t["id"])
                    for other in parts:
                        if other != k:
                            progress["done"][other] = today().isoformat()
            if all(p in progress["done"] for p in parts):
                progress["done"][t["id"]] = today().isoformat()
        save_progress(progress)

    late = overdue_parts(progress)
    if late:
        with st.container(border=True, key="overdue"):
            st.markdown(f'<div class="rb-kicker rb-warn">Quá hạn · {len(late)} buổi · '
                        f'{sum(x[4] for x in late):g} giờ</div>', unsafe_allow_html=True)
            st.caption("Các buổi đã qua mà chưa tích, kể cả của tuần trước. Làm bù rồi tích ở đây; "
                       "buổi nào bỏ hẳn thì cũng tích để dọn danh sách.")
            for lw, t, d, date, h in late:
                key = f"od_{t['id']}_d{d}"
                task_row(t, lw, progress, f"{WEEKDAYS[d]} {date:%d/%m} · {STREAMS[t['stream']]} · {t['text']} · {h:g} giờ",
                         False, key, toggle, (t, d, key))

    is_now = w["start"] <= today() <= w["end"]
    view = st.radio("Xem theo", ["Ngày", "Luồng"], horizontal=True, key="week_view")
    if view == "Ngày":
        st.caption("Thứ Hai đến Thứ Bảy chia đều giờ của tuần; Chủ nhật để nghỉ hoặc làm bù, trừ khi có đề thi. "
                   "Việc dài được chia nhiều buổi, mỗi buổi tích riêng. Việc chưa xong hôm nay thì làm bù vào ngày sau.")
        for d, dname in WEEKDAYS.items():
            day_tasks = [t for t in tasks if d in task_days(t)]
            date = w["start"] + dt.timedelta(days=d - 1)
            today_mark = " · hôm nay" if date == today() else ""
            if not day_tasks:
                if d == 7:
                    st.markdown(f"**{dname} {date:%d/%m}**{today_mark} · nghỉ hoặc làm bù")
                continue
            h_day = sum(task_days(t)[d] for t in day_tasks)
            with st.expander(f"{dname} {date:%d/%m}{today_mark} · {h_day:g} giờ",
                             expanded=(date == today()) or (not is_now and d == 1)):
                for t in day_tasks:
                    td = task_days(t)
                    n = len(td)
                    label = f"{STREAMS[t['stream']]} · {t['text']} · {td[d]:g} giờ"
                    if n > 1:
                        label += f" (buổi {sorted(td).index(d) + 1}/{n} của việc {t['hours']:g} giờ)"
                    key = f"cb_{t['id']}_d{d}"
                    task_row(t, w, progress, label, part_key(t, d) in progress["done"] or t["id"] in progress["done"],
                             key, toggle, (t, d, key))
    else:
        for skey, name in STREAMS.items():
            group = [t for t in tasks if t["stream"] == skey]
            if not group:
                continue
            st.subheader(name)
            for t in group:
                key = f"cb_{t['id']}"
                task_row(t, w, progress, f"{t['text']} · {t['hours']:g} giờ", is_done(t, progress),
                         key, toggle, (t, None, key))

    st.divider()
    st.caption("Kế hoạch nằm ở plan/weeks.yaml. Chạy python plan/chia_ngay.py để chia lại việc theo ngày sau khi sửa lịch.")


# ----------------------------------------------------------------- trang: Ghi chú
@st.fragment
def page_notes(progress: dict) -> None:
    kicker("Sổ ghi chép")
    st.title("Ghi chú")
    st.caption("Tổng hợp ghi chú bạn viết trong từng việc ở trang Tuần này, xếp theo tuần. Sửa ở đây hay trong việc đều được.")
    ws = weeks()
    by_id = {t["id"]: (w, t) for w in ws for t in w["tasks"]}
    notes = progress["notes"]
    if not notes:
        st.info("Chưa có ghi chú nào. Ở trang Tuần này, bấm Ghi chú bên phải một việc để viết.")
        return
    c1, c2, c3 = st.columns([3, 2, 2])
    q = c1.text_input("Tìm", placeholder="Tìm trong ghi chú và tên việc")
    streams = c2.multiselect("Luồng", list(STREAMS), format_func=lambda k: STREAMS[k], placeholder="Tất cả")
    order = c3.radio("Sắp xếp", ["Theo tuần", "Mới sửa"], horizontal=True)

    items = []
    for tid, n in notes.items():
        w, t = by_id.get(tid, (None, {"id": tid, "text": n.get("task", tid), "stream": n.get("stream", "chung")}))
        if streams and t["stream"] not in streams:
            continue
        if q and q.lower() not in (n["text"] + " " + t["text"]).lower():
            continue
        items.append((w, t, n))
    week_pos = {w["id"]: i for i, w in enumerate(ws)}
    if order == "Mới sửa":
        items.sort(key=lambda x: x[2].get("updated", ""), reverse=True)
    else:
        items.sort(key=lambda x: (week_pos[x[0]["id"]] if x[0] else 10**6, x[1]["id"]))

    st.markdown(f'<div class="rb-kicker">{len(items)} / {len(notes)} ghi chú</div>', unsafe_allow_html=True)
    lines = ["# Ghi chú — Sổ tay Residency", ""]
    last_week = object()
    for w, t, n in items:
        wid = w["id"] if w else None
        if order == "Theo tuần" and wid != last_week:
            st.subheader(w["title"] if w else "Việc không còn trong kế hoạch")
            last_week = wid
        lines += [f"## {w['title'] if w else '—'} · {t['text']}", "", n["text"], ""]
        ek = f"nedit_{t['id']}"
        with st.container(border=True, key=f"nc_{t['id']}"):
            done = " · ✓ đã xong" if w and is_done(t, progress) else ""
            st.caption(f"{STREAMS.get(t['stream'], t['stream'])} · sửa {n.get('updated', '')}{done}")
            st.markdown(f"**{t['text']}**")
            if w and st.session_state.get(ek):
                note_editor(t, w, progress, f"pg_{t['id']}", height=180)
                st.button("Xong", key=f"ndone_{t['id']}", on_click=st.session_state.__setitem__, args=(ek, False))
                continue
            st.markdown(n["text"].replace("\n", "  \n"))       # giữ xuống dòng như lúc viết
            a, b, _ = st.columns([1, 1, 5])

            def edit(k=ek, area=f"nt_pg_{t['id']}"):
                st.session_state[k] = True
                st.session_state.pop(area, None)        # nạp bản mới nhất vào ô sửa

            def delete(tid=t["id"]):
                progress["notes"].pop(tid, None)
                save_progress(progress)

            if w:
                a.button("Sửa", key=f"nedb_{t['id']}", type="tertiary", icon=":material/edit:", on_click=edit)
            b.button("Xóa", key=f"ndel_{t['id']}", type="tertiary", icon=":material/delete:", on_click=delete)
    st.divider()
    st.download_button("Tải tất cả ghi chú (.md)", "\n".join(lines).encode("utf-8"),
                       file_name=f"ghi-chu-{today():%Y%m%d}.md", mime="text/markdown", icon=":material/download:")


# ----------------------------------------------------------------- trang: Sách
def page_book() -> None:
    chs = chapters()
    names = [c["title"] + ("" if c["status"] == "ready" else "  (chưa viết)") for c in chs]
    default = next((i for i, c in enumerate(chs) if c["id"] == "chuong-01"), 0)
    i = st.sidebar.selectbox("Chương", range(len(chs)), index=default, format_func=lambda k: names[k])
    ch = chs[i]
    if ch["status"] != "ready":
        st.title(ch["title"])
        st.info("Chương này chưa viết. Sách được viết cuốn chiếu, luôn đi trước tiến độ học 1–2 chương.")
        return
    md = read_text(BOOK / ch["file"])
    title, sections = split_sections(md)
    head = title or ch["title"]
    kicker(head.split(" — ")[0] if " — " in head else "Sách")
    st.title(head.split(" — ", 1)[-1])
    if not sections:
        render_markdown(md, ch.get("manim"))
        return
    # Mặc định chỉ vẽ một mục (nhanh); "Cả chương" để cuối vì chương dài hàng trăm KB làm trình duyệt chậm
    sec_names = [s[0] for s in sections] + ["Cả chương (chậm với chương dài)"]
    s = st.sidebar.radio("Mục", sec_names, key=f"sec_{ch['id']}")
    chosen = sections if s.startswith("Cả chương") else [x for x in sections if x[0] == s]
    if len(chosen) == 1 and len(sections) > 1:
        idx = [x[0] for x in sections].index(chosen[0][0])
        sec_key = f"sec_{ch['id']}"

        def go(name: str):
            st.session_state[sec_key] = name

        nav_prev, nav_next = st.columns(2)
        if idx > 0:
            nav_prev.button(f"← {sections[idx - 1][0]}", on_click=go, args=(sections[idx - 1][0],),
                            key="prev_top", type="tertiary")
        if idx < len(sections) - 1:
            nav_next.button(f"{sections[idx + 1][0]} →", on_click=go, args=(sections[idx + 1][0],),
                            key="next_top", type="tertiary")
    for name, body in chosen:
        st.header(name)
        if name.startswith("Lời giải"):
            st.warning("Chỉ mở sau khi đã tự làm ít nhất 20 phút.")
            with st.expander("Hiện lời giải"):
                render_markdown(body, ch.get("manim"))
        else:
            render_markdown(body, ch.get("manim"))


# ----------------------------------------------------------------- trang: Lab
JUPYTER_PORT = 8866


@st.cache_resource
def jupyter_server() -> dict:
    """Khởi động JupyterLab nền một lần (chỉ nghe 127.0.0.1, có token ngẫu nhiên) để nhúng vào app."""
    import secrets
    import socket
    token = secrets.token_urlsafe(24)
    with socket.socket() as sock:
        sock.settimeout(0.3)
        if sock.connect_ex(("127.0.0.1", JUPYTER_PORT)) == 0:
            return {"ok": False, "error": f"Cổng {JUPYTER_PORT} đang bị chương trình khác dùng."}
    app_port = st.get_option("server.port")
    csp = f"frame-ancestors 'self' http://localhost:{app_port} http://127.0.0.1:{app_port}"
    cmd = [sys.executable, "-m", "jupyterlab", "--no-browser", "--ServerApp.ip=127.0.0.1",
           f"--ServerApp.port={JUPYTER_PORT}", "--ServerApp.port_retries=0",
           f"--ServerApp.token={token}", "--ServerApp.password=",
           f"--ServerApp.root_dir={ROOT}",
           f"--ServerApp.tornado_settings={{'headers': {{'Content-Security-Policy': \"{csp}\"}}}}",
           "--ServerApp.allow_origin=", f"--LabServerApp.app_settings_dir={ROOT / 'app' / 'jupyter_settings'}", "--LabApp.news_url=", "--LabApp.check_for_updates_class=jupyterlab.NeverCheckForUpdate"]
    if hasattr(os, "geteuid") and os.geteuid() == 0:           # chỉ gặp khi chạy thử trong container Linux
        cmd.append("--allow-root")
    flags = 0x08000000 if sys.platform == "win32" else 0      # CREATE_NO_WINDOW
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=flags)
    import atexit
    atexit.register(lambda: proc.poll() is None and proc.terminate())
    return {"ok": True, "token": token, "proc": proc}


def jupyter_ready(timeout: float = 40.0) -> dict:
    import socket
    import time
    info = jupyter_server()
    if not info["ok"]:
        return info
    t0 = time.time()
    while time.time() - t0 < timeout:
        if info["proc"].poll() is not None:
            jupyter_server.clear()
            return {"ok": False, "error": "JupyterLab thoát ngay khi khởi động (thiếu gói jupyterlab trong môi trường? "
                                          "chạy lại setup.bat)."}
        with socket.socket() as sock:
            sock.settimeout(0.3)
            if sock.connect_ex(("127.0.0.1", JUPYTER_PORT)) == 0:
                return info
        time.sleep(0.4)
    return {"ok": False, "error": "JupyterLab khởi động quá lâu."}


def jupyter_url(path: Path, token: str) -> str:
    rel = path.resolve().relative_to(ROOT).as_posix()
    return f"http://localhost:{JUPYTER_PORT}/lab/tree/{rel}?token={token}"


@st.cache_data(show_spinner=False)
def _cells_cached(path: str, mtime: float) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["cells"]


def notebook_cells(nb: Path) -> list[dict]:
    return _cells_cached(str(nb), nb.stat().st_mtime)


def page_lab() -> None:
    import streamlit.components.v1 as components
    kicker("Thực hành")
    st.title("Lab code")
    st.write("Mỗi chương có hai notebook: **lab.ipynb** có chỗ `# TODO` để bạn tự viết, kèm ô kiểm tra tự động; "
             "**loigiai.ipynb** là bản đã chạy kiểm. Nút **Mở và sửa code ngay trong app** nhúng JupyterLab vào trang này: "
             "bạn sửa, chạy ô code và lưu thẳng vào file trong thư mục `labs/`.")
    kind = st.segmented_control("Loại", ["Lab theo chương", "Đề thi thử"], default="Lab theo chương",
                                label_visibility="collapsed")
    if kind == "Đề thi thử":
        page_mock_files(components)
        return
    chs = [c for c in chapters() if c.get("lab")]
    if not chs:
        st.info("Chưa có lab nào.")
        return
    ch = st.selectbox("Chương", chs, format_func=lambda c: c["title"])
    folder = LABS / ch["lab"]
    for nb in sorted(folder.glob("*.ipynb")):
        is_sol = nb.stem.startswith("loigiai")
        key = f"open_{nb}"
        with st.container(border=True):
            st.subheader(("Lời giải — " if is_sol else "Bài lab — ") + nb.name)
            if is_sol:
                st.caption("Chỉ mở sau khi đã tự làm. Bí quá 20 phút mới mở.")
            c1, c2 = st.columns([1, 1])
            if c1.button("Mở và sửa code ngay trong app", key=f"btn_{key}", type="primary"):
                st.session_state["lab_open"] = str(nb)
            if st.session_state.get("lab_open") == str(nb):
                if c2.button("Đóng trình soạn thảo", key=f"close_{key}"):
                    st.session_state["lab_open"] = None
                    st.rerun()
                with st.spinner("Đang khởi động JupyterLab (lần đầu mất vài giây)..."):
                    info = jupyter_ready()
                if not info["ok"]:
                    st.error(info["error"])
                else:
                    url = jupyter_url(nb, info["token"])
                    components.iframe(url, height=820, scrolling=False)
                    st.caption("Nhớ lưu (Ctrl+S) trước khi đóng. Cần màn hình rộng hơn? "
                               f"[Mở trong cửa sổ riêng]({url}).")
            if st.toggle("Xem nhanh nội dung (chỉ đọc)", key=f"prev_{nb}"):
                cells = notebook_cells(nb)
                for c in cells:
                    src = "".join(c["source"])
                    if c["cell_type"] == "markdown":
                        st.markdown(src)
                    else:
                        st.code(src, language="python")


MOCK_HELP = {
    "bai_lam_mau.py": "File khung để bạn viết bài phần lập trình.",
    "cham_phan_c.py": "Bộ chấm phần C. Chạy: python labs/{d}/cham_phan_c.py",
    "cham_coding.py": "Bộ chấm phần coding. Chạy: python labs/{d}/cham_coding.py",
}


def page_mock_files(components) -> None:
    """File code của ba đề thi thử (khung bài làm, bộ chấm)."""
    st.write("Mỗi đề có file khung `bai_lam_mau.py` và bộ chấm tự động. Mở file trong app để làm bài, "
             "rồi chạy bộ chấm trong Anaconda Prompt.")
    dirs = sorted(LABS.glob("thi-thu-*"))
    d = st.selectbox("Đề", dirs, format_func=lambda p: p.name.replace("thi-thu-", "Đề thi thử "))
    for f in sorted(d.glob("*.py")):
        with st.container(border=True):
            st.subheader(f.name)
            st.caption(MOCK_HELP.get(f.name, "").format(d=d.name))
            if st.button("Mở và sửa trong app", key=f"open_{f}", type="primary"):
                st.session_state["lab_open"] = str(f)
            if st.session_state.get("lab_open") == str(f):
                info = jupyter_ready()
                if info["ok"]:
                    components.iframe(jupyter_url(f, info["token"]), height=720)
                else:
                    st.error(info["error"])
            if st.toggle("Xem code (chỉ đọc)", key=f"view_{f}"):
                st.code(read_text(f), language="python")
    if (d / "nguoi-phong-van.md").exists():
        st.info("Đề này có `nguoi-phong-van.md` dành cho người phỏng vấn. App không hiện file đó: "
                "bạn chỉ mở sau buổi 2.")


# ----------------------------------------------------------------- trang: Manim
def scene_classes(path: Path) -> dict[str, str]:
    return _scene_classes_cached(str(path), path.stat().st_mtime)


@st.cache_data(show_spinner=False)
def _scene_classes_cached(path_str: str, mtime: float) -> dict[str, str]:
    """Tên lớp Scene → mã nguồn của lớp, đọc bằng ast."""
    path = Path(path_str)
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
                getattr(b, "id", getattr(b, "attr", "")).endswith("Scene") for b in node.bases):
            out[node.name] = ast.get_source_segment(src, node) or ""
    return out


def render_scene(py_file: Path, cls: str, out_mp4: Path, quality: str = "-qm") -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "-m", "manim", quality, "--disable_caching", "--media_dir", tmp, str(py_file), cls]
        proc = subprocess.run(cmd, cwd=str(py_file.parent), capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        found = [p for p in Path(tmp).rglob(f"{cls}.mp4") if "partial_movie_files" not in p.parts]
        if proc.returncode != 0 or not found:
            return False, (proc.stderr or proc.stdout)[-3000:]
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(found[0], out_mp4)
        return True, ""


TEMPLATE = '''"""Cảnh của tôi. Render ở trang Manim của app."""
import sys
from manim import *

FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"


class PowerIteration(Scene):
    def construct(self):
        title = Text("Power iteration", font=FONT, font_size=34).to_edge(UP)
        self.play(Write(title))
        # TODO: vẽ vector v₀, áp A rồi chuẩn hóa 6 lần, hiện góc tới vector riêng (1, 1)/√2
        self.wait(1)
'''


def page_manim() -> None:
    kicker("Trực quan hóa")
    st.title("Minh họa Manim")
    cat = load_yaml(MANIM / "catalog.yaml") or {}
    tab_view, tab_sol, tab_mine = st.tabs(["Cảnh minh họa của sách", "Lời giải bài dựng cảnh", "Cảnh của tôi"])
    with tab_sol:
        sols = sorted((MANIM / "loigiai").glob("chuong*.py"))
        st.write("Lời giải mẫu cho bài dựng cảnh cuối mỗi chương. Chỉ mở sau khi đã tự làm xong cảnh của bạn.")
        if sols:
            f = st.selectbox("Chương", sols, format_func=lambda p: p.stem.replace("chuong", "Chương ", 1).replace("_", " · ", 1).replace("_", " "))
            classes = scene_classes(f)
            st.code(read_text(f), language="python")
            out = MANIM / "cua-toi" / "videos" / f"loigiai_{f.stem}.mp4"
            if classes and st.button("Render lời giải (480p)", key=f"rsol_{f.stem}"):
                with st.spinner("Đang render…"):
                    ok, err = render_scene(f, next(iter(classes)), out, "-ql")
                if not ok:
                    st.error(err)
            if out.exists():
                video(out)
    with tab_view:
        if not cat:
            st.info("Chưa có cảnh nào.")
        else:
            key = st.selectbox("Chương", list(cat), format_func=lambda k: k.replace("chuong", "Chương "))
            entry = cat[key]
            py = MANIM / entry["file"]
            sources = scene_classes(py)
            scenes = entry["scenes"]
            pick = st.selectbox("Cảnh", range(len(scenes)), key=f"scene_{key}",
                                format_func=lambda i: f"{scenes[i]['section']} · {scenes[i]['title']}")
            for sc in [scenes[pick]]:          # chỉ nạp một video mỗi lần cho nhẹ trình duyệt
                with st.container(border=True):
                    st.subheader(f"{sc['section']} · {sc['title']}")
                    st.caption(sc["desc"])
                    vpath = MANIM / "videos" / key / f"{sc['cls']}.mp4"
                    if vpath.exists():
                        video(vpath)
                    else:
                        st.info("Chưa có video — bấm Render.")
                    if st.toggle("Xem code", key=f"code_{key}_{sc['cls']}"):
                        st.code(sources.get(sc["cls"], "# không tìm thấy lớp"), language="python")
                    if st.button("Render lại (720p)", key=f"r_{key}_{sc['cls']}"):
                        with st.spinner("Đang render, thường mất 10–60 giây…"):
                            ok, err = render_scene(py, sc["cls"], vpath)
                        st.success("Xong.") if ok else st.error(err)
    with tab_mine:
        mine = MANIM / "cua-toi"
        mine.mkdir(exist_ok=True)
        files = sorted(mine.glob("*.py"))
        st.write("Đặt file cảnh của bạn trong `manim/cua-toi/`. Chọn file và lớp cảnh rồi bấm Render.")
        if not files:
            if st.button("Tạo file mẫu cho bài dựng cảnh chương 1"):
                (mine / "chuong01_power_iteration.py").write_text(TEMPLATE, encoding="utf-8")
                st.rerun()
            return
        f = st.selectbox("File", files, format_func=lambda p: p.name)
        try:
            classes = scene_classes(f)
        except SyntaxError as e:
            st.error(f"File có lỗi cú pháp: {e}")
            return
        if not classes:
            st.warning("Không tìm thấy lớp nào kế thừa Scene trong file này.")
            return
        cls = st.selectbox("Cảnh", list(classes))
        quality = st.radio("Chất lượng", ["-ql (480p, nhanh)", "-qm (720p)"], horizontal=True)
        out = mine / "videos" / f"{cls}.mp4"
        if st.button("Render cảnh của tôi"):
            with st.spinner("Đang render…"):
                ok, err = render_scene(f, cls, out, quality.split()[0])
            if not ok:
                st.error(err)
        if out.exists():
            video(out)


# ----------------------------------------------------------------- trang: Ôn tập
def load_cards() -> list[dict]:
    files = sorted(CARDS.glob("*.csv"))
    return _cards_cached(tuple((str(f), f.stat().st_mtime) for f in files))


@st.cache_data(show_spinner=False)
def _cards_cached(files: tuple) -> list[dict]:
    cards = []
    for f in (Path(x[0]) for x in files):
        with f.open(encoding="utf-8", newline="") as fh:
            for i, row in enumerate(csv.reader(fh)):
                if len(row) >= 2:
                    cards.append({"id": f"{f.stem}:{i}", "deck": f.stem, "front": row[0], "back": row[1]})
    return cards


@st.fragment
def page_review(progress: dict) -> None:
    kicker("Lặp lại ngắt quãng · Leitner")
    st.title("Ôn tập flashcard")
    cards = load_cards()
    decks = sorted({c["deck"] for c in cards})
    deck = st.selectbox("Bộ thẻ", ["Tất cả"] + decks)
    pool = [c for c in cards if deck == "Tất cả" or c["deck"] == deck]
    state = lambda c: progress["cards"].get(c["id"], {"box": 1, "due": today().isoformat()})
    due = [c for c in pool if as_date(state(c)["due"]) <= today()]
    import pandas as pd
    boxes = pd.Series([state(c)["box"] for c in pool]).value_counts().reindex(range(1, 6), fill_value=0)
    c1, c2 = st.columns([1, 2])
    c1.metric("Thẻ đến hạn hôm nay", len(due))
    c2.bar_chart(pd.DataFrame({"Số thẻ": boxes.values}, index=[f"Hộp {b}" for b in boxes.index]))

    qkey = f"queue_{deck}"
    if qkey not in st.session_state or st.session_state.get(f"{qkey}_day") != today().isoformat():
        st.session_state[qkey] = [c["id"] for c in due]
        st.session_state[f"{qkey}_day"] = today().isoformat()
    queue = st.session_state[qkey]
    if not queue:
        st.success("Hết thẻ cần ôn hôm nay.")
        return
    card = next(c for c in cards if c["id"] == queue[0])
    with st.container(border=True):
        st.caption(f"Còn {len(queue)} thẻ · hộp {state(card)['box']}")
        st.markdown(f"### {card['front']}")
        if st.session_state.get("flipped") == card["id"]:
            st.markdown(f"**{card['back']}**")
            a, b = st.columns(2)

            def answer(ok: bool):
                s = state(card)
                box = min(s["box"] + 1, 5) if ok else 1
                progress["cards"][card["id"]] = {
                    "box": box, "due": (today() + dt.timedelta(days=LEITNER_DAYS[box])).isoformat()}
                save_progress(progress)
                queue.pop(0)
                if not ok:
                    queue.append(card["id"])       # quên: ôn lại cuối lượt hôm nay
                st.session_state["flipped"] = None

            a.button("Nhớ", on_click=answer, args=(True,), use_container_width=True)
            b.button("Quên", on_click=answer, args=(False,), use_container_width=True)
        else:
            st.button("Lật thẻ", on_click=lambda: st.session_state.update(flipped=card["id"]))


# ----------------------------------------------------------------- trang: Tiến độ
@st.fragment
def page_progress(progress: dict) -> None:
    kicker("Thống kê")
    st.title("Tiến độ")
    roadmap = PLAN / "lo-trinh.png"
    if roadmap.exists():
        with st.expander("Lộ trình 49 tuần", expanded=True):
            st.image(str(roadmap))
    ws = weeks()
    rows = []
    for w in ws:
        plan_h = sum(t["hours"] for t in w["tasks"])
        done_h = sum(done_hours(t, progress) for t in w["tasks"])
        rows.append({"Tuần": w["start"].strftime("%d/%m"), "Kế hoạch (giờ)": plan_h, "Đã làm (giờ)": done_h})
    import pandas as pd
    df = pd.DataFrame(rows).set_index("Tuần")
    st.subheader("Giờ học theo tuần")
    st.bar_chart(df, stack=False)

    st.subheader("Buổi quá hạn")
    late = overdue_parts(progress)
    if late:
        st.caption(f"{len(late)} buổi, {sum(x[4] for x in late):g} giờ. Tích ở trang Tuần này.")
        for w, t, d, date, h in late:
            st.write(f"- {WEEKDAYS[d]} {date:%d/%m} · {STREAMS[t['stream']]} · {t['text']} · {h:g} giờ")
    else:
        st.write("Không có buổi nào quá hạn.")

    st.subheader("Điểm mini-test (thang 30)")
    st.caption("Từ 24: sang chương sau · 18 đến dưới 24: ôn lại mục sai rồi làm lại sau 3 ngày · dưới 18: học lại chương.")
    for ch in [c for c in chapters() if c["status"] == "ready" and c["id"].startswith("chuong")]:
        cur = progress["minitest"].get(ch["id"])
        val = st.number_input(ch["title"], 0, 30, value=int(cur) if cur is not None else 0, key=f"mt_{ch['id']}")
        if st.button("Lưu điểm", key=f"save_{ch['id']}"):
            progress["minitest"][ch["id"]] = int(val)
            save_progress(progress)
            msg = ("Đạt — sang chương sau." if val >= 24 else
                   "Ôn lại các mục ứng với câu sai, làm lại sau 3 ngày." if val >= 18 else "Nên học lại chương.")
            st.success(f"Đã lưu {val}/30. {msg}")


# ----------------------------------------------------------------- khung chính
PAGES = {
    "Tuần này": page_week,
    "Ghi chú": page_notes,
    "Sách": page_book,
    "Lab": page_lab,
    "Manim": page_manim,
    "Ôn tập": page_review,
    "Tiến độ": page_progress,
}


def sidebar_status(progress: dict) -> None:
    """Khối trạng thái nhỏ: tuần hiện tại, đề thi kế tiếp, phần trăm giờ đã học của cả lộ trình."""
    ws = weeks()
    i = current_week_index(ws)
    total = sum(t["hours"] for w in ws for t in w["tasks"])
    done = sum(done_hours(t, progress) for w in ws for t in w["tasks"])
    pct = done / total if total else 0
    nxt = next((m for m in mock_tests() if as_date(m["date"]) >= today()), None)
    rows = [f"Hôm nay <b>{today():%d.%m.%Y}</b>", f"Tuần <b>{i:02d} / {len(ws) - 1:02d}</b>"]
    if nxt:
        rows.append(f"{nxt['name']} <b>T−{(as_date(nxt['date']) - today()).days}</b>")
    rows.append(f"Lộ trình <b>{pct:.1%}</b>")
    n_late = len(overdue_parts(progress))
    if n_late:
        rows.append(f'<span class="rb-warn">Quá hạn <b>{n_late} buổi</b></span>')
    st.markdown('<div class="rb-status">' + "<br>".join(rows) +
                f'<div class="rb-bar"><i style="width:{max(pct, .01):.1%}"></i></div></div>', unsafe_allow_html=True)


def main() -> None:
    progress = load_progress()
    with st.sidebar:
        st.markdown('<div class="rb-brand">AI Residency · NLP</div><div class="rb-title">Sổ tay luyện thi</div>',
                    unsafe_allow_html=True)
        with st.container(key="nav"):
            page = st.radio("Trang", list(PAGES), label_visibility="collapsed")
        sidebar_status(progress)
        st.divider()
    fn = PAGES[page]
    if page in ("Tuần này", "Ghi chú", "Ôn tập", "Tiến độ"):
        fn(progress)
    else:
        fn()


main()
