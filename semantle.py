from pathlib import Path
import gzip
import html
import random
import re

import numpy as np
import streamlit as st


# Hosting: keep vectors50k.npz next to this script.
# Also supports the original Windows MySemantle folder.
BASE = Path(__file__).resolve().parent
LOCAL_BASE = Path.home() / "MySemantle"
if not (BASE / "vectors50k.npz").exists() and not (BASE / "cc.ko.300.vec.gz").exists():
    if (LOCAL_BASE / "vectors50k.npz").exists() or (LOCAL_BASE / "cc.ko.300.vec.gz").exists():
        BASE = LOCAL_BASE

SOURCE = BASE / "cc.ko.300.vec.gz"
CACHE = BASE / "vectors50k.npz"

st.set_page_config(page_title="나만의 꼬맨틀", layout="centered")


# Display-only changes. The original word vectors, answer pool, cosine
# similarity, ranks, three hints and one-word input behavior are unchanged.
st.markdown(
    """
<style>
    :root {
      color-scheme: dark;
      --sem-bg: #15171b;
      --sem-surface: #202329;
      --sem-line: #30343b;
      --sem-text: #f0f2f3;
      --sem-muted: #a6adb7;
      --sem-green: #a7dfc7;
    }
    .stApp, [data-testid="stAppViewContainer"] {
      background: var(--sem-bg);
      color: var(--sem-text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stDecoration"] { display: none; }
    .block-container {
      max-width: 690px;
      padding: 2.6rem 1.5rem 2.5rem;
    }
    .sem-brand {
      margin: 0 0 4px;
      color: #d7dbe0;
      font: 600 15px/1.4 system-ui, "Malgun Gothic", sans-serif;
      letter-spacing: -.2px;
    }
    .sem-description {
      color: var(--sem-muted);
      font-size: 12px;
      line-height: 1.5;
      margin-bottom: 4px;
    }
    .sem-metrics {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      border-block: 1px solid var(--sem-line);
      padding: 16px 0;
      margin-top: 1px;
      font-variant-numeric: tabular-nums;
    }
    .sem-metric {
      min-width: 0;
      padding: 0 14px;
    }
    .sem-metric:first-child { padding-left: 0; }
    .sem-metric + .sem-metric { border-left: 1px solid var(--sem-line); }
    .sem-metric-label {
      font-size: 12px;
      color: var(--sem-muted);
      white-space: nowrap;
      margin-bottom: 5px;
    }
    .sem-metric-value {
      color: var(--sem-text);
      font-size: 26px;
      font-weight: 650;
      line-height: 1.2;
      letter-spacing: -.7px;
    }
    .sem-metric-value.best { color: var(--sem-green); }
    .sem-field-label {
      color: #c6cbd1;
      font-size: 12px;
      font-weight: 500;
      margin-top: 5px;
      margin-bottom: -8px;
    }
    [data-testid="stForm"] {
      padding: 0;
      border: 0;
      background: transparent;
    }
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
      gap: .5rem;
      flex-wrap: nowrap;
      align-items: stretch;
    }
    [data-testid="stForm"] [data-testid="stColumn"]:first-child {
      min-width: 0;
      flex: 1 1 0% !important;
      width: auto !important;
    }
    [data-testid="stForm"] [data-testid="stColumn"]:last-child {
      flex: 0 0 92px !important;
      width: 92px !important;
      min-width: 0;
    }
    [data-testid="stTextInput"] [data-baseweb="input"] {
      background: var(--sem-surface);
      border: 1px solid #434b51;
      border-radius: 9px;
      box-shadow: none;
    }
    [data-testid="stTextInput"] [data-baseweb="base-input"] {
      background: transparent;
    }
    [data-testid="stTextInput"] input {
      min-height: 46px;
      background: transparent;
      color: var(--sem-text);
      font-size: 16px;
      caret-color: var(--sem-green);
    }
    [data-testid="stTextInput"] input::placeholder { color: #9da4ae; }
    [data-testid="stTextInput"] [data-baseweb="input"]:focus-within {
      border-color: var(--sem-green);
      box-shadow: 0 0 0 2px rgba(167,223,199,.13);
    }
    [data-testid="stFormSubmitButton"] button {
      min-height: 48px;
      border-radius: 9px;
      border: 1px solid var(--sem-green);
      background: var(--sem-green);
      color: #15291f;
      font-weight: 700;
    }
    [data-testid="stFormSubmitButton"] button:hover:not(:disabled) {
      background: #bee9d8;
      color: #15291f;
      border-color: #bee9d8;
    }
    [data-testid="stButton"] button {
      background: #1b1e24;
      color: #d7dbe0;
      border: 1px solid #404650;
      border-radius: 8px;
      min-height: 37px;
    }
    [data-testid="stButton"] button:hover:not(:disabled) {
      border-color: #a7dfc7;
      background: #25332e;
      color: var(--sem-green);
    }
    [data-testid="stButton"] button:disabled,
    [data-testid="stFormSubmitButton"] button:disabled {
      opacity: .45;
      cursor: not-allowed;
    }
    .st-key-game_actions [data-testid="stHorizontalBlock"] {
      flex-wrap: nowrap;
      gap: .5rem;
    }
    .st-key-game_actions [data-testid="stColumn"] {
      min-width: 0;
      flex: 1 1 0% !important;
      width: auto !important;
    }
    .sem-status {
      color: #c9d9d2;
      padding: 10px 12px;
      border: 1px solid #35463f;
      background: #1c2723;
      border-radius: 8px;
      font-size: 13px;
      word-break: keep-all;
      overflow-wrap: anywhere;
    }
    .sem-status.result { color: var(--sem-green); }
    .sem-success {
      border: 1px solid #537b69;
      background: #20352b;
      border-radius: 10px;
      color: #c9f0dd;
      padding: 18px 14px;
      text-align: center;
      font-size: 21px;
      font-weight: 650;
    }
    .sem-hints {
      padding: 12px 14px;
      border: 1px solid #454134;
      background: #28261f;
      border-radius: 8px;
      font-size: 13px;
      color: #e4d7b4;
      line-height: 1.7;
    }
    .sem-history-top {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      padding-top: 18px;
      margin-bottom: 12px;
      border-top: 1px solid var(--sem-line);
    }
    .sem-history-title {
      color: var(--sem-text);
      font-size: 15px;
      font-weight: 650;
    }
    .sem-history-sort {
      color: var(--sem-muted);
      font-size: 11px;
      white-space: nowrap;
    }
    .sem-table {
      width: 100% !important;
      table-layout: fixed;
      border-collapse: separate !important;
      border-spacing: 0 !important;
      border: 0 !important;
      font-size: 13px;
      line-height: 1.45;
      color: #d7dbe0;
      font-variant-numeric: tabular-nums;
    }
    .sem-table th {
      text-align: left;
      padding: 10px 8px !important;
      background: #1e2127 !important;
      color: var(--sem-muted) !important;
      border: 0 !important;
      border-bottom: 1px solid var(--sem-line) !important;
      font-size: 11px;
      font-weight: 500;
    }
    .sem-table th:first-child { border-radius: 7px 0 0 0; }
    .sem-table th:last-child { border-radius: 0 7px 0 0; }
    .sem-table td {
      padding: 12px 8px !important;
      border: 0 !important;
      border-bottom: 1px solid #292d33 !important;
      color: #d7dbe0;
      vertical-align: middle;
      overflow-wrap: anywhere;
    }
    .sem-table td:first-child { color: var(--sem-muted); font-size: 12px; }
    .sem-table th:last-child, .sem-table td:last-child { text-align: right; }
    .sem-table td:last-child { font-size: 12px; }
    .sem-table tr.sem-best-row td {
      background: #1d2a27 !important;
    }
    .sem-table tr.sem-best-row td:nth-child(2),
    .sem-table tr.sem-best-row .sem-score {
      color: var(--sem-green);
      font-weight: 650;
    }
    .sem-sim {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 46px;
      align-items: center;
      gap: 8px;
    }
    .sem-track {
      display: block;
      height: 7px;
      border-radius: 5px;
      background: #34393f;
      overflow: hidden;
    }
    .sem-track span {
      height: 100%;
      display: block;
      border-radius: inherit;
    }
    .sem-score { text-align: right; }
    .sem-recent {
      display: inline-block;
      margin-left: 5px;
      width: 6px;
      height: 6px;
      background: var(--sem-green);
      border-radius: 50%;
      vertical-align: middle;
    }
    .sem-empty {
      padding: 32px 12px;
      border: 1px dashed #383d45;
      border-radius: 9px;
      text-align: center;
      color: var(--sem-muted);
      font-size: 13px;
    }
    @media (max-width: 480px) {
      .block-container { padding: 2rem .85rem 1.5rem; }
      .sem-metric { padding-inline: 9px; }
      .sem-metric-label { font-size: 11px; }
      .sem-metric-value { font-size: 23px; }
      .sem-table th, .sem-table td { padding-inline: 5px !important; }
      .sem-sim { grid-template-columns: minmax(0, 1fr) 41px; gap: 4px; }
      [data-testid="stForm"] [data-testid="stColumn"]:last-child {
        flex-basis: 70px !important;
        width: 70px !important;
      }
      .st-key-game_actions [data-testid="stButton"] button {
        padding-inline: .35rem;
        font-size: 13px;
      }
    }
    @media (prefers-reduced-motion: reduce) {
      * { animation-duration: 0s !important; transition-duration: 0s !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load():
    if not CACHE.exists():
        words, vectors, seen = [], [], set()
        with gzip.open(SOURCE, "rt", encoding="utf-8") as f:
            next(f)
            for line in f:
                word, _, rest = line.partition(" ")
                if not re.fullmatch("[가-힣]{1,12}", word) or word in seen:
                    continue
                v = np.fromstring(rest, sep=" ", dtype=np.float32)
                if v.size != 300 or not np.isfinite(v).all():
                    continue
                norm = np.linalg.norm(v)
                if norm == 0:
                    continue
                words.append(word)
                vectors.append(v / norm)
                seen.add(word)
                if len(words) >= 50000:
                    break
        np.savez(CACHE, words=np.array(words), vectors=np.stack(vectors))
    with np.load(CACHE, allow_pickle=False) as d:
        words = d["words"].tolist()
        vectors = d["vectors"]
    return words, vectors, {w: i for i, w in enumerate(words)}


if not SOURCE.exists() and not CACHE.exists():
    st.error(f"단어 데이터가 없습니다: {CACHE}")
    st.stop()

with st.spinner("한국어 단어 데이터 준비 중..."):
    words, vectors, lookup = load()


def new_game():
    pool = [
        i for i, w in enumerate(words[:15000])
        if 2 <= len(w) <= 4
        and not w.endswith(("습니다", "했다", "한다", "이다", "으로", "에서", "에게", "하고"))
    ]
    target = random.choice(pool)
    scores = vectors @ vectors[target]
    scores[target] = 1.0
    order = np.argsort(-scores, kind="stable")
    order = np.concatenate(([target], order[order != target]))
    ranks = np.empty(len(words), dtype=int)
    ranks[order] = np.arange(1, len(words) + 1)
    st.session_state.update(
        target=target, scores=scores, ranks=ranks, order=order,
        guesses={}, hint=0, ended=False, message=""
    )


if "target" not in st.session_state:
    new_game()

s = st.session_state


def render_header():
    best = max((float(s.scores[i]) * 100 for i in s.guesses), default=0)
    st.markdown(
        '<div class="sem-brand">나만의 꼬맨틀</div>'
        f'<div class="sem-description">실제 fastText 코사인 유사도 · 검색 어휘 {len(words):,}개</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sem-metrics">'
        f'<div class="sem-metric"><div class="sem-metric-label">시도 횟수</div><div class="sem-metric-value">{len(s.guesses):,}</div></div>'
        f'<div class="sem-metric"><div class="sem-metric-label">최고 유사도</div><div class="sem-metric-value best">{best:.2f}</div></div>'
        f'<div class="sem-metric"><div class="sem-metric-label">힌트</div><div class="sem-metric-value">{s.hint}</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_history():
    heading = (
        '<div class="sem-history-top"><span class="sem-history-title">추측 기록</span>'
        '<span class="sem-history-sort">유사도순 ↓</span></div>'
    )
    if not s.guesses:
        st.markdown(
            heading + '<div class="sem-empty">첫 번째 단어를 입력해 보세요.</div>',
            unsafe_allow_html=True,
        )
        return
    rows = sorted(s.guesses.items(), key=lambda item: s.ranks[item[0]])
    parts = [
        heading,
        '<table class="sem-table" aria-label="추측 기록"><colgroup>'
        '<col style="width:12%"><col style="width:24%">'
        '<col style="width:44%"><col style="width:20%">'
        '</colgroup><thead><tr><th>시도</th><th>단어</th><th>유사도</th><th>순위</th>'
        '</tr></thead><tbody>',
    ]
    for pos, (i, n) in enumerate(rows):
        score = float(s.scores[i]) * 100
        # The bar is a visualization of the score, not a recalculation.
        # Negative scores remain visible as text and get a zero-length bar.
        fill = max(0.0, min(100.0, score))
        color = "#79c9ac" if score >= 60 else "#c7ad75" if score >= 45 else "#777f8b"
        recent = '<span class="sem-recent" aria-label="최근 입력" title="최근 입력"></span>' if n == len(s.guesses) else ""
        row_class = ' class="sem-best-row"' if pos == 0 else ""
        parts.append(
            f'<tr{row_class}><td>{n:,}</td><td>{html.escape(words[i])}{recent}</td>'
            f'<td><div class="sem-sim"><span class="sem-track" aria-hidden="true">'
            f'<span style="width:{fill:.2f}%;background:{color}"></span></span>'
            f'<span class="sem-score">{score:.2f}</span></div></td>'
            f'<td>{int(s.ranks[i]):,}위</td></tr>'
        )
    parts.append("</tbody></table>")
    st.markdown("".join(parts), unsafe_allow_html=True)


render_header()
st.markdown('<div class="sem-field-label">추측 단어</div>', unsafe_allow_html=True)
with st.form("guess", clear_on_submit=True, border=False):
    input_col, submit_col = st.columns([5, 1], vertical_alignment="bottom")
    with input_col:
        word = st.text_input(
            "추측 단어", placeholder="단어를 입력하세요",
            label_visibility="collapsed", disabled=s.ended
        )
    with submit_col:
        submitted = st.form_submit_button(
            "입력", type="primary", use_container_width=True, disabled=s.ended
        )

if submitted:
    word = word.strip()
    i = lookup.get(word)
    if not word:
        s.message = "단어를 입력해 주세요."
    elif i is None:
        s.message = "등록된 어휘에 없는 단어입니다. 다른 단어를 입력하세요."
    elif i in s.guesses:
        s.message = "이미 입력한 단어입니다."
    else:
        s.guesses[i] = len(s.guesses) + 1
        s.ended = i == s.target
        s.message = (
            "정답입니다!" if s.ended
            else f"{word}: 유사도 {s.scores[i] * 100:.2f}, 순위 {s.ranks[i]:,}위"
        )
    st.rerun()

with st.container(key="game_actions"):
    a, b, c = st.columns(3)
    if a.button("힌트", disabled=s.ended or s.hint >= 3, use_container_width=True):
        s.hint += 1
        st.rerun()
    if b.button("정답 보기", disabled=s.ended, use_container_width=True):
        s.ended = True
        s.message = "정답을 공개했습니다."
        st.rerun()
    if c.button("새 게임", use_container_width=True):
        new_game()
        st.rerun()

if s.ended:
    st.markdown(
        f'<div class="sem-success" role="status">정답: {html.escape(words[s.target])}</div>',
        unsafe_allow_html=True,
    )
if s.message:
    st.markdown(
        f'<div class="sem-status" role="status">{html.escape(s.message)}</div>',
        unsafe_allow_html=True,
    )

if s.hint:
    hints = [f"정답은 {len(words[s.target])}글자입니다."]
    if s.hint >= 2:
        hints.append("관련 단어: " + words[int(s.order[min(29, len(words) - 1)])])
    if s.hint >= 3:
        hints.append("관련 단어: " + words[int(s.order[min(4, len(words) - 1)])])
    st.markdown(
        '<div class="sem-hints">' + "<br>".join(map(html.escape, hints)) + "</div>",
        unsafe_allow_html=True,
    )

render_history()
