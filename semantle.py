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
EXTRA = BASE / "vectors_extra.npz"

st.set_page_config(page_title="나만의 꼬맨틀", page_icon="🍵", layout="centered")


# v6: matcha latte visual theme. The v5 word data and game mechanics are unchanged.
# Existing vector file remains read-only; the correction is fit on the original vocabulary.
st.markdown(
    """
<style>
    :root {
      color-scheme: light;
      --sem-bg: #F3F6EC;
      --sem-paper: #FFFEFA;
      --sem-mist: #E5EDD9;
      --sem-surface: #F9FAF4;
      --sem-line: #D8E2CC;
      --sem-text: #34462E;
      --sem-muted: #63735B;
      --sem-green: #4B713E;
      --sem-accent: #D9E7C9;
      --sem-font: "NanumSquareRound", "Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans KR", system-ui, sans-serif;
    }
    .stApp, [data-testid="stAppViewContainer"] {
      color: var(--sem-text) !important;
      background: radial-gradient(ellipse at 50% -15%, #E7EEDB 0%, var(--sem-bg) 55%) !important;
      font-family: var(--sem-font);
    }
    .stApp [data-testid="stMarkdownContainer"], .stApp button, .stApp input {
      font-family: var(--sem-font) !important;
    }
    .stApp [data-testid="stMarkdownContainer"] p { color: var(--sem-text); }
    [data-testid="stHeader"] { background: transparent !important; color: var(--sem-muted); }
    [data-testid="stHeader"] button, [data-testid="stToolbar"] button {
      color: var(--sem-muted) !important;
    }
    [data-testid="stDecoration"] { display: none; }
    .block-container {
      max-width: 710px;
      padding: 3.1rem 1.6rem 2.5rem;
    }
    [data-testid="stVerticalBlock"] { gap: .8rem; }
    .sem-brand {
      display: flex;
      align-items: center;
      gap: 9px;
      margin: 0 0 6px;
      color: #45613B;
      font: 700 16px/1.35 var(--sem-font);
      letter-spacing: -.4px;
    }
    .sem-brand-icon {
      height: 30px;
      width: 30px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border-radius: 12px;
      background: #D9E7C9;
      font-size: 17px;
      line-height: 1;
    }
    .sem-description {
      color: var(--sem-muted);
      font-size: 12px;
      line-height: 1.5;
      margin-bottom: 2px;
    }
    .sem-metrics {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      background: var(--sem-paper);
      border: 1px solid var(--sem-line);
      border-radius: 20px;
      padding: 19px 3px;
      box-shadow: 0 3px 0 rgba(122,149,99,.06);
      font-variant-numeric: tabular-nums;
    }
    .sem-metric {
      min-width: 0;
      padding: 0 17px;
    }
    .sem-metric + .sem-metric { border-left: 1px solid #E2E9D9; }
    .sem-metric-label {
      font-size: 12px;
      color: var(--sem-muted);
      white-space: nowrap;
      margin-bottom: 7px;
      font-weight: 500;
    }
    .sem-metric-value {
      color: var(--sem-text);
      font-size: 29px;
      font-weight: 750;
      line-height: 1.14;
      letter-spacing: -.7px;
    }
    .sem-metric-value.best { color: var(--sem-green); }
    .sem-field-label {
      color: var(--sem-muted);
      font-size: 12px;
      font-weight: 650;
      margin: 0;
      padding: 10px 0 9px;
      line-height: 16px;
    }
    [data-testid="stForm"] {
      padding: 0;
      border: 0;
      background: transparent;
    }
    [data-testid="stForm"] [data-testid="stHorizontalBlock"] {
      gap: .55rem;
      flex-wrap: nowrap;
      align-items: center;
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
    .stApp [data-testid="stTextInput"] [data-baseweb="input"],
    .stApp [data-testid="stTextInputRootElement"] {
      background: var(--sem-paper) !important;
      border: 1px solid #C7D6B9 !important;
      border-radius: 14px !important;
      box-shadow: 0 2px 0 rgba(131,154,107,.06);
      min-height: 48px !important;
      height: 48px !important;
      display: flex;
      align-items: center;
    }
    .stApp [data-testid="stTextInput"] [data-baseweb="base-input"] {
      background: transparent !important;
    }
    .stApp [data-testid="stTextInput"] input {
      min-height: 46px;
      background: transparent !important;
      color: var(--sem-text) !important;
      -webkit-text-fill-color: var(--sem-text);
      font-size: 16px;
      caret-color: var(--sem-green);
    }
    .stApp [data-testid="stTextInput"] input::placeholder {
      color: #76836C !important;
      -webkit-text-fill-color: #76836C;
    }
    .stApp [data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
    .stApp [data-testid="stTextInputRootElement"]:focus-within {
      border-color: #86A66F !important;
      box-shadow: 0 0 0 3px #DCE8CF !important;
    }
    .stApp [data-testid="stFormSubmitButton"] button {
      min-height: 48px;
      border-radius: 14px !important;
      border: 1px solid #B7CDA2 !important;
      background: #D9E7C9 !important;
      color: #36542F !important;
      font-weight: 750;
      box-shadow: 0 2px 0 #B8CDA5;
      transition: background .15s ease, transform .15s ease;
    }
    .stApp [data-testid="stFormSubmitButton"] button:hover:not(:disabled) {
      background: #C3D8AD !important;
      border-color: #A1BF88 !important;
    }
    .stApp [data-testid="stButton"] button {
      background: var(--sem-paper) !important;
      color: #506B45 !important;
      border: 1px solid #D1DEC5 !important;
      border-radius: 13px !important;
      min-height: 40px;
      font-weight: 600;
      transition: background .15s ease, transform .15s ease;
    }
    .stApp [data-testid="stButton"] button p,
    .stApp [data-testid="stFormSubmitButton"] button p { color: inherit !important; }
    .stApp [data-testid="stButton"] button:hover:not(:disabled) {
      background: #E9F0DF !important;
      border-color: #ABC396 !important;
      color: #405D36 !important;
    }
    .stApp [data-testid="stButton"] button:active:not(:disabled),
    .stApp [data-testid="stFormSubmitButton"] button:active:not(:disabled) { transform: translateY(1px); }
    .stApp button:focus-visible { outline: 2px solid #71945C !important; outline-offset: 2px; }
    .stApp [data-testid="stButton"] button:disabled,
    .stApp [data-testid="stFormSubmitButton"] button:disabled {
      opacity: .53;
      cursor: not-allowed;
    }
    .st-key-game_actions [data-testid="stHorizontalBlock"] {
      flex-wrap: nowrap;
      gap: .55rem;
    }
    .st-key-game_actions [data-testid="stColumn"] {
      min-width: 0;
      flex: 1 1 0% !important;
      width: auto !important;
    }
    .sem-status {
      color: #4D6742;
      padding: 10px 13px;
      border: 1px solid #D4E0C8;
      background: #EAF1E1;
      border-radius: 12px;
      font-size: 13px;
      word-break: keep-all;
      overflow-wrap: anywhere;
    }
    .sem-status.notice {
      color: #745B38;
      background: #FCF6E6;
      border-color: #ECDDBB;
    }
    .sem-success {
      position: relative;
      overflow: hidden;
      border: 1px solid #BCD2A8;
      background: #E6F0DA;
      border-radius: 19px;
      color: #365B2F;
      padding: 20px 14px 22px;
      text-align: center;
    }
    .sem-success.revealed {
      background: var(--sem-paper);
      border-color: #D0DEC4;
    }
    .sem-result-label {
      font-size: 12px;
      font-weight: 650;
      color: #536E45;
      margin-bottom: 5px;
    }
    .sem-result-word {
      display: block;
      font-size: 28px;
      font-weight: 750;
      line-height: 1.3;
      letter-spacing: -.5px;
      overflow-wrap: anywhere;
    }
    .sem-success.win .sem-result-word {
      animation: sem-pop .45s cubic-bezier(.2,.8,.25,1) both;
    }
    .sem-spark {
      position: absolute;
      color: #759B5D;
      font-size: 23px;
      pointer-events: none;
      animation: sem-sparkle .9s ease-out both;
    }
    .sem-spark.one { left: 10%; top: 18px; }
    .sem-spark.two { right: 12%; top: 14px; font-size: 18px; animation-delay: .08s; }
    .sem-spark.three { left: 19%; bottom: 12px; font-size: 12px; animation-delay: .12s; }
    .sem-spark.four { right: 20%; bottom: 14px; font-size: 14px; animation-delay: .16s; }
    @keyframes sem-pop { from { transform: scale(.9); opacity: .65; } to { transform: scale(1); opacity: 1; } }
    @keyframes sem-sparkle { 0% { transform: translateY(8px) scale(.2) rotate(-25deg); opacity: 0; } 45% { opacity: 1; } 100% { transform: translateY(-3px) scale(1) rotate(0deg); opacity: .8; } }
    .sem-hints {
      padding: 12px 14px;
      border: 1px solid #E6D9B8;
      background: #FBF6E7;
      border-radius: 13px;
      font-size: 13px;
      color: #6D5A3A;
      line-height: 1.7;
    }
    .sem-history-top {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      padding-top: 13px;
      margin-bottom: 12px;
      border-top: 0;
    }
    .sem-history-title {
      color: var(--sem-text);
      font-size: 15px;
      font-weight: 750;
      letter-spacing: -.2px;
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
      border: 1px solid #D5E2CB !important;
      overflow: hidden;
      border-radius: 17px !important;
      background: var(--sem-paper) !important;
      box-shadow: 0 3px 0 rgba(122,149,99,.05);
      font-size: 13px;
      line-height: 1.45;
      color: var(--sem-text);
      font-variant-numeric: tabular-nums;
    }
    .sem-table th {
      text-align: left;
      padding: 11px 9px !important;
      background: #E7EFDE !important;
      color: #566A4A !important;
      border: 0 !important;
      border-bottom: 1px solid #DBE6D1 !important;
      font-size: 11px;
      font-weight: 650;
    }
    .sem-table td {
      padding: 12px 9px !important;
      border: 0 !important;
      border-bottom: 1px solid #E6ECDD !important;
      background: var(--sem-paper) !important;
      color: var(--sem-text) !important;
      vertical-align: middle;
      overflow-wrap: anywhere;
    }
    .sem-table tr:last-child td { border-bottom: 0 !important; }
    .sem-table td:first-child { color: var(--sem-muted) !important; font-size: 12px; }
    .sem-table th:last-child, .sem-table td:last-child { text-align: right; }
    .sem-table td:last-child { font-size: 12px; }
    .sem-table tr.sem-best-row td {
      background: #EDF4E3 !important;
    }
    .sem-table tr.sem-best-row td:nth-child(2),
    .sem-table tr.sem-best-row .sem-score {
      color: #456B36 !important;
      font-weight: 750;
    }
    .sem-sim {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 48px;
      align-items: center;
      gap: 8px;
    }
    .sem-track {
      display: block;
      height: 8px;
      border-radius: 10px;
      background: #E1E9D9;
      overflow: hidden;
    }
    .sem-track span {
      height: 100%;
      display: block;
      border-radius: inherit;
    }
    .sem-score { text-align: right; white-space: nowrap; }
    .sem-recent {
      display: inline-block;
      margin-left: 5px;
      width: 6px;
      height: 6px;
      background: #678F50;
      border-radius: 50%;
      vertical-align: middle;
    }
    .sem-empty {
      padding: 34px 12px;
      border: 1px dashed #C7D6B9;
      border-radius: 17px;
      background: rgba(255,254,250,.72);
      text-align: center;
      color: var(--sem-muted);
      font-size: 13px;
    }
    @media (max-width: 480px) {
      .block-container { padding: 2.2rem .9rem 1.5rem; }
      .sem-metrics { padding: 16px 2px; border-radius: 17px; }
      .sem-metric { padding-inline: 10px; }
      .sem-metric-label { font-size: 11px; }
      .sem-metric-value { font-size: 24px; }
      .sem-table th, .sem-table td { padding-inline: 6px !important; }
      .sem-sim { grid-template-columns: minmax(0, 1fr) 43px; gap: 4px; }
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
      *, *::before, *::after { animation-duration: 0s !important; transition-duration: 0s !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)


# Reduce shared directions without removing them entirely. The correction
# is computed from the full vocabulary once, not from a particular answer.
SCORE_MODEL = "shared-directions-v1-vocab-expanded"


def correct_vectors(raw, reference_count):
    raw = np.asarray(raw, dtype=np.float32)
    reference = raw[:reference_count]
    # Fit on the original 50k vocabulary so its scores are unchanged.
    mean = reference.mean(axis=0)
    fit = reference - np.float32(0.5) * mean
    moment = (fit.T @ fit) / np.float32(len(fit))
    _, directions = np.linalg.eigh(moment)
    basis = directions[:, -min(3, directions.shape[1]):]
    base = raw - np.float32(0.5) * mean
    corrected = base - np.float32(0.30) * ((base @ basis) @ basis.T)
    norms = np.linalg.norm(corrected, axis=1, keepdims=True)
    return np.ascontiguousarray(corrected / np.maximum(norms, np.float32(1e-12)))


@st.cache_resource
def load(extra_version):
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
    reference_count = len(words)
    if extra_version is not None:
        with np.load(EXTRA, allow_pickle=False) as data:
            extra_words = data["words"].tolist()
            extra_vectors = data["vectors"]
        if (
            extra_vectors.shape != (len(extra_words), vectors.shape[1])
            or not np.isfinite(extra_vectors).all()
            or not np.allclose(np.linalg.norm(extra_vectors, axis=1), 1.0, atol=1e-4)
            or len(set(extra_words)) != len(extra_words)
            or set(extra_words).intersection(words)
            or not all(isinstance(w, str) and re.fullmatch("[가-힣]{1,12}", w) for w in extra_words)
        ):
            raise ValueError("추가 단어 데이터의 형식이나 중복을 확인해 주세요.")
        words.extend(extra_words)
        vectors = np.concatenate((vectors, extra_vectors.astype(np.float32, copy=False)), axis=0)
    corrected = correct_vectors(vectors, reference_count)
    return words, corrected, {w: i for i, w in enumerate(words)}


if not SOURCE.exists() and not CACHE.exists():
    st.error(f"단어 데이터가 없습니다: {CACHE}")
    st.stop()

with st.spinner("한국어 단어 데이터 준비 중..."):
    try:
        extra_version = (EXTRA.stat().st_mtime_ns, EXTRA.stat().st_size) if EXTRA.exists() else None
        words, vectors, lookup = load(extra_version)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"단어 데이터를 불러올 수 없습니다: {exc}")
        st.stop()
if extra_version is None:
    st.warning("추가 단어 데이터(vectors_extra.npz)가 없어 기존 검색 어휘만 사용합니다.")


# Curated everyday answers, re-screened after expanded vocabulary and v4 correction.
# At least 5 other familiar words in the first 100 neighbors, including 2 in
# the first 40 (excluding direct substring matches, and excluding the answer).
# Includes qualifying newly added words. This heuristic is not a guarantee of difficulty.
ANSWER_WORDS = """
사람 인간 가족 부모 엄마 아빠 어머니 아버지 할머니 아이 어린이 아기 학생 교사 친구 애인 연인 부부 남편 아내 자녀 형제 자매 동생
언니 누나 오빠 친척 이웃 동료 손님 고객 주인 주민 시민 국민 환자 의사 경찰 군인 판사 검사 기사 직원 사장 작가 가수 배우 감독
선수 농부 창문 현관 거실 주방 부엌 욕실 화장실 베란다 마당 지붕 바닥 천장 계단 아파트 건물 주택 빌딩 학교 교실 유치원 도서관 대학
학원 병원 약국 관공서 회사 사무실 공장 은행 시장 편의점 마트 백화점 식당 카페 공원 광장 공항 항구 극장 영화관 공연장 체육관 운동장
수영장 헬스장 박물관 미술관 호텔 숙소 놀이터 농장 목장 정원 서점 주차장 창고 기숙사 식물원 동물원 책상 의자 침대 소파 식탁 책장
옷장 선반 서랍 이불 베개 담요 매트리스 쿠션 커튼 시계 거울 액자 조명 에어컨 냉장고 냉동고 세탁기 청소기 오븐 주전자 냄비 식기 접시
그릇 수건 비누 샴푸 치약 칫솔 휴지 세제 봉투 상자 가방 배낭 지갑 우산 열쇠 물통 안경 모자 신발 구두 운동화 장화 양말 장갑 바지
치마 셔츠 티셔츠 코트 자켓 교복 정장 수영복 속옷 청바지 반지 팔찌 향수 화장품 가위 바늘 헬멧 음식 식사 보리 국수 라면 우동 떡볶이
김밥 김치 된장 고추장 간장 식초 소금 설탕 후추 버터 치즈 우유 요구르트 샌드위치 햄버거 피자 치킨 도넛 쿠키 케이크 과자 사탕 초콜릿
젤리 과일 사과 복숭아 포도 딸기 바나나 수박 멜론 오렌지 레몬 망고 체리 파인애플 감자 고구마 당근 양파 대파 마늘 고추 오이 토마토
배추 양배추 호박 버섯 두부 옥수수 땅콩 호두 아몬드 계란 달걀 고기 돼지고기 소고기 쇠고기 닭고기 생선 고등어 참치 연어 문어 새우
조개 초밥 만두 튀김 샐러드 스테이크 소시지 음료 주스 커피 녹차 홍차 콜라 맥주 막걸리 소주 와인 채소 야채 곡물 해산물 육류 디저트
반찬 간식 아침 점심 저녁 야식 도시락 동물 강아지 고양이 돼지 오리 염소 토끼 호랑이 늑대 여우 코끼리 기린 원숭이 사슴 악어 펭귄
까마귀 백조 상어 고래 돌고래 물고기 나비 개미 모기 거미 곤충 벌레 새끼 식물 나무 잔디 장미 튤립 벚꽃 씨앗 바다 호수 연못 계곡
폭포 해변 해안 모래 사막 초원 빙하 언덕 동굴 절벽 바위 진흙 자연 환경 지구 우주 태양 행성 은하 하늘 구름 안개 햇빛 햇살 바람
가뭄 홍수 지진 기온 온도 습도 날씨 기후 계절 여름 가을 겨울 자동차 버스 택시 기차 열차 전철 지하철 트램 자전거 오토바이 비행기
선박 트럭 핸들 도로 골목 터널 다리 교통 운전 주차 비행 항공 철도 대중교통 승객 승차 출발 도착 정차 여행 관광 출장 산책 등산 캠핑
낚시 소풍 휴가 지도 여권 비자 소설 만화 수필 사전 신문 종이 연필 그림 사진 미술 음악 악기 피아노 드럼 노래 연극 영화 드라마 방송
뉴스 광고 라디오 텔레비전 화면 렌즈 영상 공연 무대 관객 장난감 인형 퍼즐 체스 바둑 카드 컴퓨터 노트북 키보드 휴대폰 전화기 충전기
배터리 로봇 문자 전화 통화 채팅 검색 정보 문서 전기 전자제품 기계 축구 야구 농구 배구 테니스 배드민턴 탁구 골프 수영 스키 체조
태권도 복싱 양궁 볼링 운동 스포츠 경기 대회 경쟁 훈련 연습 코치 점수 승리 체력 근육 건강 다이어트 휴식 스트레칭 교육 수업 공부
학습 강의 과제 숙제 시험 평가 학년 학기 방학 졸업 입학 입시 합격 지식 기억 생각 판단 선택 결정 계획 준비 목표 성공 실패 경험
노력 결과 원인 과정 변화 발전 성장 미래 시간 추억 문화 사회 경제 정치 국가 약속 의무 권리 평등 존중 협력 갈등 싸움 평화 전쟁
사고 재난 안전 위험 보호 예방 치료 간호 진료 수술 입원 응급실 질병 감기 기침 두통 상처 출혈 통증 치과 약품 알약 치아 머리 얼굴
이마 눈썹 어깨 허리 무릎 발목 심장 피부 혈액 행복 기쁨 슬픔 분노 공포 불안 걱정 고민 우울 고독 질투 실망 후회 희망 절망 공감
감동 사랑 애정 우정 믿음 신뢰 용기 열정 만족 불만 친절 배려 용서 감사 축하 칭찬 격려 미소 두려움 긴장 소망 욕망 감정 습관 취미
관계 만남 이별 연애 결혼 이혼 선물 편지 모임 대화 소통 생일 결혼식 축제 명절 추석 설날 연말 잔치 파티 기념품 촛불 풍선 행사 환영
회식 놀이 나들이 여가 생활 일상 일요일 월요일 화요일 수요일 목요일 금요일 토요일 주말 평일 새벽 오전 오후 오늘 내일 어제 날짜 일정
직업 업무 직장 출근 퇴근 회의 대리 부장 팀장 부서 본사 사업 창업 판매 구매 주문 결제 가격 금액 비용 수익 매출 이익 소비 지출
수입 저축 통장 현금 지폐 동전 급여 재산 보험 대출 예금 적금 세금 할인 쿠폰 상점 쇼핑 포장 배송 택배 배달 예약 취소 교환 환불
물건 상품 제품 재료 품질 생산 물류 재고 유통 공사 건설 기술 개발 연구 청소 세탁 요리 조리 인테리어 크기 거리 색깔 모양 숫자 글자
단어 문장 언어 냄새 향기 어둠 밝기 방향 위치 장소 공간 세계 나라 도시 마을 시골 바닷가 도심 지역 인구 지방 수도권 운전사 어부
목수 상담사 소방서 독서실 세탁소 지하실 병실 신발장 전등 밥솥 프라이팬 숟가락 젓가락 쟁반 면도기 양초 빨대 물병 목도리 외투 잠옷
운동복 손톱깎이 반창고 체온계 현미 칼국수 냉면 짜장면 볶음밥 찌개 삼계탕 순두부 두유 참외 자두 상추 깻잎 시금치 브로콜리 탄산음료
식재료 거위 다람쥐 햄스터 표범 얼룩말 하마 코뿔소 캥거루 두꺼비 까치 참새 기러기 타조 금붕어 해파리 불가사리 잠자리 귀뚜라미 메뚜기
무당벌레 나방 단풍나무 낙엽 자갈 산호 해초 천둥 이슬 폭설 장마 소방차 구급차 화물차 경차 신호등 횡단보도 피서 색연필 볼펜 지우개
공책 필기구 책가방 색종이 물감 씨름 오답 공평 퇴원 예방접종 몸살 재채기 외로움 설렘 자부심 인내 친분 친밀감 청첩장 세배 용돈 마중
작별 공산품 설거지 빨래 분리수거 촉감 도심지
""".split()

ANSWER_POOL = tuple(lookup[w] for w in ANSWER_WORDS if w in lookup)
if not ANSWER_POOL:
    st.error("정답 후보가 단어 데이터와 일치하지 않습니다. vectors50k.npz 파일을 확인해 주세요.")
    st.stop()


def new_game():
    target = random.choice(ANSWER_POOL)
    scores = np.clip(vectors @ vectors[target], -1.0, 1.0)
    scores[target] = 1.0
    order = np.argsort(-scores, kind="stable")
    order = np.concatenate(([target], order[order != target]))
    ranks = np.empty(len(words), dtype=int)
    ranks[order] = np.arange(1, len(words) + 1)
    st.session_state.update(
        target=target, scores=scores, ranks=ranks, order=order,
        guesses={}, hint=0, ended=False, message="", score_model=SCORE_MODEL
    )


if ("target" not in st.session_state or st.session_state.get("score_model") != SCORE_MODEL
        or len(st.session_state.get("scores", [])) != len(words)):
    new_game()

s = st.session_state


def render_header():
    best = max((float(s.scores[i]) * 100 for i in s.guesses), default=0)
    st.markdown(
        '<div class="sem-brand"><span class="sem-brand-icon" aria-hidden="true">🍵</span>나만의 꼬맨틀</div>'
        f'<div class="sem-description">보정된 fastText 코사인 유사도 · 검색 어휘 {len(words):,}개</div>',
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
        # Continuous sage-to-matcha green, based solely on the displayed score.
        t = fill / 100.0
        rgb = tuple(round(a + (b - a) * t) for a, b in zip((185, 204, 168), (65, 111, 48)))
        color = "#{:02x}{:02x}{:02x}".format(*rgb)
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
    won = s.target in s.guesses
    result_class = "win" if won else "revealed"
    label = "정답입니다!" if won else "공개된 정답"
    sparks = (
        '<span class="sem-spark one" aria-hidden="true">✦</span>'
        '<span class="sem-spark two" aria-hidden="true">✧</span>'
        '<span class="sem-spark three" aria-hidden="true">✦</span>'
        '<span class="sem-spark four" aria-hidden="true">✦</span>'
    ) if won else ""
    st.markdown(
        f'<div class="sem-success {result_class}" role="status">{sparks}'
        f'<div class="sem-result-label">{label}</div>'
        f'<div class="sem-result-word">{html.escape(words[s.target])}</div></div>',
        unsafe_allow_html=True,
    )
elif s.message:
    notice = " notice" if s.message in (
        "단어를 입력해 주세요.", "등록된 어휘에 없는 단어입니다. 다른 단어를 입력하세요.",
        "이미 입력한 단어입니다.",
    ) else ""
    st.markdown(
        f'<div class="sem-status{notice}" role="status">{html.escape(s.message)}</div>',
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
