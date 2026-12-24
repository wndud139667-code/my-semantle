from pathlib import Path
import gzip, re, random
import numpy as np
import streamlit as st

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'cc.ko.300.vec.gz'
CACHE = BASE / 'vectors50k.npz'
st.set_page_config(page_title='나만의 꼬맨틀', layout='centered')

@st.cache_resource
def load():
    if not CACHE.exists():
        words, vectors, seen = [], [], set()
        with gzip.open(SOURCE, 'rt', encoding='utf-8') as f:
            next(f)
            for line in f:
                word, _, rest = line.partition(' ')
                if not re.fullmatch('[가-힣]{1,12}', word) or word in seen:
                    continue
                v = np.fromstring(rest, sep=' ', dtype=np.float32)
                if v.size != 300 or not np.isfinite(v).all():
                    continue
                norm = np.linalg.norm(v)
                if norm == 0: continue
                words.append(word); vectors.append(v/norm); seen.add(word)
                if len(words) >= 50000: break
        np.savez(CACHE, words=np.array(words), vectors=np.stack(vectors))
    with np.load(CACHE, allow_pickle=False) as d:
        words = d['words'].tolist(); vectors = d['vectors']
    return words, vectors, {w:i for i,w in enumerate(words)}

st.title('나만의 꼬맨틀')
if not SOURCE.exists() and not CACHE.exists():
    st.error(f'단어 데이터가 없습니다: {SOURCE}'); st.stop()
with st.spinner('한국어 단어 데이터 준비 중... 최초 실행은 시간이 걸릴 수 있습니다.'):
    words, vectors, lookup = load()

def new_game():
    pool = [i for i,w in enumerate(words[:15000]) if 2 <= len(w) <= 4 and not w.endswith(('습니다','했다','한다','이다','으로','에서','에게','하고'))]
    target = random.choice(pool)
    scores = vectors @ vectors[target]
    scores[target] = 1.0
    order = np.argsort(-scores, kind='stable')
    order = np.concatenate(([target], order[order != target]))
    ranks = np.empty(len(words), dtype=int); ranks[order] = np.arange(1,len(words)+1)
    st.session_state.update(target=target, scores=scores, ranks=ranks, order=order, guesses={}, hint=0, ended=False, message='')

if 'target' not in st.session_state: new_game()
s = st.session_state
st.caption(f'실제 fastText 코사인 유사도 · 검색 어휘 {len(words):,}개')
a,b,c = st.columns(3)
a.metric('시도 횟수',len(s.guesses)); b.metric('최고 유사도', f'{max((float(s.scores[i])*100 for i in s.guesses),default=0):.2f}'); c.metric('힌트',s.hint)
with st.form('guess',clear_on_submit=True):
    word=st.text_input('추측 단어',disabled=s.ended)
    submitted=st.form_submit_button('입력',disabled=s.ended)
if submitted:
    word=word.strip(); i=lookup.get(word)
    if i is None: s.message='등록된 어휘에 없는 단어입니다. 다른 단어를 입력하세요.'
    elif i in s.guesses: s.message='이미 입력한 단어입니다.'
    else:
        s.guesses[i]=len(s.guesses)+1
        s.ended=i==s.target
        s.message='정답입니다!' if s.ended else f'{word}: 유사도 {s.scores[i]*100:.2f}, 순위 {s.ranks[i]:,}위'
    st.rerun()
if s.message: st.info(s.message)
if s.ended: st.success('정답: '+words[s.target])
a,b,c=st.columns(3)
if a.button('힌트',disabled=s.ended or s.hint>=3): s.hint+=1; st.rerun()
if b.button('정답 보기',disabled=s.ended): s.ended=True; s.message='정답을 공개했습니다.'; st.rerun()
if c.button('새 게임'): new_game(); st.rerun()
if s.hint:
    st.write(f'정답은 {len(words[s.target])}글자입니다.')
    if s.hint>=2: st.write('관련 단어: '+words[int(s.order[min(29,len(words)-1)])])
    if s.hint>=3: st.write('관련 단어: '+words[int(s.order[min(4,len(words)-1)])])
if s.guesses:
    rows=[{'시도':n,'단어':words[i],'유사도':round(float(s.scores[i])*100,2),'순위':int(s.ranks[i])} for i,n in sorted(s.guesses.items(),key=lambda x:s.ranks[x[0]])]
    st.dataframe(rows,hide_index=True,use_container_width=True)
