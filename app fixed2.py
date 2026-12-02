import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd

def recover(time, original, ppg, ecg, gain=2.5, shift=0.5, window_sec=5, threshold_ratio=1.8):
    time, original, ppg, ecg = map(lambda x: np.asarray(x, dtype=float), (time, original, ppg, ecg))
    fs = round(1 / np.median(np.diff(time)))
    ref = (time >= 3) & (time < 15)
    motion = (time >= 20) & (time < 30)
    shifted = time >= 20
    baseline = np.median(original[time < 20])
    distorted = original.copy()
    distorted[motion] = baseline + (original[motion]-baseline)*gain + shift
    distorted[time >= 30] += shift
    rng = np.random.default_rng(42)
    def simulate(x):
        y = x.copy()
        y[motion] += rng.normal(0, max(np.std(x[ref]), 1e-8)*0.8, motion.sum())
        return y
    ppg_distorted, ecg_distorted = simulate(ppg), simulate(ecg)
    def detect(x):
        f = pd.Series(x).diff().abs().fillna(0).rolling(fs,center=True,min_periods=1).mean().to_numpy()
        med = np.median(f[ref]); mad = np.median(np.abs(f[ref]-med))
        return f > med + max(4*1.4826*mad, 0.5*med, 1e-8)
    def close(mask):
        return pd.Series(mask).rolling(fs,center=True,min_periods=1).max().to_numpy().astype(bool)
    ppg_artifact, ecg_artifact = detect(ppg_distorted), detect(ecg_distorted)
    support = close(ppg_artifact) & close(ecg_artifact)
    w = max(1,round(fs*window_sec))
    s = pd.Series(distorted)
    moving_median = s.rolling(w,center=True,min_periods=1).median().to_numpy()
    amplitude = (s.rolling(w,center=True,min_periods=1).max()-s.rolling(w,center=True,min_periods=1).min()).to_numpy()
    normal = np.median(amplitude[ref])
    resp_artifact = amplitude > normal*threshold_ratio
    correction_mask = resp_artifact & support
    # Estimate persistent baseline shift using stable windows before and after detected motion.
    corrected_baseline = distorted.copy()
    hits = np.flatnonzero(correction_mask)
    offset = 0.0
    if len(hits):
        start, end = hits[0], hits[-1]+1
        pre = distorted[max(0,start-5*fs):start]
        post = distorted[end+2*fs:end+7*fs]
        if len(pre) >= fs and len(post) >= fs:
            offset = np.median(post)-np.median(pre)
        corrected_baseline[start:] -= offset
    local = pd.Series(corrected_baseline)
    local_range = (local.rolling(w,center=True,min_periods=1).max()-local.rolling(w,center=True,min_periods=1).min()).to_numpy()
    ratio = np.minimum(1, normal/np.maximum(local_range,1e-8))
    corrected_signal = corrected_baseline.copy()
    corrected_signal[correction_mask] = baseline + (corrected_baseline[correction_mask]-baseline)*ratio[correction_mask]
    preserve_mask = resp_artifact & ~correction_mask
    return locals()

def recover_real(time, original, ppg, ecg, window_sec=5, threshold_ratio=1.8, ref_start=3, ref_end=15):
    time, original, ppg, ecg = map(lambda x: np.asarray(x, dtype=float), (time, original, ppg, ecg))
    fs = max(1, round(1 / np.median(np.diff(time))))
    ref = (time >= ref_start) & (time < ref_end)
    w = max(1, round(fs * window_sec))
    s = pd.Series(original)
    moving_median = s.rolling(w, center=True, min_periods=1).median().to_numpy()
    amplitude = (s.rolling(w, center=True, min_periods=1).max() - s.rolling(w, center=True, min_periods=1).min()).to_numpy()
    normal = np.median(amplitude[ref])
    if normal <= 1e-8:
        raise ValueError("정상 참조 구간의 호흡 진폭이 너무 작습니다.")
    def detect(x):
        f = pd.Series(x).diff().abs().fillna(0).rolling(fs, center=True, min_periods=1).mean().to_numpy()
        med = np.median(f[ref]); mad = np.median(np.abs(f[ref]-med))
        mask = f > med + max(4*1.4826*mad, 0.5*med, 1e-8)
        return pd.Series(mask).rolling(fs, center=True, min_periods=1).max().to_numpy().astype(bool)
    support = detect(ppg) & detect(ecg)
    resp_artifact = amplitude > normal * threshold_ratio
    # Also consider abrupt baseline changes, even without large amplitude.
    baseline_change = pd.Series(moving_median).diff(periods=fs).abs().fillna(0).to_numpy()
    candidate = (resp_artifact | (baseline_change > normal)) & support & ~ref
    # Join candidate segments separated by at most one second.
    hits = np.flatnonzero(candidate)
    groups = np.split(hits, np.where(np.diff(hits) > fs)[0]+1) if len(hits) else []
    correction_mask = np.zeros(len(time), dtype=bool)
    corrected_baseline = original.copy()
    skipped = 0
    for group in groups:
        a, b = int(group[0]), int(group[-1])+1
        correction_mask[a:b] = True
    for group in groups:
        a, b = int(group[0]), int(group[-1])+1
        pre = np.arange(max(0,a-5*fs), a)
        post = np.arange(min(len(time),b+fs), min(len(time),b+6*fs))
        pre = pre[~correction_mask[pre]]; post = post[~correction_mask[post]]
        if len(pre) < 3*fs or len(post) < 3*fs:
            skipped += 1
            continue
        offset = np.median(corrected_baseline[post])-np.median(corrected_baseline[pre])
        if abs(offset) > 0.5*normal:
            corrected_baseline[a:b] -= offset*np.linspace(0,1,b-a)
            corrected_baseline[b:] -= offset
    local = pd.Series(corrected_baseline)
    center = local.rolling(w,center=True,min_periods=1).median().to_numpy()
    local_range = (local.rolling(w,center=True,min_periods=1).max()-local.rolling(w,center=True,min_periods=1).min()).to_numpy()
    ratio = np.minimum(1, normal/np.maximum(local_range,1e-8))
    corrected_signal = corrected_baseline.copy()
    corrected_signal[correction_mask] = center[correction_mask] + (corrected_baseline[correction_mask]-center[correction_mask])*ratio[correction_mask]
    return locals()

st.set_page_config(page_title="Respira Recovery",layout="wide")
st.title("Respira Recovery")
mode = st.sidebar.radio("보정 모드", ["인위적 왜곡 시뮬레이션", "실제 호흡신호 보정"])
sim = mode == "인위적 왜곡 시뮬레이션"
st.caption("연구용 MVP / 실제 임상 검증 아님")
u = st.sidebar.file_uploader("CSV",type=["csv"])
url = "https://physionet.org/files/bidmc/1.0.0/bidmc_csv/bidmc_01_Signals.csv"
@st.cache_data
def load(): return pd.read_csv(url)
df = pd.read_csv(u) if u is not None else load()
df.columns = df.columns.str.strip()
cols = ["Time [s]","RESP","PLETH","II"]
if not set(cols).issubset(df.columns):
    st.error("Time [s], RESP, PLETH, II 열이 필요합니다."); st.stop()
data = df[cols].apply(pd.to_numeric,errors="coerce").dropna()
data = data.groupby(cols[0], as_index=False).mean()
data = data.sort_values(cols[0]).reset_index(drop=True)
if data.empty:
    st.error("유효한 데이터가 없습니다."); st.stop()
data[cols[0]] -= data[cols[0]].iloc[0]
    data = data[data[cols[0]]<60]
if len(data)<2 or np.any(np.diff(data[cols[0]])<=0):
    st.error("중복 없는 시간순 데이터가 필요합니다."); st.stop()
if sim:
    if data[cols[0]].iloc[-1]<38:
        st.error("시뮬레이션에는 38초 이상이 필요합니다."); st.stop()
    gain=st.sidebar.slider("진폭 왜곡 배율",1.,4.,2.5,.1)
    shift=st.sidebar.slider("기준선 이동량",0.,1.,.5,.1)
    result=recover(*(data[c] for c in cols),gain=gain,shift=shift)
else:
    duration=float(data[cols[0]].iloc[-1])
    if duration < 10:
        st.error("실제 신호 모드에는 10초 이상이 필요합니다."); st.stop()
    st.sidebar.caption("움직임 없는 정상 호흡 구간을 선택하세요.")
    ref_start,ref_end=st.sidebar.slider("정상 참조 구간 (초)",0.,duration,(0.,min(12.,duration)),step=0.1)
    if ref_end-ref_start<5:
        st.error("정상 참조 구간은 5초 이상 선택하세요."); st.stop()
    window=st.sidebar.slider("이동중앙값 윈도우 (초)",3.,12.,5.,.5)
    threshold=st.sidebar.slider("왜곡 검출 임계 비율",1.1,4.,1.8,.1)
    try:
        result=recover_real(*(data[c] for c in cols),window_sec=window,threshold_ratio=threshold,ref_start=ref_start,ref_end=ref_end)
    except ValueError as e:
        st.error(str(e)); st.stop()
time=result['time']; original=result['original']
corrected_baseline=result['corrected_baseline']; corrected_signal=result['corrected_signal']
correction_mask=result['correction_mask']
results = [original, corrected_baseline, corrected_signal]
names = ["Original Signal", "Baseline Correction", "Final Corrected Signal"]
colors = ["#2DD4BF", "#FBBF24", "#60A5FA"]
if sim:
    distorted=result['distorted']
    results.insert(1,distorted); names.insert(1,"Distorted Signal"); colors.insert(1,"#F87171")
n=len(results)
fig=make_subplots(rows=n,cols=1,shared_xaxes=True,subplot_titles=names,vertical_spacing=0.07)
for i in range(n):
    fig.add_trace(go.Scatter(x=time,y=results[i],name=names[i],line=dict(color=colors[i],width=2)),row=i+1,col=1)
ymin=min(np.min(x) for x in results); ymax=max(np.max(x) for x in results)
pad=max((ymax-ymin)*0.03,1e-8)
fig.update_yaxes(range=[ymin-pad,ymax+pad])
fig.update_layout(title="Respiratory Signal Recovery",template="plotly_dark",paper_bgcolor="#0F172A",plot_bgcolor="#0F172A",height=250*n,showlegend=False)
fig.update_xaxes(title_text="Time (s)",row=n,col=1)
fig.update_xaxes(range=[0, 60])
st.plotly_chart(fig,use_container_width=True)
out=pd.DataFrame({"Time":time,"Original":original,"BaselineCorrected":corrected_baseline,"Corrected":corrected_signal,"Artifact":correction_mask})
if sim:
    out['Distorted']=distorted
    st.write({"RMSE before":float(np.sqrt(np.mean((original-distorted)**2))),"RMSE after":float(np.sqrt(np.mean((original-corrected_signal)**2))),"보정 대상":int(correction_mask.sum())})
else:
    st.write({"보정 후보 샘플 수":int(correction_mask.sum()),"보정 후보 비율 (%)":round(100*correction_mask.mean(),2)})
    if not correction_mask.any():
        st.info("현재 기준에서 다중 신호 왜곡 후보가 검출되지 않았습니다.")
    if result['skipped']:
        st.warning("안정 구간이 부족해 일부 기준선 보정을 생략했습니다.")
    st.caption("실제 정답 파형이 없으므로 RMSE를 계산하지 않습니다. 검출 결과는 움직임의 확정 판정이 아닙니다.")
st.download_button("보정 CSV",out.to_csv(index=False),"corrected_respiration.csv")
