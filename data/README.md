# data/

저장소에는 오차 기저(`basis_p1.npz`, `basis_m01.npz`)와 기저를 만든 화소 번호(`basis_sel.npy`)만 있다. 나머지는 다른 연구자의 자료에서 만든 파일이라 넣지 않았다. **4단계(저장된 점수의 재분석)에는 필요 없고**, 1–3단계를 처음부터 다시 계산할 때만 필요하다.

| 파일 | 내용 | 원 자료 |
|---|---|---|
| `spectra.npz` | 선별한 튜브 화소의 스펙트럼 (`product, line, sample, wl, y, sigma`) | Cahill et al. (2019) NIMS 튜브 |
| `geometry.csv` | `product, line, sample, lat, lon_w, inc, emi, pha` (행 순서는 `spectra.npz`와 같음) | 위와 같음 |
| `tprior3_p2.npz` | 화소별 온도 사전분포 표본 `Tsamp` | Lange et al. (2026) 알베도·열관성 지도 + `europa-fisher-salts`의 열모형 |
| `pixels.csv` | 화소 목록 | 위의 튜브 자료 |
| `pixels_registered_v3.csv` | SSI에 정합한 화소 위치와 SSI 평균 밝기 `ssi_mean` | Malaska et al. (2024) PDS 아카이브, USGS SSI 모자이크 |
