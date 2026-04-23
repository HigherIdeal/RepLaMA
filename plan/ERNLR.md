# ERNLR: Effective-Rank-Aware Nonlinear Layer Replacement

## 요약

ERNLR은 각 선형 layer의 **effective rank**를 먼저 측정하고, 그 값에 맞추어 **SVD 기반 선형 주경로**와 **학습 가능한 저차원 비선형 보정경로**를 결합하여 기존 weight를 대체하는 방법이다. 핵심 가설은, 실제 표현이 사용하는 유효 차원이 충분히 낮다면 전체 차원의 dense linear transform을 유지할 필요가 없고, 잘 보존되는 선형 성분은 저랭크 주경로가 담당하며, 절단으로 손실되는 성분만 작은 non-linear branch가 복원하면 된다는 점이다.

본 계획의 1차 목표는 layer-wise output $Y$ 복원 정확도와 전체 모델 logits 보존 성능을 동시에 확보하는 것이다. 이를 위해 초기에는 **고정된 SVD trunk + 학습 가능한 nonlinear residual** 구조를 사용하고, 학습은 **local reconstruction → global alignment**의 2-stage로 진행한다. 방법명은 **Effective-Rank-Aware Nonlinear Layer Replacement**, 약어는 **ERNLR**로 둔다.

## 1. 문제 정의와 핵심 아이디어

기존 선형 변환은 다음과 같다.

$$
Y = XW,\qquad X \in \mathbb{R}^{B \times d_{in}},\; W \in \mathbb{R}^{d_{in} \times d_{out}},\; Y \in \mathbb{R}^{B \times d_{out}}
$$

ERNLR은 layer의 input/output activation 또는 representation 통계를 바탕으로 effective rank $r_{eff}$를 추정하고, 대체 차원을 다음과 같이 정한다.

$$
R = r_{eff}
$$

또는 보수적으로는 input/output 기준값 중 작은 값을 사용한다.

$$
R = \min(r_{in}, r_{out})
$$

그 다음 원래 weight $W$를 rank-$R$ truncated SVD로 근사한다.

$$
W \approx W_{svd} = U_R \Sigma_R V_R^{\top}
$$

여기서 선형적으로 잘 설명되는 주된 성분은 SVD trunk가 담당하고, 절단으로 인해 손실되는 부분은 작은 non-linear branch가 담당한다. 최종 대체층은 다음과 같이 둔다.

$$
Y_{new} = XW_{svd} + \phi(XA)B
$$

여기서

$$
A \in \mathbb{R}^{d_{in} \times r_n},\qquad
B \in \mathbb{R}^{r_n \times d_{out}}
$$

이며 $r_n$은 보정 branch의 차원이다. 실전 계산에서는 $W_{svd}$를 full matrix로 두지 않고 반드시 다음과 같이 factorized form으로 유지한다.

$$
Y_{svd} = ((XU_R)\Sigma_R)V_R^{\top}
$$

즉, ERNLR은 **effective-rank-aware low-dimensional linear trunk + trainable nonlinear compensation** 구조라고 정의할 수 있다.

## 2. 제안 구조

기본 구조는 다음의 세 stage로 표현할 수 있다.

### (a) 선형 주경로

$$
H_s = XU_R,\qquad U_R \in \mathbb{R}^{d_{in} \times R},\qquad H_s \in \mathbb{R}^{B \times R}
$$

$$
\tilde{H}_s = H_s\Sigma_R,\qquad \Sigma_R \in \mathbb{R}^{R \times R},\qquad \tilde{H}_s \in \mathbb{R}^{B \times R}
$$

$$
Y_s = \tilde{H}_sV_R^{\top},\qquad V_R^{\top} \in \mathbb{R}^{R \times d_{out}},\qquad Y_s \in \mathbb{R}^{B \times d_{out}}
$$

### (b) 비선형 보정경로

$$
H_n = XA,\qquad A \in \mathbb{R}^{d_{in} \times r_n},\qquad H_n \in \mathbb{R}^{B \times r_n}
$$

$$
Z_n = \phi(H_n),\qquad Z_n \in \mathbb{R}^{B \times r_n}
$$

$$
Y_n = Z_nB,\qquad B \in \mathbb{R}^{r_n \times d_{out}},\qquad Y_n \in \mathbb{R}^{B \times d_{out}}
$$

### (c) 최종 출력

$$
Y_{new} = Y_s + \alpha Y_n
$$

여기서 $\alpha$는 초기 안정성을 위한 작은 스칼라 계수이다. 초기값은 $0$ 또는 매우 작은 값으로 둔다.

비선형 보정경로의 activation은 **SiLU**로 둔다. SiLU는 부드럽고 안정적이며, 본 계획의 목적이 강한 비선형 표현을 새로 만드는 것이 아니라 SVD 절단으로 손실된 성분을 작은 비용으로 보정하는 데 있으므로 가장 적합하다.

$$
Y_n = \phi(H_n)B,\qquad \phi = \mathrm{SiLU}
$$

즉, 본 계획은 **SiLU bottleneck residual** 구조를 기본 형태로 사용한다.

## 3. 학습 계획

ERNLR 학습은 **2-stage**로 진행한다.

### Stage 1. Local reconstruction

목표는 해당 layer의 원래 출력 $Y_{orig}$를 직접 복원하는 것이다.

$$
Y_{orig} = XW,\qquad
Y_{new} = Y_s + \alpha Y_n
$$

이 단계에서는 $U_R, \Sigma_R, V_R$로 구성된 SVD trunk를 우선 **고정**하고, nonlinear branch만 학습한다. 기본 손실은 다음과 같다.

$$
\mathcal{L}_{Y} = \|Y_{orig} - Y_{new}\|_2^2
$$

필요하면 보정 branch가 과도하게 커지는 것을 막기 위해 다음 규제항을 추가한다.

$$
\mathcal{L}_{reg} = \|Y_n\|_2^2
$$

총 손실은 다음과 같다.

$$
\mathcal{L}_{stage1} = \lambda_Y \mathcal{L}_Y + \lambda_{reg}\mathcal{L}_{reg}
$$

### Stage 2. Global alignment

대체층을 실제 모델에 삽입한 뒤, 원본 모델의 최종 동작을 보존하도록 미세조정한다. 이때 teacher는 original model, student는 modified model이다.

$$
p_t = \mathrm{softmax}(z_t / T),\qquad
p_s = \mathrm{softmax}(z_s / T)
$$

여기서 $z_t$는 original logits, $z_s$는 modified logits이다. 손실은 다음과 같이 둔다.

$$
\mathcal{L}_{logit} = \|z_t - z_s\|_2^2
$$

$$
\mathcal{L}_{KL} = T^2 \, \mathrm{KL}(p_t \| p_s)
$$

최종 손실은 다음과 같다.

$$
\mathcal{L}_{stage2}
=
\lambda_Y \|Y_{orig}-Y_{new}\|_2^2
+
\lambda_z \|z_t-z_s\|_2^2
+
\lambda_{KL} T^2 \, \mathrm{KL}(p_t \| p_s)
$$

여기서 $Y$ loss는 representation drift를 줄이는 역할이고, logit/KL loss는 최종 next-token behavior를 맞추는 역할이다.

### Optimizer 계획

초기 기본안은 다음과 같다.

- Optimizer: **AdamW**
- Stage 1 learning rate: $1e{-3} \sim 3e{-4}$
- Stage 2 learning rate: $1e{-4} \sim 3e{-5}$
- Weight decay: $0$ 또는 $1e{-5}$
- Gradient clipping: $1.0$
- Nonlinear branch output scale $\alpha$: $0$ 또는 small init
- Mixed precision 사용

처음부터 trunk까지 모두 jointly 학습하지 않고, **먼저 residual branch만 학습한 뒤 필요시 trunk 일부를 미세조정**하는 전략으로 간다.

## 4. 실험 설계와 평가 항목

### Rank 설정

다음 rank 후보를 비교한다.

- $R = k_{90}$
- $R = k_{95}$
- $R = k_{99}$
- $R = \min(r_{in}, r_{out})$

여기서 $k_{90}, k_{95}, k_{99}$는 singular value cumulative energy 기준 rank이다. ERNLR의 핵심 주장은, 단순 energy 기준 rank뿐 아니라 **activation-derived effective rank**가 layer replacement에 더 직접적인 기준이 될 수 있다는 점이다.

### Nonlinear branch 설정

다음 후보를 sweep한다.

- $r_n \in \{8, 16, 32, 64\}$
- activation: $\mathrm{SiLU}$

### 비교 대상

- Original full-rank layer
- Truncated SVD only
- ERNLR: SVD trunk + nonlinear residual
- 필요시 pure nonlinear bottleneck replacement

### 평가 지표

Layer level과 model level을 모두 본다.

**Layer level**
- $Y$ reconstruction MSE
- $Y_{orig}$와 $Y_{new}$ 사이의 cosine similarity
- Singular spectrum preservation
- Hidden/output effective rank 변화

**Model level**
- Logit MSE
- KL divergence
- Perplexity 또는 downstream accuracy
- Parameter count
- FLOPs
- Measured latency

핵심 비교는 다음 질문에 답하는 방향으로 정리한다.

1. effective rank를 기준으로 정한 trunk 차원이 실제 대체 성능과 잘 연결되는가
2. SVD only 대비 nonlinear residual이 얼마나 개선을 주는가
3. 어떤 layer가 ERNLR에 더 잘 맞는가
4. 동일 성능에서 얼마나 작은 rank와 작은 nonlinear branch까지 줄일 수 있는가

## 8. Implementation Checklist

- [x] Define Stage 1 local reconstruction objective around teacher activations.
- [x] Add `model/effective_model.py` with effective-rank linear replacement modules and an effective transformer skeleton.
- [x] Add `scripts/ernlr_stage1.py` for YAML-driven Stage 1 local training.
- [x] Add `sh/ernlr_stage1.sh` launcher.
- [x] Add `cfg/ernlr_stage1.yaml` with default hyperparameters and output path under `weights/stage1`.
- [x] Reserve `weights/stage1/` as the default checkpoint directory.
- [ ] Add Stage 2 global alignment training.
- [ ] Integrate trained ERNLR weights into end-to-end perplexity evaluation.
