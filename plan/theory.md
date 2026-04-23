# Theory: Effective Subspace Analysis of Layer Activations

## Summary
본 문서는 특정 layer에 대해 **실제 입력 activation이 놓이는 부분공간의 유효 차원**과 **그 layer를 통과한 출력 activation의 유효 차원**을 정량적으로 측정하는 방법을 정리한다.
핵심 절차는 대표 입력들을 pretrained model에 통과시켜 관심 layer의 입력 $x$와 출력 $y$를 수집하고, 각각의 공분산 행렬의 고윳값 분포를 분석하는 것이다.
만약 소수의 주성분만으로 대부분의 분산이 설명된다면, 해당 layer는 전체 차원 공간이 아니라 **작은 부분공간에서 주로 동작**한다고 해석할 수 있다.
이는 이후 무거운 선형층을 더 작은 구조로 치환할 수 있는지 판단하는 기초 근거가 된다.

## 1. 목적과 기본 설정
대표 데이터셋에서 여러 입력 시퀀스를 선택하여 pretrained model에 통과시킨다.
관심 layer를 $\ell$이라 하고, 이 layer의 입력을 $x \in \mathbb{R}^{d_{\mathrm{in}}}$, 출력을 $y \in \mathbb{R}^{d_{\mathrm{out}}}$라 둔다.
여러 샘플과 여러 token 위치에서 얻은 입력과 출력을 각각 다음과 같이 모은다.

$$
\{x_1, x_2, \dots, x_M\}, \qquad \{y_1, y_2, \dots, y_M\}
$$

여기서 $M$은 누적된 activation 샘플 수이다.
분석 목적은 다음 두 가지이다.

1. 입력 activation이 실제로 어느 정도 저차원 부분공간에 놓이는가?
2. 출력 activation 역시 작은 유효 차원을 가지는가?

## 2. 공분산과 고윳값 분포 분석
먼저 입력과 출력의 평균을 계산한다.

$$
\mu_x = \frac{1}{M} \sum_{i=1}^{M} x_i,
\qquad
\mu_y = \frac{1}{M} \sum_{i=1}^{M} y_i
$$

그 다음 중심화된 activation을 정의한다.

$$
\tilde{x}_i = x_i - \mu_x,
\qquad
\tilde{y}_i = y_i - \mu_y
$$

입력과 출력의 공분산 행렬은 각각 다음과 같다.

$$
C_x = \frac{1}{M} \sum_{i=1}^{M} \tilde{x}_i \tilde{x}_i^{\top}
\in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{in}}}
$$

$$
C_y = \frac{1}{M} \sum_{i=1}^{M} \tilde{y}_i \tilde{y}_i^{\top}
\in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{out}}}
$$

이제 각각에 대해 고유분해를 수행한다.

$$
C_x = U_x \Lambda_x U_x^{\top},
\qquad
C_y = U_y \Lambda_y U_y^{\top}
$$

고윳값을 큰 순서대로 정렬하면,

$$
\lambda_1^{(x)} \ge \lambda_2^{(x)} \ge \cdots \ge \lambda_{d_{\mathrm{in}}}^{(x)},
\qquad
\lambda_1^{(y)} \ge \lambda_2^{(y)} \ge \cdots \ge \lambda_{d_{\mathrm{out}}}^{(y)}
$$

이 분포를 보면 실제 activation이 전체 차원을 고르게 쓰는지, 아니면 일부 축에 강하게 집중되는지 판단할 수 있다.
상위 몇 개의 고윳값만 크고 나머지가 급격히 감소하면, 해당 activation은 저차원 부분공간에 가깝다.

## 3. 유효 차원 측정
누적 설명분산비를 다음과 같이 정의한다.

$$
R_x(k) = \frac{\sum_{j=1}^{k} \lambda_j^{(x)}}{\sum_{j=1}^{d_{\mathrm{in}}} \lambda_j^{(x)}},
\qquad
R_y(k) = \frac{\sum_{j=1}^{k} \lambda_j^{(y)}}{\sum_{j=1}^{d_{\mathrm{out}}} \lambda_j^{(y)}}
$$

예를 들어 $R_x(k) \ge 0.95$를 만족하는 최소 $k$는 입력 activation의 95% 유효 차원으로 볼 수 있다.
출력도 동일하게 해석한다.

추가로 하나의 수치로 요약하려면 participation ratio를 사용할 수 있다.

$$
r_{\mathrm{eff}}(x) = \frac{\left(\sum_j \lambda_j^{(x)}\right)^2}{\sum_j \left(\lambda_j^{(x)}\right)^2},
\qquad
r_{\mathrm{eff}}(y) = \frac{\left(\sum_j \lambda_j^{(y)}\right)^2}{\sum_j \left(\lambda_j^{(y)}\right)^2}
$$

이 값이 원래 차원보다 충분히 작으면, 실제 데이터가 점유하는 자유도는 제한적이라고 해석할 수 있다.
즉, 형식적인 weight 차원과 실제 사용되는 activation 자유도는 다를 수 있다.

## 4. 부분공간 보존 시 출력 오차 측정
입력 activation의 상위 $k$개 주성분만 남겼을 때도 layer 출력이 크게 변하지 않는지 확인하면, 해당 layer가 실제로 작은 부분공간 위에서 동작하는지 더 직접적으로 판단할 수 있다.
상위 $k$개 고유벡터를 모은 행렬을 $U_{x,k}$라 하면, 입력의 $k$차원 근사는 다음과 같다.

$$
x_i^{(k)} = U_{x,k} U_{x,k}^{\top}(x_i - \mu_x) + \mu_x
$$

관심 layer의 변환을 $f_{\ell}(\cdot)$라 할 때, 부분공간 제한에 따른 상대 출력 오차를 다음과 같이 정의할 수 있다.

$$
\varepsilon_k = \frac{1}{M} \sum_{i=1}^{M}
\frac{\left\| f_{\ell}(x_i) - f_{\ell}(x_i^{(k)}) \right\|_2}{\left\| f_{\ell}(x_i) \right\|_2}
$$

작은 $k$에서도 $\varepsilon_k$가 충분히 작다면, 해당 layer는 전체 입력공간이 아니라 작은 activation subspace 위에서 주로 동작한다고 볼 수 있다.

## 5. 해석과 활용
이 분석에서 확인하려는 핵심은 다음이다.

- 입력 activation의 고윳값 분포가 급격히 감쇠하는가?
- 출력 activation도 작은 유효 차원을 보이는가?
- 상위 $k$개 주성분만으로도 출력 오차가 작게 유지되는가?

이 세 조건이 동시에 성립하면, 해당 layer의 full-rank 자유도는 실제 입력 분포 기준으로 과할 가능성이 있다.
따라서 이후에는 원래의 무거운 선형층을 더 작은 구조로 치환하는 방향을 검토할 수 있다.
예를 들어 원래 변환이

$$
y = W x
$$

형태일 때, 이를

$$
y \approx W_2 \, \phi(W_1 x)
$$

와 같은 작은 구조로 대체할 수 있는지 탐색할 수 있다.
본 문서의 분석은 그 치환 자체를 제안하는 것이 아니라, **그러한 치환이 성립할 가능성이 있는지 사전에 판단하는 절차**를 제공하는 데 목적이 있다.
