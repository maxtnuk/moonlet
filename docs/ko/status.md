# 상태와 한계

초기 버전이다. 안 되는 것을 부분마다 적는다.

## 형식

- **바뀔 수 있다.** 어느 판에서든 그렇다.
- **임시 첫걸음인 것**: 한 level 을 여러 자릿수로 쓰는 줄 `split chip = chip⟨4⟩ × chip⟨2⟩` ([SPEC 1.3](../../SPEC.md#13-one-level-used-as-several-digits-provisional)), 한 파일에 프로그램을 여럿 두는 것 ([1.4](../../SPEC.md#14-several-programs-in-one-file-provisional)), `op` 줄 ([1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)), 반복 ([1.7](../../SPEC.md#17-loops-provisional)), 장치의 메모리 ([3.10](../../SPEC.md#310-memory-provisional)), `moonlet split` 의 파일 ([도구 참고 (영어)](../tools-reference.md#device-programs)).
- **정해지지 않은 물음이 12 개 있다** ([SPEC 6](../../SPEC.md#6-open-questions)).
- **명령** 은 transformer 추론에 필요했던 것만 있다: [계산 명령](../../SPEC.md#33-compute-instructions-input-state--output-state), [통신 명령](../../SPEC.md#34-communication-instructions), 프로그램 사이의 `move`, 같은 일을 하는 층을 한 번만 적거나 값을 조각씩 차례로 도는 `loop`. mixture-of-experts 는 모든 전문가가 모든 토큰을 계산하고 `topk` 로 쓸 것을 고르는 꼴로 적을 수 있다. 고른 전문가만 계산하려면 자기 명령을 더해야 한다. KV 캐시에 새 칸을 쓰고 (`update`) 결과와 함께 돌려줄 수 있다. 캐시는 파일로 나가고 파일로 들어온다. 토큰마다 한 번씩 돌리는 [Python](../../crates/frontend/python/README.md#running-it-for-every-token) 이나 Rust 프로그램에서는 [장치에 남겨 둘](../../crates/runtime/device/README.md#devices-that-stay) 수도 있다.
- **학습은 안 된다.** 모델에도 IR 에도 역전파, gradient, loss, optimizer 가 없다.
- **명령은 통신 명령까지** [더할 수 있지만](extending.md#명령-더하기), `moonlet` 명령은 `op` 줄로 정의할 수 있는 것만 읽는다.

## 컴파일러

- **더 나은 배치를 찾지 않는다.** 배치에 적힌 대로 하거나, 못 하는 까닭을 말한다.
- **프로그램 중간에서는 정해진 규칙으로 모으고**, 바이트와 함께 알려 준다 ([더 보기](../../crates/compiler/compile/README.md#gathering-in-the-middle)). 배치에 값마다 적을 수도 있다: 모으기는 `k → whole`, 한 단계만이면 `k → chip: whole`, 다시 나누기는 `a → chip: h`. `all_to_all` 은 없다: 장치마다 먼저 값 전체를 받는다.
- **한 level 의 묶음은 모두 장치 수가 같아야 한다.**
- **고리를 어떻게 도는지는 말하지 않는다.** level 은 스위치로 이어지거나, 줄 끝에 `ring` · `line` · `full` 을 적으면 옆끼리만 또는 모두 서로 이어진다 ([SPEC 1.2](../../SPEC.md#12-the-system-file)). 격자는 방향마다 level 하나다. 묶음을 같은 크기로 잇는 더 빠른 연결이 있으면 먼저 단계로 쓴다. 프로그램은 어느 장치가 함께하는지만 말하고, 어떤 차례로 넘기는지는 돌리는 쪽의 일이다. 이 셋이 아닌 연결 (비틀린 원환 등) 은 level 의 연결을 대신하는 `edge` 줄로 적을 수 있지만, 이름이 달라야 한다. 그러면 장치가 통신해야 하는 곳에서 `moonlet compile` 이 멈춘다.
- **돌려주는 값은 모은다.** 배치의 줄이 [나뉜 채로 두라고](../../crates/compiler/compile/README.md#results-that-stay-divided) 하면 모으지 않는다. 어느 쪽이든 `moonlet run` 은 파일로 쓴다.
- [Llama 3 8B 예](../../crates/frontend/logical/examples/llama3-8b.logical.moonlet) 는 크기를 작게 줄인 것이고, `ffn` 을 chip 둘에 나누면 어김 없는 명령 1367 개로, `--loops` 로는 66 개로 컴파일된다. 이것을 돌리는 시험은 없다.
- **상한만 있는 축** (`dim tok: ..4096`, [SPEC 1.6](../../SPEC.md#16-sizes-that-are-known-when-the-program-starts)) 은 `moonlet run` 과 `build` 에서 된다. `compare` 와 `time` 에서는 아직 안 된다. 가중치나 층의 축이 될 수 없고, 쪼개기 · 합치기 · 반으로 자르기 · 한 칸 읽기도 안 된다. 그 축이 나뉘어 있으면 그것을 따라 하는 `rmsnorm` 은 부분으로 하지 않고 축을 모아서 한다.
- **층은 하나씩 적는다.** `--loops` 를 주면 반복으로 적지만, 나누거나 세는 도구는 먼저 다시 펼친다 ([더 보기](../../crates/compiler/compile/README.md#loops)).
- **값을 조각씩 도는 반복은 적지 않는다.** 손으로 적고, 검사하고, 돌리고, 견줄 수 있다. `moonlet build` 와 `moonlet-cost` 는 아직 거절한다 ([더 보기](reading-the-ir.md#조각씩-차례로)).
- **값을 모두 기본 메모리에 둔다.** `copy` 를 적지 않는다. 토폴로지가 어떤 명령은 다른 메모리에서만 계산한다고 하면 멈춘다.

## 검증기

- **글이 서로 맞는지를 볼 뿐 의도는 모른다.** `add` 를 쓰려다 `mul` 을 쓴 것은 타입이 같아서 알아채지 못한다 ([SPEC 4](../../SPEC.md#4-what-can-be-judged-and-by-what)). 모델이 있으면 [`moonlet same`](comparing.md#모델이-말하는-것을-계산하는가) 이 알아챈다. 맞는 판이 있고 backend 가 둘 다 돌릴 수 있으면 [`moonlet compare`](comparing.md) 가 알아챈다.

## PyTorch 프로그램 따라가기

[`moonlet follow`](comparing.md#pytorch-프로그램이-ir-이-말하는-대로-했는가) 는 실행 기록을 IR 파일과 맞댄다.

- **아는 연산이 적다** ([목록, 영어](../../crates/compiler/follow/README.md)). 모르는 것을 만나면 작은 텐서는 임의의 입력으로 계산해 `different` 나 `looks equal` 이라고 한다. 계산할 수 없으면 답은 `unclear` 다.
- **거절하는 시스템이 있다**: 덧댐, 나중에야 아는 크기, 여러 프로그램, `all_reduce`, `switch_reduce`, `all_gather` 가 아닌 통신이 있는 것.
- **틀린 kernel 은 보지 못한다.** 계산한 값이 기록에 없기 때문이다.
- **PyTorch 2.14 부터 2.16 까지만 된다.** 기록할 때 PyTorch 의 공개되지 않은 부분을 쓰기 때문이다. 역전파와 NCCL 로는 해 보지 않았다. 실제 모델은 하나로 해 봤다: SmolLM2-135M 을 CPU 의 프로세스 셋으로 돌렸다.

## 실행

- **컴퓨터 한 대의 CPU 에서 돈다.** 다른 하드웨어용으로 지원하는 backend 가 없고, 실행 파일도 CPU 용이다.
- **GPU 는 예만 있다.** [`examples/cuda`](../../examples/cuda/src/lib.rs) 는 NVIDIA GPU 에서 계산하는, `moonlet run` 용 장치 프로그램이다.
  - GPU 하나, 첫째 것만 쓴다. GPU 하나에 장치 여럿, 또는 GPU 여러 개로는 해 보지 않았다.
  - [미리 컴파일한 커널 (영어)](../../examples/cuda/kernels/README.md) 을 쓰고, 그 커널은 GPU 한 세대에만 맞는다. 저장소에는 없고 스크립트로 만든다.
  - 커널은 표준 명령 모두에 있지만 원소 타입 모두에 있지는 않다. `convert` 는 `i32`, `bf16`, `f16` 에서 `f32` 로, `f32` 에서 `bf16`, `f16` 으로만 된다. 커널이 없는 명령이 든 프로그램은 시작하기 전에 거절한다.
  - GitHub 의 시험에는 GPU 가 없어서 이것을 확인하지 못한다.
- **돌릴 수 있는 것**: 계산 명령 모두 (범위 조건이 있는 `rename` 은 안 된다), 그리고 `all_reduce`, `all_gather`, `send`, `move`.
- **작은 프로그램만 돌려 봤다.** 곱, attention, pipeline, 정규화 같은 것을 장치 18 개까지 썼다. 작은 모델도 하나 돌렸다: SmolLM2-135M 의 진짜 가중치, 토큰 12 개, 장치 3 개. 결과는 PyTorch 와 많아야 1.3e-4 다르다 (가장 큰 값이 28). 큰 모델은 돌려 보지 않았다.
- **계산은 `f64` 로 하고 원소 타입으로 담는다.** `bf16`, `f16`, `f32`, `f64`, `i32`, `i64` 를 돌리고 실행 파일로 만들 수 있다. 결과마다 그 [원소 타입](../../SPEC.md#38-element-types) 으로 한 번 반올림한다. 그래서 `bf16` 으로 직접 계산하는 하드웨어와는 끝자리가 다르고, 더 빠르지도 않다. 모델에 원소 타입을 적지 않은 입력은 `f32` 다.
- **CPU backend 는 빠르게 만들지 않았다.** 계산은 단순한 반복문이고, 묶음 통신은 장치 하나를 거치며, 일을 겹쳐 하지 않는다. 장치 둘이 1024 × 1024 행렬을 곱하는 데 다섯 번씩 돌려 해석기 525–799 ms, 실행 파일 135–222 ms 였다. 프로세스 띄우기와 파일 읽기까지 넣고, 다른 일로 바쁜 컴퓨터에서 잰 어림이다.
- **끝나지 않고 멈춰 있는 장치는 알아채지 못한다.** 나머지는 긴 계산을 기다리듯 그 장치를 기다린다.
- **CPU backend 는 메모리를 흉내만 낸다.** 모든 값을 보통 메모리에 둔다. 값은 맞지만 크기를 지키는지 보지 않고, 시간도 실제가 아니다. 직접 만든 장치는 크기를 받아 [그것을 지킨다](extending.md#backend-가-제-메모리를-가질-때). `moonlet-cost` 는 기본이 아닌 메모리에 값이 있는 프로그램을 거절한다.

## 시간

- **잰 시간은 CPU 하나의 것이다.** chip 대신 프로세스, 연결 대신 loopback 이다. 실행 파일과 다른 장치 프로그램의 시간은 아직 재지 않는다.
- **어림한 시간은 CPU 하나에서만 잰 시간과 맞댔다** ([나온 것](../../crates/compiler/cost/README.ko.md#잰-시간과-맞대기)). `moonlet-cost` 는 이름 있는 프로그램이 든 파일을 읽지 않는다.
