# Moonlet

**Many small pieces, one orbit. 모델을 여러 장치에 어떻게 나누는지 적는 글과, 그것을 돌리기 전에 검사하는 도구.**

moonlet 은 아주 작은 위성이다. 수많은 조각 사이에 moonlet 이 많이 모여 토성의 고리를 이룬다.

[English](README.md) · [문서](#문서) · [명세 (영어)](SPEC.md)

모델의 계산은 그대로 둔다. 그 옆에 장치들이 어떻게 이어져 있는지, 어느 축을 어느 장치들에 나누는지 적는다. Moonlet 은 이것으로 글 파일 하나를 만든다. 이것이 *IR* (중간 표현) 이고, 누가 값마다 어느 부분을 갖고 어디서 통신하는지 적은 계획이다.

이런 결정이 라이브러리 호출 안에 묻혀 있으면, 잘못되어도 그대로 돌면서 틀린 수를 내는 일이 많다.

**이런 사람이 쓴다:** 새 모델을 여러 장치에 올리면서 어떻게 나눌지 스스로 정하려는 사람, 자기 장비의 장치들이 어떻게 이어져 있는지 적으려는 사람.

| 명령 | 해 주는 일 |
|---|---|
| [`moonlet check`](docs/ko/reading-the-ir.md#파일-검사하기) | 합치기를 빠뜨린 것 같은 계획의 잘못을 돌리기 전에 찾는다 |
| [`moonlet why`](docs/ko/reading-the-ir.md#통신이-왜-있는지) | 그 줄에서 장치들이 왜 통신해야 하는지 말한다 |
| [`moonlet show`](docs/ko/reading-the-ir.md#장치마다-하는-일) | 장치마다 하는 일을 보여 준다: 모양, 바이트, 누구와 통신하는지 |
| [`moonlet follow`](docs/ko/comparing.md#pytorch-프로그램이-ir-이-말하는-대로-했는가) | PyTorch 프로그램이 계획대로 했는지, 그 프로그램이 쓴 기록을 보고 말한다. 아직 아는 연산이 적다 |

**하지 않는 것:**

- 모델을 가장 좋게 나누는 방법을 찾아 주지 않는다. 그것은 쓰는 사람이 정한다.
- 역전파를 모른다. 그래서 학습은 계획할 수 없다.
- PyTorch 에서 모델을 읽어 오지 않는다. 모델은 짧은 글이나 Python 으로 쓴다.
- 실제로 쓰는 큰 모델로 해 보지 않았다. Llama 3 8B 는 컴파일만 했고 돌리지 않았다.

## 예

입력은 짧은 파일 셋이다: 모델, *토폴로지* (어떤 장치가 있고 무엇으로 이어져 있는가), *배치* (축 `ffn` 을 chip 들에 나눈다). `*[hidden]` 은 축 `hidden` 을 따라 더하는 행렬 곱이다. 직접 돌려 보려면 먼저 `moonlet` 을 [설치](#설치)한다.

```console
$ cp -r examples/small-mlp first-look && cd first-look
$ cat mlp.logical.moonlet
mlp(x : {tok:8, hidden:4}, up : {hidden, ffn:16}, down : {ffn, hidden}):
  wide = silu(x *[hidden] up)
  y = wide *[ffn] down
  return y
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
$ cat split-ffn.place.moonlet
use mlp.logical.moonlet
use two-chips.topo.moonlet

place mlp on G:
  chip: ffn
```

나머지는 컴파일러가 알아낸다. 다음은 계획의 마지막 두 단계다.

```console
$ moonlet compile split-ffn.place.moonlet -o mlp.system.moonlet
$ grep -E ':m2:|:ar1:' mlp.system.moonlet
  chip:m2: matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:4} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
```

- `ffn/chip`: chip 마다 `ffn` 의 제 조각을 갖는다.
- `+chip`: chip 마다 제 조각만 더했다. 그래서 모든 chip 의 값을 아직 더해야 한다.
- `all_reduce … ^`: 연결이 그것을 더하고, 그 뒤에는 모든 chip 이 온전한 같은 값을 갖는다.

`all_reduce` 는 왜 있는가?

```console
$ moonlet why mlp.system.moonlet nvswitch:ar1 --place split-ffn.place.moonlet
nvswitch:ar1  all_reduce mlp.p → mlp  among chip, over nvswitch
  state      +chip: each chip has only a part of the sum
  made by    m2 matmul sums over ffn (sum ffn), and ffn is split over chip
             m1 matmul, e1 silu keep ffn
             ld2 load up, ld3 load down read only the device's piece of ffn
  needed by  the result mlp must be the complete sum
  begins at  split-ffn.place.moonlet:5: chip: ffn
```

이런 합을 빠뜨린 프로그램은 chip 마다 합의 일부만 가진 채 그대로 도는 일이 많다. 여기서 그 줄을 빼 보면, `check` 가 아무것도 돌리지 않고 찾는다.

```console
$ sed '/all_reduce/d; s/return mlp/return mlp.p/' mlp.system.moonlet > forgotten.system.moonlet
$ moonlet check forgotten.system.moonlet | sed '$d'
forgotten.system.moonlet: 6 instructions, 1 violations, 0 notes
  violation RT4  (line 12): the returned value mlp.p is still a partial sum over chip where chip:m2 makes it: {tok:8, hidden:4} f32 +chip; return the result of all_reduce mlp.p group=chip op=sum order=[0 1] instead
```

다음은 두 chip 이 하는 일이다. 크기는 바이트다.

```console
$ moonlet show mlp.system.moonlet
mlp.system.moonlet: 2 devices, all do the same

         devices 0 1
load     3 values, 384
compute  3: matmul ×2, silu
ar1      all_reduce mlp  tok:8 hidden:4, 128  among 0 1
return   mlp

in all   nvswitch ×1, gives 128, gets 128
held     640, at m1
```

[시작하기](docs/ko/getting-started.md) 가 여기서 이어진다. 계획을 chip 마다 프로세스 하나로 돌리고, 결과를 NumPy 와 맞대고, 다른 배치도 해 본다.

## 설치

[Rust](https://rustup.rs) 1.100 이상이 필요하다. `rustup` 이 맞는 버전을 알아서 받는다. Moonlet 은 crates.io 에 없으니 이 저장소를 받아 그 폴더에서 설치한다.

```bash
cargo install --locked --path crates/tools   # puts moonlet on your PATH
```

설치하지 않으면 `moonlet` 대신 `cargo run -q --bin moonlet --` 라고 쓴다. 문서의 명령은 저장소 폴더에서 시작한다. 몇 곳은 결과를 보려고 NumPy 가 있는 Python 을 쓴다. Moonlet 에는 필요 없다.

## 문서

| 하려는 것 | 읽을 것 |
|---|---|
| 모델에서 결과까지 한번 해 보기 | [시작하기](docs/ko/getting-started.md) |
| IR 파일과 `moonlet check` 의 말을 이해하기 | [IR 읽기](docs/ko/reading-the-ir.md) |
| 프로그램을 돌리기, 장치 하나만 돌리기, 실행 파일 만들기 | [돌리기](docs/ko/running.md) |
| 고친 프로그램이 같은 값을 내는지, 시간이 어디로 가는지 알기 | [견주기](docs/ko/comparing.md) |
| 명령, 장치 종류, 컴파일러 pass 를 더하기, 라이브러리로 쓰기 | [늘리기](docs/ko/extending.md) |
| 아직 안 되는 것 알기 | [상태와 한계](docs/ko/status.md) |
| 모델을 글이나 Python 으로 쓰기 | [모델 (영어)](crates/frontend/logical/README.md), [Python (영어)](crates/frontend/python/README.md) |
| PyTorch 모듈이 장치 둘까지 가는 것을 처음부터 끝까지 보기 | [Llama 층의 MLP (영어)](examples/llama-mlp/README.md) |
| 전문가 혼합 (MoE) 의 전문가를 나누고, 적는 방법마다 드는 것을 보기 | [전문가 혼합 (영어)](examples/moe/README.md) |
| 배치를 쓰고, 컴파일러가 그것으로 무엇을 하는지 알기 | [배치 (영어)](crates/compiler/compile/README.md) |
| 바이트를 세고 시간을 어림하기 | [비용](crates/compiler/cost/README.ko.md) |
| 도구의 파일과 옵션 찾기 | [도구 참고 (영어)](docs/tools-reference.md) |
| IR 의 정확한 규칙 찾기 | [명세 (영어)](SPEC.md) |

## 다른 도구

Moonlet 의 생각은 대부분 새것이 아니다. [Shardy](https://github.com/openxla/shardy/blob/main/docs/sharding_representation.md#unreduced-axes) 와 [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md#placement-restrictions) 는 부분합을 표시하고, [PartIR](https://arxiv.org/abs/2401.11202) 은 배치를 모델과 따로 두며, [Shardy](https://github.com/openxla/shardy/blob/main/docs/compiler_api.md#explicit-reshards-collectives-and-unreduced-axes) 와 [DistIR](https://arxiv.org/abs/2111.05426) 의 IR 에는 통신이 보인다. 어느 도구가 맞는지는 하려는 일에 달렸다.

| 하려는 것 | 볼 것 |
|---|---|
| JAX 나 PyTorch 로 쓴 프로그램을 나누기 | JAX 의 기본인 [Shardy](https://github.com/openxla/shardy#status), PyTorch 의 [DTensor](https://github.com/pytorch/pytorch/blob/main/torch/distributed/tensor/README.md) |
| PyTorch 학습 코드를 gradient 까지 검사하기 | [spmd_types](https://github.com/meta-pytorch/spmd_types) |
| 나눈 모델이 원래 모델과 같은 것을 계산하는지 검증하기 | [TrainVerify](https://arxiv.org/abs/2506.15961), [Scalify](https://arxiv.org/abs/2509.10694) |
| 좋은 배치를 찾아 주기를 바랄 때 | [PartIR](https://arxiv.org/abs/2401.11202), [DistIR](https://arxiv.org/abs/2111.05426) |

부분합 말고도 `moonlet check` 는 덧댐, 통신이 맞는 연결에 있는지, 값이 메모리에 들어가는지를 본다. `moonlet same` 은 계획이 모델이 말하는 것을 계산하는지 아무것도 돌리지 않고 본다. 다만 Moonlet 용으로 쓴 모델에서만 된다.

## 상태

초기 버전이고 형식은 바뀔 수 있다.

- **되는 것:** 여러 level 의 장치로 모델을 컴파일하기, 검사하기, 작은 프로그램을 컴퓨터 한 대의 CPU 에서 장치마다 프로세스 하나로 돌리기.
- **예만 있는 것:** [`examples/cuda`](examples/cuda/src/lib.rs) 는 [미리 컴파일한 커널 (영어)](examples/cuda/kernels/README.md) 로 NVIDIA GPU 하나에서 프로그램을 돌린다. 커널이 없는 명령이 있고, GPU 여러 개로는 해 보지 않았다.
- **안 되는 것:** GPU 나 다른 하드웨어용으로 지원하는 backend 가 없고, KV 캐시는 실행과 실행 사이에 파일을 거치고, 컴퓨터 여러 대에서 돌지 않는다. CPU backend 는 빠르게 만들지 않았다. 큰 모델은 돌려 보지 않았다.

전체 목록은 [상태와 한계](docs/ko/status.md) 에 있다.

## Crate 들

```text
crates/
  moonlet/    IR: 타입, 읽기, 쓰기, 토폴로지, 검증기
  frontend/   모델을 쓰고 읽기: logical, python
  compiler/   장치의 프로그램 만들기: compile, split, cost
  runtime/    장치 하나의 프로세스: runtime, device, tcp
  backend/    장치 한 종류에서 계산하기: cpu, codegen
  tools/      명령 moonlet
  utils/      여러 crate 가 함께 쓰는 작은 것
```

저마다 무엇을 하고 무엇에 기대는지는 [늘리기](docs/ko/extending.md#crate-들) 에 있다.

## 라이선스

Copyright The Moonlet Authors. Apache License 2.0 을 따른다. [LICENSE](LICENSE) 를 본다.
