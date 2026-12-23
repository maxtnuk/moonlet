# Moonlet

**Many small pieces, one orbit. 여러 장치에 나눠 돌리는 프로그램을 위한 IR 과 컴파일러.**

moonlet 은 아주 작은 위성이다. 수많은 조각 사이에 moonlet 이 많이 모여 토성의 고리를 이룬다.

[English](README.md) · [문서](#문서) · [명세 (영어)](SPEC.md)

장치 하나에서 도는 것처럼 모델을 쓰고, 그것을 여러 장치에 어떻게 나눌지 적는다. Moonlet 은 장치마다의 프로그램을 통신까지 넣어 만들고, 그것을 이 컴퓨터에서 돌려 볼 수 있다.

그 사이에 *IR* (중간 표현) 이라는 글 파일이 있다. 값마다 어느 장치가 어느 부분을 갖는지, 일마다 무엇을 기다리는지가 적혀 있다. 합치기를 빠뜨린 것 같은 잘못은 `moonlet check` 가 실행하지 않고 찾는다. 이런 결정이 라이브러리 호출 안에 묻혀 있으면, 잘못되어도 그대로 돌면서 틀린 수를 내는 일이 많다.

## 예

입력은 짧은 파일 셋이다. 모델은 곱하고, `silu` 를 하고, 다시 곱한다. `*[hidden]` 은 축 `hidden` 을 따라 더하는 행렬 곱이다. 직접 돌려 보려면 먼저 `moonlet` 을 [설치](#설치)한다.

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

둘째 파일은 *토폴로지* 다: 어떤 장치가 있고 무엇으로 이어져 있는가. 셋째는 *배치* 다: 축 `ffn` 을 chip 들에 나눈다. 나머지는 컴파일러가 알아낸다. 다음은 컴파일러가 쓴 글의 마지막 두 단계다.

```console
$ moonlet compile split-ffn.place.moonlet -o mlp.system.moonlet
$ grep -E ':m2:|:ar1:' mlp.system.moonlet
  chip:m2: matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:4} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
```

- `ffn/chip`: chip 마다 `ffn` 의 제 조각을 갖는다.
- `+chip`: chip 마다 제 조각만 더했다. 그래서 모든 chip 의 값을 아직 더해야 한다.
- `all_reduce … ^`: 연결이 그것을 더하고, 그 뒤에는 모든 chip 이 온전한 같은 값을 갖는다.

`moonlet show` 는 같은 것을 장치 하나의 자리에서 말한다: 실제 모양 (괄호 안은 전체 크기), 들고 있는 바이트, 누구와 통신하는지.

```console
$ moonlet show --device 1 mlp.system.moonlet
device 1  chip:1      7 steps, the same on devices 0 1
its cells: ffn 8..15 of 16
step              from     makes     shape here(whole)   bytes  held
ld1   load                 x         tok:8 hidden:4        128   128
ld2   load                 up        hidden:4 ffn:8(16)    128   256
ld3   load                 down      ffn:8(16) hidden:4    128   384
m1    matmul      ld1 ld2  wide_dot  tok:8 ffn:8(16)       256   640
e1    silu        m1       wide      tok:8 ffn:8(16)       256   640
m2    matmul      e1 ld3   mlp.p     tok:8 hidden:4        128   512
ar1   all_reduce  m2       mlp       tok:8 hidden:4        128   256
      └ with 0, over nvswitch
returns mlp
most held: 640, at m1: wide_dot 256, x 128, up 128, down 128
```

이제 chip 마다 프로세스 하나로 돌리고, 모델을 나누지 않고 계산한 NumPy 의 값과 맞댄다.

```console
$ moonlet split mlp.system.moonlet -o parts
parts: p0.prog run.plan system.moonlet
$ moonlet run parts --inputs inputs --results out
2 devices, one process each: 3209587 3209589
mlp : {tok:8, hidden:4} f32 ^ → out/mlp.npy
$ python3 -c "
> import numpy as np
> x, up, down = (np.load(f'inputs/{n}.npy') for n in ['x', 'up', 'down'])
> h = x @ up
> print(np.allclose(np.load('out/mlp.npy'), h / (1 + np.exp(-h)) @ down))"
True
```

[시작하기](docs/ko/getting-started.md) 에서 이것을 한 단계씩 따라 한다. 다른 배치와 틀린 배치도 해 본다.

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
| 나뉜 프로그램 자체를 짧은 글로 읽고, 고치고, 검사하기 | Moonlet |

Moonlet 은 기계와 프로그램을 글 파일 하나에 둔다. level, 연결, 메모리가 있고, 모든 단계가 통신까지 적혀 있다. `moonlet check` 에는 이 파일만 있으면 된다. 부분합 말고도 덧댐, 통신이 맞는 연결에 있는지, 값이 메모리에 들어가는지를 본다. 틀린 것이 있으면 규칙과 줄을 말하고, 아무것도 고치지 않는다.

두 프로그램이 같다고 증명하지는 않는다. `moonlet compare` 는 고른 입력으로 둘을 돌려 견준다. 학습은 없고, 이미 있는 PyTorch 나 JAX 코드를 읽지 않는다.

## 상태

초기 버전이고 형식은 바뀔 수 있다.

- **되는 것:** 여러 level 의 장치로 모델을 컴파일하기, 검사하기, 작은 프로그램을 컴퓨터 한 대의 CPU 에서 장치마다 프로세스 하나로 돌리기.
- **안 되는 것:** GPU 나 다른 하드웨어용 backend 가 없고, 컴퓨터 여러 대에서 돌지 않고, 빠르게 만들지 않았다. transformer 는 컴파일만 했고 돌려 보지 않았다.
- **일부러 안 하는 것:** 컴파일러는 배치에 적힌 대로 한다. 더 나은 배치를 찾지 않는다.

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
```

저마다 무엇을 하고 무엇에 기대는지는 [늘리기](docs/ko/extending.md#crate-들) 에 있다.

## 라이선스

Copyright The Moonlet Authors. Apache License 2.0 을 따른다. [LICENSE](LICENSE) 를 본다.
