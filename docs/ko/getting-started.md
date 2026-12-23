# 시작하기

Moonlet 은 모델의 계산을 그대로 둔다. 그 옆에 장치들이 어떻게 이어져 있는지, 어느 축을 어느 장치들에 나누는지 적는다. Moonlet 은 이것으로 누가 값마다 어느 부분을 갖고 어디서 통신하는지 적은 계획을 만들고, 돌리기 전에 검사한다. 가장 좋게 나누는 방법을 찾아 주지 않고, 역전파를 모르고, 실제로 쓰는 큰 모델로 해 보지 않았다 ([상태와 한계](status.md)).

이 쪽은 작은 모델에서 결과까지 한 단계씩 간다. `moonlet` ([설치](../../README.ko.md#설치)) 과, 수를 들여다볼 때 쓸 NumPy 가 있는 Python 이 필요하다.

저장소 폴더에서 시작해, 예를 복사한 폴더에서 일한다.

```console
$ cp -r examples/small-mlp my-mlp && cd my-mlp
$ ls
grid.place.moonlet
grid.topo.moonlet
inputs
mlp.logical.moonlet
rack.place.moonlet
rack.topo.moonlet
split-ffn.place.moonlet
split-hidden.place.moonlet
two-chips.topo.moonlet
```

이름의 끝이 파일에 무엇이 들었는지 말한다. 앞의 셋은 사람이 쓰고, 넷째는 컴파일러가 그 셋으로 만든다.

| 끝 | 내용 |
|---|---|
| `.logical.moonlet` | [모델](#1-모델) |
| `.topo.moonlet` | [토폴로지](#2-토폴로지), 곧 장비 |
| `.place.moonlet` | 모델을 장비에 놓는 [배치](#3-배치) |
| `.system.moonlet` | [시스템 IR](#4-컴파일): 모든 장치의 프로그램 |

## 1. 모델

모델은 축에 이름이 있는 텐서의 함수다. 장치 이야기는 없다.

```console
$ cat mlp.logical.moonlet
mlp(x : {tok:8, hidden:4}, up : {hidden, ffn:16}, down : {ffn, hidden}):
  wide = silu(x *[hidden] up)
  y = wide *[ffn] down
  return y
```

`x` 는 8 × 4 칸이다. `*[hidden]` 은 곱해서 `hidden` 을 따라 더한다. 여기서는 행렬 곱이다. 축의 크기는 한 번만 적으면 된다.

`moonlet logical` 은 모델을 검사하고 한 줄에 계산 하나로 풀어 낸다.

```console
$ moonlet logical mlp.logical.moonlet
mlp(x : {tok:8, hidden:4} f32, up : {hidden:4, ffn:16} f32, down : {ffn:16, hidden:4} f32):
  wide_dot = x ·[hidden] up
  wide = silu(wide_dot)
  y = wide ·[ffn] down
  return y
```

모델 쓰기 (영어): [글로](../../crates/frontend/logical/README.md), [Python 으로](../../crates/frontend/python/README.md).

## 2. 토폴로지

```console
$ cat two-chips.topo.moonlet
level chip device
level node = chip × 2  nvswitch bw=900
```

*level* 은 기계 안의 묶음 한 종류다. 첫 줄은 계산하는 것의 이름이 `chip` 이라는 말이다. 둘째 줄은 `node` 하나가 chip 둘이고, 한 방향 900 GB/s 인 `nvswitch` 연결로 이어진다는 말이다. 소수도 된다: 1 Gb/s 이더넷은 `eth bw=0.125` 다.

### 이름은 당신 것

Moonlet 은 장치나 연결의 종류를 모른다. `chip`, `node`, `nvswitch` 는 이 파일이 지은 이름일 뿐이다. 다른 기계에서는 다른 이름을 쓴다.

```console
$ cat rack.topo.moonlet
level core device
level board = core × 2  bus bw=100
level rack = board × 2  cable bw=10
```

보드 두 장에 코어가 넷이다. 같은 모델이 여기서도 돈다 ([아래](#7-결과가-같은가)).

### 스위치 없이 이어진 것

위와 같은 level 줄은 묶음의 멤버를 스위치 하나로 잇는다. 그래서 누구나 누구에게 한 걸음에 닿는다. 옆끼리만 이은 기계도 많다. 줄 끝의 낱말이 그것을 말한다.

```console
$ cat grid.topo.moonlet
level core device
level row = core × 4  wire bw=100  ring
level grid = row × 2  wire bw=100  line
```

두 줄 (row) 에 코어가 여덟이다. 한 줄의 코어 넷은 고리 (`ring`) 다: 저마다 다음 것과, 마지막 것은 첫 것과 이어진다. 두 줄의 같은 자리 코어끼리는 줄 (`line`) 이다: 옆끼리만 이어진다. `full` 은 모두를 서로 잇는다. 격자는 방향마다 level 이 하나라서, 한 줄 안의 통신은 `core` 로, 줄 사이의 통신은 `row` 로 한다. 고리를 어떻게 도는지는 프로그램을 돌리는 쪽의 일이다. 프로그램은 어느 장치가 함께하는지만 말한다 ([SPEC 1.2](../../SPEC.md#12-the-system-file)).

## 3. 배치

*배치* 는 어느 축을 어느 level 에 나눌지 적는다. 나머지 두 파일의 이름도 적혀 있어서, 컴파일러에는 이 파일만 준다.

```console
$ cat split-ffn.place.moonlet
use mlp.logical.moonlet
use two-chips.topo.moonlet

place mlp on G:
  chip: ffn
```

`chip: ffn` 은 이 축이 있는 모든 입력에서 chip 마다 `ffn` 의 한 조각을 갖는다는 뜻이다. `G` 는 토폴로지를 가리킨다.

## 4. 컴파일

```console
$ moonlet compile split-ffn.place.moonlet -o split-ffn.system.moonlet
$ cat split-ffn.system.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4} f32 ^
  chip:ld2: load up ← ext → up : {hidden:4, ffn:16/chip} f32
  chip:ld3: load down ← ext → down : {ffn:16/chip, hidden:4} f32
  chip:m1: matmul x[tok, hidden], up[hidden, ffn/chip] contract=hidden → wide_dot : {tok:8, ffn:16/chip} f32  after(chip:ld1, chip:ld2)
  chip:e1: silu wide_dot[tok, ffn/chip] → wide : {tok:8, ffn:16/chip} f32  after(chip:m1)
  chip:m2: matmul wide[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:4} f32 +chip  after(chip:e1, chip:ld3)
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
  return mlp
```

시스템 전체의 IR 이다. `→` 뒤를 본다.

- `up` 과 `down` 은 나뉘었다, `ffn:16/chip`: chip 마다 16 개 가운데 8 개를 읽는다. `x` 에는 `ffn` 이 없으니 chip 마다 전부 갖는다, `^`.
- `silu` 는 칸마다 따로 하는 계산이라 `wide` 는 나뉜 채로 있다.
- 결과의 이름은 배치와 상관없이 함수의 이름 `mlp` 다. 모델에서는 `y` 라고 부른다.
- `m2` 는 `ffn` 을 따라 더하는데 chip 마다 절반만 갖고 있다. 그래서 결과 `mlp.p` 는 *부분합*, 곧 합의 일부다: `+chip`.
- 그래서 컴파일러가 두 절반을 더하는 `all_reduce` 를 넣는다.

표기 전체는 [IR 읽기](reading-the-ir.md) 에 있다.

## 5. 돌리기

`moonlet split` 은 장치마다 프로그램을 하나씩 쓰고, `moonlet run` 은 장치마다 프로세스를 하나씩 띄운다.

```console
$ moonlet split split-ffn.system.moonlet -o parts
parts: p0.prog run.plan system.moonlet
$ moonlet run parts --inputs inputs --results out
2 devices, one process each: 3209587 3209589
mlp : {tok:8, hidden:4} f32 ^ → out/mlp.npy
```

입력은 모델의 입력마다 하나씩 있는 NumPy 파일이고 전체 값이 들어 있다. 프로세스는 저마다 제 조각을 읽는다. 결과를, 모델을 나누지 않고 NumPy 로 계산한 값과 맞댄다.

```console
$ python3 -c "
> import numpy as np
> x, up, down = (np.load(f'inputs/{n}.npy') for n in ['x', 'up', 'down'])
> h = x @ up
> y = np.load('out/mlp.npy')
> print(y.shape, np.allclose(y, h / (1 + np.exp(-h)) @ down))"
(8, 4) True
```

장치 하나만 돌리기, 실행 파일, 다른 종류의 장치는 [돌리기](running.md) 에 있다.

## 6. 다른 배치

다른 배치는 `hidden` 을 나눈다. 모델과 토폴로지는 그대로다.

```console
$ diff split-ffn.place.moonlet split-hidden.place.moonlet
5c5
<   chip: ffn
---
>   chip: hidden
$ moonlet compile split-hidden.place.moonlet -o split-hidden.system.moonlet
$ grep '  nvswitch:' split-ffn.system.moonlet
  nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
$ grep '  nvswitch:' split-hidden.system.moonlet
  nvswitch:ar1: all_reduce wide_dot.p group=chip op=sum order=[0 1] → wide_dot : {tok:8, ffn:16} f32 ^  after(chip:m1)
  nvswitch:ag1: all_gather mlp.s group=chip axis=hidden order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(chip:m2)
```

이제 chip 들이 두 번 통신한다.

- 첫 곱이 `hidden` 을 따라 더하므로 이번에는 그것이 부분합이다. `silu` **앞에서** 더해야 한다: `silu(a) + silu(b)` 는 `silu(a + b)` 가 아니다. 이 합은 8 × 4 가 아니라 8 × 16 칸이다.
- 끝에는 chip 마다 결과의 한 조각이 있다. `all_gather` 가 조각을 이어 붙인다.

단계마다의 까닭은 `moonlet compile --stop-after divide split-hidden.place.moonlet` 으로 본다.

## 7. 결과가 같은가

`moonlet compare` 는 두 파일을 같은 입력으로 돌린다.

```console
$ moonlet compare split-ffn.system.moonlet split-hidden.system.moonlet --inputs inputs | sed '$d'
same
  largest difference 1.1920928955078125e-7 at mlp[tok 1, hidden 1]: reference 1.5240802764892578, changed 1.5240803956985474; allowed 8.078556622107296e-5
```

더한 차례가 달라서 마지막 자리가 다를 수 있다. 잘못이 아니라 반올림이다. 무엇을 같다고 하는지는 [견주기](comparing.md) 에 있다.

[제 이름을 쓰는](#이름은-당신-것) 코어 넷도 결과가 같다. 보드마다 `tok` 의 절반을, 그 안의 코어마다 `ffn` 의 절반을 맡는다.

```console
$ tail -n 3 rack.place.moonlet
place mlp on G:
  board: tok
  core: ffn
$ moonlet compile rack.place.moonlet -o rack.system.moonlet
$ grep -E '  (bus|cable):' rack.system.moonlet
  bus:ar1: all_reduce mlp.p group=core op=sum order=[0 1] → mlp.s : {tok:8/board, hidden:4} f32 ^core  after(core:m2)
  cable:ag1: all_gather mlp.s group=board axis=tok order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(bus:ar1)
$ moonlet compare split-ffn.system.moonlet rack.system.moonlet --inputs inputs | sed '$d'
same
  largest difference 0.0 at mlp[tok 0, hidden 0]: reference 0.43264737725257874, changed 0.43264737725257874; allowed 8.078556622107296e-5, all bits are equal
```

[격자](#스위치-없이-이어진-것) 에 같은 줄로: 줄마다 합하고, 두 줄에서 `tok` 의 반쪽씩을 모은다.

```console
$ tail -n 2 grid.place.moonlet
  row: tok
  core: ffn
$ moonlet compile grid.place.moonlet -o grid.system.moonlet
$ grep -E '  wire:' grid.system.moonlet
  wire:ar1: all_reduce mlp.p group=core op=sum order=[0 1 2 3] → mlp.s : {tok:8/row, hidden:4} f32 ^core  after(core:m2)
  wire:ag1: all_gather mlp.s group=row axis=tok order=[0 1] → mlp : {tok:8, hidden:4} f32 ^  after(wire:ar1)
$ moonlet compare split-ffn.system.moonlet grid.system.moonlet --inputs inputs | sed '$d'
same
  largest difference 1.1920928955078125e-7 at mlp[tok 1, hidden 1]: reference 1.5240802764892578, changed 1.5240803956985474; allowed 8.078556622107296e-5
```

## 8. 틀린 배치

없는 이름을 쓴 배치:

```console
$ sed 's/chip: ffn/chip: fnn/' split-ffn.place.moonlet > typo.place.moonlet
$ moonlet compile typo.place.moonlet
typo.place.moonlet:5:9: there is no axis fnn in mlp
  | chip: fnn
  |       ^
  help: did you mean ffn?
```

모델이 허락하지 않는 배치. `ffn` 을 따라 하는 `softmax` 는 `ffn` 전부가 필요한데 chip 마다 한 조각뿐이다.

```console
$ sed 's/silu(x \*\[hidden\] up)/softmax(x *[hidden] up, over=ffn)/' mlp.logical.moonlet > softmax.logical.moonlet
$ sed 's/mlp.logical/softmax.logical/' split-ffn.place.moonlet > softmax.place.moonlet
$ moonlet compile softmax.place.moonlet
softmax.logical.moonlet:2:10: mlp: the placement does not fit softmax: axis ffn must exist and be neither split nor padded: {tok:8, ffn:16/chip} f32, in 'wide = softmax over ffn (wide_dot)'
  | wide = softmax(x *[hidden] up, over=ffn)
  |        ^
  help: divide another axis. The compiler does not gather in the middle of a program, because the placement does not ask for it
  divided in softmax.place.moonlet:5: chip: ffn
```

컴파일러는 배치를 고쳐 주지 않는다. 무엇이 틀렸는지 말하고 멈춘다.

## 모든 명령

| 명령 | 하는 일 |
|---|---|
| `moonlet logical` | 모델을 검사하고 한 줄에 계산 하나로 풀어 낸다 ([더 보기](../../crates/frontend/logical/README.md)) |
| `moonlet compile` | 모델 · 토폴로지 · 배치에서 IR 파일을 만든다 ([더 보기](../../crates/compiler/compile/README.md)) |
| `moonlet check` | IR 파일을 검사한다 ([더 보기](reading-the-ir.md#파일-검사하기)) |
| `moonlet show` | 장치마다 하는 일을 보여 준다: 모양, 바이트, 메모리, 누구와 통신하는지 ([더 보기](reading-the-ir.md#장치마다-하는-일)) |
| `moonlet why` | 통신 한 줄이 왜 있는지 말한다: 그 전의 상태, 그렇게 만든 곳, 필요한 곳 ([더 보기](reading-the-ir.md#통신이-왜-있는지)) |
| `moonlet topo` | 토폴로지 파일을 정식 꼴로 내고 level 과 바이너리를 알려 준다 ([더 보기](../../SPEC.md#12-the-system-file)) |
| `moonlet split`, `moonlet join` | 장치마다의 프로그램을 쓰고, 그것을 합치면 IR 파일로 돌아오는지 검사한다 ([더 보기](running.md#장치마다의-프로그램)) |
| `moonlet run` | 그 프로그램들을 장치마다 프로세스 하나로 돌리거나, 장치 하나만 혼자 돌린다 ([더 보기](running.md#프로그램-돌리기)) |
| `moonlet build` | 그 프로그램마다 실행 파일을 만든다 ([더 보기](running.md#실행-파일)) |
| `moonlet compare` | 고친 IR 파일과 기준을 돌려 결과를 맞댄다 ([더 보기](comparing.md)) |
| `moonlet same` | 아무것도 돌리지 않고 IR 파일이 모델이 말하는 것을 계산하는지 본다 ([더 보기](comparing.md#모델이-말하는-것을-계산하는가)) |
| `moonlet follow` | PyTorch 프로그램의 기록을 IR 파일과 맞댄다 ([더 보기](comparing.md#pytorch-프로그램이-ir-이-말하는-대로-했는가)) |
| `moonlet time` | 이 컴퓨터에서 명령마다 걸린 시간을 잰다 ([더 보기](comparing.md#시간이-어디로-가는가)) |
| `moonlet-cost` | 명령마다 바이트, 곱셈, 지나는 연결을 세고, 직접 넣은 모델로 시간을 어림한다 ([더 보기](../../crates/compiler/cost/README.ko.md)) |

`moonlet-cost` 는 따로 있는 프로그램이다: `cargo install --locked --path crates/compiler/cost`.
