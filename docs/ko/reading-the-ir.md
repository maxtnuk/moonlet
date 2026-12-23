# IR 읽기

IR 파일이 한 줄마다 무엇을 말하는지, 어떻게 검사하는지 적는다. 이 파일은 `moonlet compile` 이 쓴다. 손으로 쓰거나 고쳐도 된다. 정확한 규칙은 [명세 (영어)](../../SPEC.md) 에 있다.

## 작은 파일 하나

`y = x · W`, 축 `hidden` 을 따라 더하는 행렬 곱이다. `hidden` 을 chip 두 개로 나눴다.

```console
$ cat examples/matmul-2-chips.system.moonlet
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
```

| 줄 | 뜻 |
|---|---|
| `level chip device` | 계산하는 것의 이름은 `chip` 이다. |
| `level node = chip × 2  nvswitch bw=900` | node 하나에 chip 이 둘 있고, 한 방향 900 GB/s 인 `nvswitch` 연결로 이어진다. |
| `chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64` | chip 마다 `x` 의 제 조각을 바깥에서 읽는다. `x` 는 모두 8 × 4 칸이다. `/chip` 은 `hidden` 이 chip 으로 나뉘었다는 뜻이라, chip 하나는 8 × 2 칸을 갖는다. |
| `chip:ld2: load W …` | `W` 도 같다. chip 마다 4 줄 가운데 2 줄을 갖는다. |
| `chip:m1: matmul … contract=hidden → y.p : {…} +chip` | chip 마다 제 조각끼리 곱하고, 가진 만큼의 `hidden` 을 따라 더한다. 결과의 모양은 온전하지만 합의 일부일 뿐이다. `+chip` 이 그것을 말한다: chip 끼리 더해야 진짜 값이 된다. `after(…)` 는 두 load 가 먼저 끝나야 한다는 뜻이다. |
| `nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {…} ^` | nvswitch 연결이 두 chip 의 몫을 더한다. `^` 는 이제 모든 chip 이 온전한 같은 값을 갖는다는 뜻이다. |
| `return y` | 프로그램의 결과. |

## 한 줄의 부분들

```text
chip      :  m1   :  matmul x[…], W[…] contract=hidden  →  y.p   :  {tok:8, ffn:16} f64 +chip   after(chip:ld1, chip:ld2)
바이너리     이름    명령                                    값 이름  타입: 크기와 상태          기다리는 것
```

- **바이너리**: 그 일을 맡은 기계의 부분. 계산하는 장치 (`chip`) 이거나 연결의 종류 (`nvswitch`, `ib`) 다. 이름은 토폴로지에서 오고 [무엇이든 된다](getting-started.md#이름은-당신-것).
- **명령**: 하는 일, 피연산자의 이름, `contract=hidden` 같은 설정. 설정은 수일 수도 있다: `rmsnorm x[tok, hidden] over=hidden eps=1e-5` 는 평균에 10⁻⁵ 을 더해, 0 뿐인 줄을 0 으로 나누지 않게 한다.
- **크기** 는 장치 하나가 가진 조각이 아니라 전체 값의 크기다.
- **원소 타입**: 한 칸을 담는 형식. 여기서는 `f64` 다. 늘 적으며, `convert` 명령만 이것을 바꾼다 ([SPEC 3.8](../../SPEC.md#38-element-types)).
- **`after`** 만이 실행 순서를 정한다. 줄의 차례에는 뜻이 없다. 값을 읽는 줄은 그 값을 만드는 줄을 바로, 또는 다른 줄을 거쳐 기다려야 한다.

## 상태

값의 타입은 장치마다 그 값의 무엇을 갖는지 말한다. 표시는 넷이다.

| 표시 | chip 이 가진 것 | 온전하게 만드는 길 |
|---|---|---|
| `hidden:4/chip` | 그 축의 제 조각 | 조각을 이어 붙인다: `all_gather` |
| `+chip` | 부분합. 칸은 다 있지만 저마다 합의 일부다 | chip 끼리 더한다: `all_reduce` |
| `^` | 온전한 값. 모든 chip 이 같다 | 이미 온전하다 |
| `@node:0` | node 0 에 있을 때만 갖는다 | 다른 곳으로 옮긴다: `send` |

- level 이 여럿이면 저마다 표시가 있을 수 있다. `{tok:8/node, ffn:16} f64 +chip` 은 node 들에 나뉘어 있고 node 안에서는 부분합이다.
- `^chip` 은 node 안의 모든 chip 에 사본이 있다는 뜻이다. `^` 만 있으면 모든 장치다.
- `hidden:4/(node·chip)` 은 축 하나를 두 level 에 나눈다. 앞의 것이 크게 센다: node 0 이 앞 절반을 갖는다.
- `ffn:16▹18{0}` 은 16 개짜리 축을 3 으로 나눌 수 있게 0 을 덧대어 18 개로 늘린 것이다.
- `tok:..4096` 은 많아야 4096 개인 축이다. 진짜 크기는 프로그램이 시작할 때 입력에서 읽는다. `tok:..4096▹×8{0}` 은 같은 축에 0 을 덧대어 8 의 배수로 늘린 것이다 ([SPEC 1.6](../../SPEC.md#16-sizes-that-are-known-when-the-program-starts)).

표시는 명령과 입력에서 정해진다. [SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state) 에 그 표가 있고, 명령마다 무엇을 계산하는지도 있다.

## 파일 검사하기

`moonlet check` 는 파일을 읽고, 다시 출력해도 같은지 보고, 명세의 모든 규칙을 잰다.

```console
$ moonlet check examples/matmul-2-chips.system.moonlet
examples/matmul-2-chips.system.moonlet: 4 instructions, 0 violations, 0 notes
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

[`matmul-2-chips-broken.system.moonlet`](../../examples/matmul-2-chips-broken.system.moonlet) 에서는 `matmul` 이 결과가 벌써 온전하다고 적었다 (`+chip` 대신 `^`).

```console
$ moonlet check examples/matmul-2-chips-broken.system.moonlet
examples/matmul-2-chips-broken.system.moonlet: 4 instructions, 2 violations, 0 notes
  violation OP2  chip:m1 (line 8): matmul: the output must be {tok:8, ffn:16} f64 +chip, found {tok:8, ffn:16} f64 ^
  violation AR1  nvswitch:ar1 (line 9): the input must have +chip, the partial sum to reduce: {tok:8, ffn:16} f64
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 2, "rules": {"OP2": 1, "AR1": 1}}, "notes": {"n": 0, "rules": {}}}
```

- `OP2` 와 `AR1` 은 [명세](../../SPEC.md#3-rules) 의 규칙 이름이다.
- *note* 는 명세가 아직 정하지 않은 점이다.
- 종료 코드는 어김이 없으면 0, 어김이 있거나 글을 못 읽으면 1, 쓰는 법이 틀리면 2 다.

### 장치의 메모리

토폴로지는 장치에 어떤 메모리가 있는지도 말할 수 있다. 그러면 값은 그 가운데 하나에 있다. 타입 끝에 `in scratch` 라고 적고, 적지 않으면 기본 메모리다. [`matmul-4-cores.system.moonlet`](../../examples/matmul-4-cores.system.moonlet) 에서는 core 넷이 `dram` 하나를 함께 쓰고, 저마다 작은 `scratch` 가 있고, 거기 있는 것만 곱한다.

```text
  memory dram of chip  dram size=16GiB
  memory scratch of core  scratchpad size=512KiB  from dram bw=32
  compute matmul, mul, add in scratch
```

그래서 `copy` 줄이 값을 그리로 가져가고 다시 가져온다. `--memory` 를 주면 `moonlet check` 가 메모리마다 얼마나 쓰는지, 어느 줄에서 가장 많이 쓰는지, 무엇이 차지하는지도 말한다.

```console
$ moonlet check --memory examples/matmul-4-cores.system.moonlet
examples/matmul-4-cores.system.moonlet: 7 instructions, 0 violations, 0 notes
  memory dram: 1179648 of 17179869184 bytes at core:ld2 (line 10): W 4 × 262144, x 4 × 32768
  memory scratch: 425984 of 524288 bytes at core:m1 (line 13): W.s 262144, product.s 131072, x.s 32768
{"files": 1, "instrs": 7, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

메모리의 크기보다 많으면 어김이다 (ME4). 무엇을 세는지는 [SPEC 3.10](../../SPEC.md#310-memory-provisional) 에 있다. CPU 로 이런 파일을 돌릴 수 있지만, [메모리는 흉내만 낸다](running.md#다른-메모리).

### 조각씩 차례로

값이 작은 메모리에 다 들어가지 않을 수 있다. 그러면 반복이 조각을 하나씩 돈다. [`matmul-4-cores-rounds.system.moonlet`](../../examples/matmul-4-cores-rounds.system.moonlet) 은 네 배 긴 `x` 를 같은 `scratch` 로 곱한다.

```text
  core:lp1: loop i:4 → product.p : {tok:256, o:512} f32 +core  after(core:ld1, core:cp1)
    core:cp2: copy x[tok/i, h/core] → x.s : {tok:256/i, h:512/core} f32 in scratch
    core:m1: matmul x.s[tok/i, h/core], W.s[h/core, o] contract=h → product.s : {tok:256/i, o:512} f32 +core in scratch  after(core:cp2)
    core:cp3: copy product.s[tok/i, o] → product.i : {tok:256/i, o:512} f32 +core  after(core:m1)
    yield product.i
```

- **`loop i:4`** 는 들여쓴 줄을 네 번 한다. 그 안에서 `/i` 는 `/core` 처럼 읽는다. `tok:256/i` 는 i 번째 차례의 조각이고 64 칸이다.
- **`yield product.i`** 는 조각을 반복에 넘기고, 반복은 넷을 차례대로 이어 붙인다. 그래서 `product.p` 는 `/i` 없이 `tok` 을 다 갖는다.
- **합** 도 같다. 곱셈이 더하는 축 `h` 를 차례로 자르면 한 차례는 합의 일부만 만든다. 표시는 `+i` 이고, 반복이 모두 더한다.
- **`carry s=first`** 를 `loop i:4` 뒤에 적으면 값 하나를 다음 차례로 넘긴다.

core 하나에 필요한 메모리는 앞과 같은 425984 바이트다.

```console
$ moonlet check --memory examples/matmul-4-cores-rounds.system.moonlet
examples/matmul-4-cores-rounds.system.moonlet: 8 instructions, 0 violations, 0 notes
  memory dram: 4194304 of 17179869184 bytes at noc:ar1 (line 17): product.p 4 × 524288, product 4 × 524288
  memory scratch: 425984 of 524288 bytes at core:m1 (line 14): W.s 262144, product.s 131072, x.s 32768
{"files": 1, "instrs": 8, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

이런 파일은 손으로 적고 검사할 수 있다. `moonlet run`, `compare`, `time` 은 차례를 하나씩 돈다 ([더 보기](running.md#조각을-도는-반복)). `moonlet compile` 은 아직 적어 주지 않는다. 규칙은 [SPEC 1.7](../../SPEC.md#17-loops-provisional) 에 있다.

### 찾지 못하는 것

**글이 서로 맞는지를 볼 뿐, 뜻한 대로인지는 모른다.** `add` 를 쓰려다 `mul` 을 쓴 것은 타입이 같아서 알아채지 못한다. [`moonlet same` 과 `moonlet compare`](comparing.md) 는 알아챌 수 있다.
