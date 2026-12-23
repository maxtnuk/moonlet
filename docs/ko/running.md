# 돌리기

IR 파일을 이 컴퓨터에서 장치마다 프로세스 하나로 돌리는 법이다. 예는 [IR 읽기](reading-the-ir.md#작은-파일-하나) 의 chip 두 개짜리 곱이다.

## 장치마다의 프로그램

`moonlet split` 은 장치마다 할 일을 적어 낸다. 예의 두 chip 은 같은 일을 하므로 프로그램이 하나다. pipeline 이면 여럿이 된다. 어느 장치가 어느 프로그램을 돌리는지는 `run.plan` 에 있다.

```console
$ moonlet split examples/matmul-2-chips.system.moonlet -o parts
parts: p0.prog run.plan system.moonlet
$ cat parts/p0.prog
moonlet device program (provisional)
source fnv1a64:07bca1330a6790a1
levels chip × 2

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
  return y
$ cat parts/run.plan
moonlet run plan (provisional)
source fnv1a64:07bca1330a6790a1
device 0 chip:0 runs p0
device 1 chip:1 runs p0
```

`moonlet join` 은 거꾸로 간다. 폴더를 믿지 않고 파일마다 `system.moonlet` 과 맞대어 검사한 뒤, 프로그램들을 합친 글을 출력한다.

```console
$ moonlet join parts | cmp - examples/matmul-2-chips.system.moonlet && echo same
same
```

이 파일들은 자동으로 만든 것이라 손으로 고치지 않는다. 형식은 임시다 ([도구 참고 (영어)](../tools-reference.md#device-programs)).

## 프로그램 돌리기

`moonlet run` 은 장치마다 프로세스를 하나씩 띄운다. 프로세스는 저마다 입력에서 자기 조각을 읽고, 자기 프로그램을 실행하고, TCP 로 다른 장치와 값을 주고받는다. 다른 프로세스를 지휘하는 프로세스는 없다. 프로그램에 통신이 있는 곳에서만 서로 기다린다.

```console
$ moonlet run parts --inputs examples/matmul-2-chips.inputs --results out --record recording
2 devices, one process each: 1708632 1708634
y : {tok:8, ffn:16} f64 ^ → out/y.npy
$ ls out
y.device0.npy
y.device1.npy
y.npy
$ python3 -c "
> import numpy as np
> x, W, y = (np.load(f) for f in ['examples/matmul-2-chips.inputs/x.npy', 'examples/matmul-2-chips.inputs/W.npy', 'out/y.npy'])
> print(y.shape, (y == x @ W).all())"
(8, 16) True
```

- **입력과 결과는 NumPy 파일이다** (`.npy`, little-endian, C order). 입력 폴더에는 읽을 값마다 전체 값이 든 파일이 하나씩 있다. 파일의 수는 그 값의 [원소 타입](../../SPEC.md#38-element-types) 이 정확히 나타낼 수 있어야 한다. `bf16` 이면 저장하기 전에 반올림해 둔다. NumPy 는 보통 `f64` 로 계산하니, `f32` 인 값이면 `x.astype(np.float32)` 를 저장한다. `y.device1.npy` 는 장치 1 이 돌려준 것이고, `y.npy` 는 모든 조각을 합친 것이다. 같아야 하는 사본은 비트까지 맞대어 본다. `return y, z` 면 두 값마다 이런 파일이 있다.
- **축에 상한만 줄 수 있다**: 모델에 `dim tok: ..4096`. 그러면 같은 프로그램이 1 부터 4096 까지 어떤 크기의 입력으로도 돈다. 장치마다 입력 파일의 머리에서 크기를 읽으므로 그 파일이 있어야 한다. 그 축을 가진 입력은 모두 크기가 같아야 하고, 서로 다른 크기를 찾은 장치들은 함께 시작하지 않는다.
- **잘못은 되도록 시작하기 전에 찾는다**: 서로 맞지 않는 파일, 없거나 크기가 다른 입력, backend 가 실행하지 못하는 명령. 도는 중에 한 장치가 실패하면 나머지는 그 장치를 밝힌 오류를 내고 멈추며, 남는 프로세스가 없다.
- **장치를 하나씩 따로 띄울 수도 있다.** `moonlet run` 이 부르는 것은 클러스터 관리 도구가 부를 명령과 같다: `moonlet run parts --device 1 --join 127.0.0.1:4000 …`. 장치 0 이 그 주소에서 기다린다. 모든 장치가 모일 때까지 기다릴 시간은 `--timeout <초>` 로 준다 (안 주면 30).
- **이 컴퓨터 안에서만 된다.** 연결에 인증도 암호화도 없어서 loopback 주소만 받는다. 자세한 것은 [도구 참고 (영어)](../tools-reference.md#running-device-programs) 에 있다.

## 장치 하나만 혼자

`--record` 는 장치마다 받은 값을 저장한다. 그것이 있으면 다른 장치도 네트워크도 없이 한 장치만 다시 돌릴 수 있고, 결과는 비트까지 같다.

```console
$ moonlet run parts --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone
device 1: y → alone/y.device1.npy
$ cmp out/y.device1.npy alone/y.device1.npy && echo same
same
```

## 실행 파일

여기까지의 `moonlet run` 은 프로그램을 한 줄씩 해석한다. `moonlet build` 는 프로그램마다 Rust 소스를 만들어 컴파일한다. 소스는 사람이 읽으라고 낸 것이다. 코드 위에 그 IR 줄이 있고, 계산은 반복문으로 풀려 있다.

```console
$ moonlet build parts -o built
built: p0
$ sed -n '/chip:m1:/,/^$/p; /^fn matmul_1/,/^}/p' built/rust-source/src/p0.rs
    // chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
    v.y_p.set(matmul_1(&v.x, &v.W));
    v.W.clear();
    v.x.clear();

fn matmul_1(in0: &Tensor, in1: &Tensor) -> Tensor {
    let (a, b) = (in0.data(), in1.data());
    let mut y = vec![0.0; 128];
    for i_tok in 0..8 {
        for i_hidden in 0..2 {
            for i_ffn in 0..16 {
                y[i_tok * 16 + i_ffn] += a[i_tok * 2 + i_hidden] * b[i_hidden * 16 + i_ffn];
            }
        }
    }
    Tensor::new(vec![8, 16], y)
}
$ moonlet run parts --built built --inputs examples/matmul-2-chips.inputs --results out-built
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} f64 ^ → out-built/y.npy
$ cmp out/y.npy out-built/y.npy && echo same
same
$ built/p0 --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone-built
device 1: y → alone-built/y.device1.npy
```

- **실행 파일 하나가 장치 하나다.** `moonlet run --device` 의 옵션을 폴더만 빼고 그대로 받는다. 장치 번호도 옵션이라, 프로그램이 같은 장치들은 실행 파일도 같이 쓴다. 실행 파일인 장치와 해석기인 장치를 한 실행에 섞을 수 있다.
- **같은 계산을 하는 명령은 함수 하나를 함께 쓴다.** 모델의 층들이 그렇다. 그래서 빌드 시간은 층 수에 비례해서만 늘어난다.
- **결과는 해석기와 비트까지 같다.** 더하는 차례가 같기 때문이다.
- **상한만 있는 축** 은 소스에서 변수 `size_tok` 이고, 8 조각으로 나눈 한 조각은 `part_tok_8` 칸이다. 실행 파일은 시작할 때 입력에서 크기를 읽으므로, 한 번 만들면 어떤 크기에도 쓴다.
- **실행 파일은 제 시스템을 안다.** 다른 시스템이나 다른 장치의 것이면 오류를 내고 멈춘다.
- **만들 때 `cargo` 와 Moonlet 의 소스가 필요하다.** Moonlet 이 crates.io 에 없기 때문이다. 소스는 `moonlet` 을 빌드한 곳에서 찾고, 다른 곳이면 `--moonlet <폴더>` 로 준다. `CARGO_TARGET_DIR` 을 정해 두면 컴파일한 라이브러리가 남아 다음부터 빠르다.
- **해석기가 아는 명령만** 만들 수 있다. 나머지는 컴파일하기 전에 목록으로 알려 준다.

## 다른 메모리

값은 기본 메모리가 아닌 [다른 메모리](reading-the-ir.md) 에 있을 수 있다. 보기: `x.s : {tok:64, h:512/core} f32 in scratch`. CPU 에는 그런 메모리가 없다. `moonlet run`, `build`, `compare`, `time` 은 그 값을 보통 메모리에 두고, 표준 오류에 한 번 알린다:

```text
note: ordinary memory stands for scratch: the values are right, but sizes are not enforced and times are not real
```

값은 맞지만 크기를 지키는지는 보지 않고, 시간은 실제가 아니라는 뜻이다. [직접 만든 장치 프로그램](extending.md#backend-가-제-메모리를-가질-때) 은 메모리를 정말 여럿 가질 수 있다.

## 조각을 도는 반복

[값을 조각씩 차례로 도는](reading-the-ir.md#조각씩-차례로) 반복은 장치 프로그램의 한 줄이고, 몸의 줄들이 그 아래에 있다. 장치는 그 줄들을 차례마다 한 번씩 한다.

- **읽는 조각** `x[tok/i]` 은 다른 메모리로 갈 때만 베낀다. 차례들이 함께 만드는 결과의 자리는 시작할 때 한 번 잡고, 조각을 만드는 줄이 할 수 있으면 그 자리에 바로 쓴다.
- **합** `+i` 는 차례마다 반올림한다. 그래서 반복 없이 더한 것과 끝자리가 다를 수 있다.
- **차례 안에서만 쓰는 값** 은 그 차례에서 아무도 더 읽지 않으면 놓는다. 그래서 작은 메모리를 다음 차례가 다시 쓴다. 장치 [`f32-scratch`](extending.md#backend-가-제-메모리를-가질-때) 에는 정말로 따로 된 512 KiB 가 있다. 이것이 `matmul-4-cores-rounds.system.moonlet` 을 돌린다. 반복이 없으면 이 곱에는 896 KiB 가 든다.
- **반복 안의 통신** 은 이름에 차례 번호가 들어간다. 녹화한 폴더에서 반복 `core:lp1` 안의 합 `noc:ar1` 은 `noc.lp1_0_ar1.npy`, `noc.lp1_1_ar1.npy`, … 이다.

`moonlet time` 은 반복을 한 줄로 잰다. `moonlet build` 는 아직 거절한다.

## 종류가 다른 장치

**임시다: 이 문법은 첫걸음이고 바뀔 수 있다.** 파일 하나에 프로그램을 여럿 두고, 저마다 다른 장치 묶음에 맡길 수 있다. [`prep-2-chips.system.moonlet`](../../examples/prep-2-chips.system.moonlet) 에서는 CPU 가 `x = raw · P` 를 계산하고 두 chip 이 그것을 쓴다.

```
program prep on cpu[0]
  …
  cpu:m1: matmul raw[tok, feat], P[feat, hidden] contract=feat → x : {tok:8, hidden:4} f64 ^  after(cpu:ld1, cpu:ld2)

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8, hidden:4/chip} f64  after(prep/cpu:m1)
  …
```

```console
$ moonlet check examples/prep-2-chips.system.moonlet
examples/prep-2-chips.system.moonlet: 7 instructions, 0 violations, 0 notes
  program prep on cpu[0] sends x (by train/pcie:mv1)
  program train on chip[0..1] sends nothing
{"files": 1, "instrs": 7, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
$ moonlet split examples/prep-2-chips.system.moonlet -o prep-parts
prep-parts: p0.prog p1.prog run.plan system.moonlet
$ grep device prep-parts/run.plan
device 0 chip chip:0 runs p0
device 1 chip chip:1 runs p0
device 2 cpu cpu:0 runs p1
```

`run` 과 `build` 는 그대로 쓴다. 어느 종류든 장치마다 프로세스가 하나다. 프로그램의 입력은 그 이름의 폴더에 둔다: `inputs/prep/raw.npy`.

한 종류를 내장 CPU backend 가 아닌 것으로 실행하려면 그 종류를 맡을 프로그램을 준다. `./my-device` 자리에는 [직접 짠 프로그램](extending.md#backend-더하기) 이 온다.

```bash
moonlet run prep-parts --inputs inputs --results out --device-program cpu=./my-device
```

- 이 옵션으로 준 프로그램만 쓰고, 저절로 찾지는 않는다.
- `--built` 와 함께 쓰면 그 종류의 장치는 여기 준 프로그램이고, 나머지는 실행 파일이다. 그래도 `moonlet build` 는 모든 종류의 프로그램을 만들기 때문에, 다른 backend 만 아는 명령이 있는 시스템은 만들 수 없다.
- 지금은 장치 하나에서 도는 프로그램에서만 값을 옮겨 올 수 있다. 거절하는 것은 SPEC [1.4](../../SPEC.md#14-several-programs-in-one-file-provisional) 와 [3.7](../../SPEC.md#37-rules-for-several-programs-provisional) 에 적었다.
