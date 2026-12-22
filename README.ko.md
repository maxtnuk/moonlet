# Moonlet

**Many small pieces, one orbit. 여러 장치에 나눠 돌리는 프로그램을 적는 IR.**

moonlet 은 아주 작은 위성이다. 수많은 조각 사이에 moonlet 이 많이 모여 토성의 고리를 이룬다.

[English](README.md) · [명세 (영어)](SPEC.md)

## 무엇을 위한 것인가

큰 텐서 프로그램을 여러 장치에서 돌리려면 조각으로 나눈다. 장치마다 행렬의 일부를 갖고, 빠르기가 다른 연결로 중간 결과를 주고받는다. 누가 무엇을 갖고 언제 자료를 옮기는지는 보통 라이브러리 호출과 컴파일러 안에 묻혀 있다. 잘못되어도 그대로 돌면서 틀린 수를 내는 일이 많다.

Moonlet 은 그 결정을 적는 글 형식 (중간 표현, IR) 이다.

- **기계의 어느 부분이 무엇을 하는가.** 명령마다 맡는 *바이너리*가 있다: chip, 또는 `nvswitch`, `ib` 같은 연결 종류.
- **값이 장치마다 어떤 상태인가.** 값마다 어떻게 나뉘었는지, 아직 부분합인지, 어느 장치가 사본을 갖는지가 꼴에 적힌다.
- **무엇이 무엇을 기다리는가.** 실행 순서는 글에 적힌 `after(…)` 만 정한다.

검증기는 빠뜨린 합치기, 맞지 않는 조각, 빠진 기댐 같은 잘못을 실행하지 않고 찾는다.

## 예

`y = x · W` 에서 축 `hidden` 을 chip 두 개로 나눈 것이다 ([`examples/matmul-2-chips.ir`](examples/matmul-2-chips.ir)).

```
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip}
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16}
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} ^  after(chip:m1)
  return y
```

| 줄 | 뜻 |
|---|---|
| `level chip device` | 계산하는 것의 이름은 `chip` 이다. |
| `level node = chip × 2  nvswitch bw=900` | node 하나에 chip 이 둘 있고, 한 방향 900 GB/s 인 `nvswitch` 연결로 이어진다. |
| `chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip}` | chip 마다 `x` 의 제 조각을 바깥에서 읽는다. `x` 는 모두 8 × 4 칸이다. `/chip` 은 `hidden` 이 chip 으로 나뉘었다는 뜻이라, chip 하나는 8 × 2 칸을 갖는다. |
| `chip:ld2: load W …` | `W` 도 같다. chip 마다 4 줄 가운데 2 줄을 갖는다. |
| `chip:m1: matmul … contract=hidden → y.p : {…} +chip` | chip 마다 제 조각끼리 곱하고, 가진 만큼의 `hidden` 을 따라 더한다. 결과의 모양은 온전하지만 합의 일부일 뿐이다. `+chip` 이 그것을 말한다: chip 끼리 더해야 진짜 값이 된다. `after(…)` 는 두 load 가 먼저 끝나야 한다는 뜻이다. |
| `nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {…} ^` | nvswitch 연결이 두 chip 의 몫을 더한다. `^` 는 이제 모든 chip 이 온전한 같은 값을 갖는다는 뜻이다. |
| `return y` | 프로그램의 결과. |

## 빌드

Rust 1.85 이상이 필요하다. 쓰는 라이브러리는 parser `winnow` 하나다. crates.io 에는 올라가 있지 않으니 이 폴더에서 빌드한다.

```bash
cargo build --workspace
cargo nextest run --workspace  # https://nexte.st; or: cargo test --workspace
cargo install --path crates/tools     # 선택: moonlet 을 PATH 에 넣는다
```

## 도구 쓰기

`moonlet check` 는 파일을 읽고, 다시 출력해도 같은지 보고, [명세](SPEC.md) 의 모든 규칙을 잰다. 설치하지 않았으면 `cargo run -q --bin moonlet -- check …` 로 돌린다.

```console
$ moonlet check examples/matmul-2-chips.ir
examples/matmul-2-chips.ir: 4 instructions, 0 violations, 0 notes
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

[`examples/matmul-2-chips-broken.ir`](examples/matmul-2-chips-broken.ir) 에서는 `matmul` 이 결과가 벌써 온전하다고 적었다 (`+chip` 대신 `^`).

```console
$ moonlet check examples/matmul-2-chips-broken.ir
examples/matmul-2-chips-broken.ir: 4 instructions, 2 violations, 0 notes
  violation MM2  chip:m1 (line 8): the output must be {tok:8, ffn:16} +chip, found {tok:8, ffn:16} ^
  violation AR1  nvswitch:ar1 (line 9): the input must have +chip, the partial sum to reduce: {tok:8, ffn:16}
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 2, "rules": {"MM2": 1, "AR1": 1}}, "notes": {"n": 0, "rules": {}}}
```

`MM2` 와 `AR1` 은 명세의 규칙 이름이다. *note* 는 명세가 아직 정하지 않은 점이다. 종료 코드는 어김이 없으면 0, 어김이 있거나 글을 못 읽으면 1, 쓰는 법이 틀리면 2 다.

| 도구 | 하는 일 |
|---|---|
| `moonlet check` | 시스템 IR 파일을 검증한다 |
| `moonlet topo` | topology 파일을 정식 꼴로 내고 level 과 바이너리를 알려 준다 |
| `moonlet logical` | 장치에 놓기 전의, 함수로 쓴 모델을 검사하고 한 줄에 계산 하나로 풀어 낸다 ([README](crates/frontend/logical/README.md)) |
| `moonlet compile` | 모델 · 토폴로지 · 배치에서 시스템 파일을 만든다 ([README](crates/compiler/compile/README.md)) |
| `moonlet split`, `moonlet join` | 장치마다의 프로그램을 쓰고, 그것을 합치면 시스템 파일로 돌아오는지 검사한다 |
| `moonlet build` | 그 프로그램마다 실행 파일을 만든다 |
| `moonlet run` | 그 프로그램들을 장치마다 프로세스 하나로 돌리거나, 장치 하나만 혼자 돌린다 |
| `moonlet compare` | 고친 시스템과 기준을 돌려 결과를 맞댄다 |
| `moonlet time` | 이 컴퓨터에서 명령마다 걸린 시간을 잰다 |
| `moonlet-cost` | 명령마다 바이트, 곱셈, 지나는 연결을 세고, 직접 넣은 모델로 시간을 어림한다 ([README](crates/compiler/cost/README.ko.md)) |

### 장치마다의 프로그램

`moonlet split` 은 장치마다 할 일을 적어 낸다. 예의 두 chip 은 같은 일을 하므로 프로그램이 하나다. pipeline 이면 여럿이 된다. 어느 장치가 어느 프로그램을 돌리는지는 `run.plan` 에 있다.

```console
$ moonlet split examples/matmul-2-chips.ir -o parts
parts: p0.prog run.plan system.ir
$ cat parts/p0.prog
moonlet device program (provisional)
source fnv1a64:8fa22ec57f2fea4f
levels chip × 2

program
  chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip}
  chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16}
  chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum → y : {tok:8, ffn:16} ^  after(chip:m1)
  return y
$ cat parts/run.plan
moonlet run plan (provisional)
source fnv1a64:8fa22ec57f2fea4f
device 0 chip:0 runs p0
device 1 chip:1 runs p0
$ moonlet join parts | cmp - examples/matmul-2-chips.ir && echo same
same
```

`moonlet join` 은 폴더를 믿지 않는다. 파일마다 `system.ir` 과 맞대어 검사하고, 프로그램들을 합친 시스템 글을 출력한다. 이 파일들은 자동으로 만든 것이라 손으로 고치지 않는다. 형식은 임시다 ([SPEC 8](SPEC.md)).

### 프로그램 돌리기

`moonlet run` 은 이 컴퓨터에서 장치마다 프로세스를 하나씩 띄운다. 프로세스는 저마다 입력에서 자기 조각을 읽고, 자기 프로그램을 실행하고, TCP 로 다른 장치와 값을 주고받는다. 다른 프로세스를 지휘하는 프로세스는 없다. 프로그램에 통신이 있는 곳에서만 서로 기다린다.

```console
$ moonlet run parts --inputs examples/matmul-2-chips.inputs --results out --record recording
2 devices, one process each: 1708632 1708634
y : {tok:8, ffn:16} ^ → out/y.npy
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

- **입력과 결과는 NumPy 파일이다** (`.npy`, little-endian `f64`, C order). 입력 폴더에는 읽을 값마다 전체 값이 든 파일이 하나씩 있다. `y.device1.npy` 는 장치 1 이 돌려준 것이고, `y.npy` 는 모든 조각을 합친 것이다. 같아야 하는 사본은 비트까지 맞대어 본다.
- **잘못은 되도록 시작하기 전에 찾는다**: 서로 맞지 않는 파일, 없거나 크기가 다른 입력, backend 가 실행하지 못하는 명령. 도는 중에 한 장치가 실패하면 나머지는 그 장치를 밝힌 오류를 내고 멈추며, 남는 프로세스가 없다.
- **장치를 하나씩 따로 띄울 수도 있다.** `moonlet run` 이 부르는 것은 클러스터 관리 도구가 부를 명령과 같다: `moonlet run parts --device 1 --join 127.0.0.1:4000 …`. 장치 0 이 그 주소에서 기다린다. 모든 장치가 모일 때까지 기다릴 시간은 `--timeout <초>` 로 준다 (안 주면 30).

**장치 하나만 혼자.** `--record` 는 장치마다 받은 값을 저장한다. 그것이 있으면 다른 장치도 네트워크도 없이 한 장치만 다시 돌릴 수 있고, 결과는 비트까지 같다.

```console
$ moonlet run parts --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone
device 1: y → alone/y.device1.npy
$ cmp out/y.device1.npy alone/y.device1.npy && echo same
same
```

### 종류가 다른 장치 (임시)

파일 하나에 프로그램을 여럿 두고, 저마다 다른 장치 묶음에 맡길 수 있다. [`examples/prep-2-chips.ir`](examples/prep-2-chips.ir) 에서는 CPU 가 `x = raw · P` 를 계산하고 두 chip 이 그것을 쓴다.

```
program prep on cpu[0]
  …
  cpu:m1: matmul raw[tok, feat], P[feat, hidden] contract=feat → x : {tok:8, hidden:4} ^  after(cpu:ld1, cpu:ld2)

program train on chip[0..1]
  pcie:mv1: move x from=prep → x : {tok:8, hidden:4/chip}  after(prep/cpu:m1)
  …
```

```console
$ moonlet check examples/prep-2-chips.ir
examples/prep-2-chips.ir: 7 instructions, 0 violations, 0 notes
  program prep on cpu[0] sends x (by train/pcie:mv1)
  program train on chip[0..1] sends nothing
{"files": 1, "instrs": 7, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

`split`, `join`, `run`, [`build`](#실행-파일-만들기) 는 그대로 쓴다. 어느 종류든 장치마다 프로세스가 하나다. 이때 `run.plan` 에는 장치마다 종류도 적힌다: `device 2 cpu cpu:0 runs p1`. 프로그램의 입력은 그 이름의 폴더에 둔다: `inputs/prep/raw.npy`. 한 종류를 내장 CPU backend 가 아닌 것으로 실행하려면 그 종류를 맡을 프로그램을 준다.

```bash
moonlet run parts --inputs inputs --results out --device-program cpu=./my-device
```

그런 프로그램은 따로 만든 crate 다. `moonlet_runtime::Backend` 를 구현하고, `main` 은 `moonlet_device::interpret(&MyBackend)` 한 줄이다. 여기 있는 crate 는 고칠 것이 없다. 이 옵션으로 준 프로그램만 쓰고, 저절로 찾지는 않는다. **이 문법은 첫걸음이고 바뀔 수 있다.** 지금은 장치 하나에서 도는 프로그램에서만 값을 옮겨 올 수 있다. 거절하는 것은 [SPEC 1.4 와 3.7](SPEC.md) 에 적었다.

연결에는 **인증도 암호화도 없다.** 그래서 loopback 주소만 받는다. 자세한 것은 [SPEC 8.1](SPEC.md) 에 있다.

### 실행 파일 만들기

여기까지의 `moonlet run` 은 프로그램을 한 줄씩 해석한다. `moonlet build` 는 프로그램마다 Rust 소스를 만들어 컴파일한다. 소스는 사람이 읽으라고 낸 것이다. 코드 위에 그 IR 줄이 있고, 계산은 반복문으로 풀려 있다.

```console
$ moonlet build parts -o built
built: p0
$ sed -n '/chip:m1:/,/^    };/p' built/rust-source/src/p0.rs
    // chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} +chip  after(chip:ld1, chip:ld2)
    let y_p = {
        let (in0, in1) = (&x, &W);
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
    };
$ moonlet run parts --built built --inputs examples/matmul-2-chips.inputs --results out-built
2 devices, one process each: 1777274 1777276
y : {tok:8, ffn:16} ^ → out-built/y.npy
$ cmp out/y.npy out-built/y.npy && echo same
same
$ built/p0 --device 1 --replay recording --inputs examples/matmul-2-chips.inputs --results alone-built
device 1: y → alone-built/y.device1.npy
```

- **실행 파일 하나가 장치 하나다.** `moonlet run --device` 의 옵션을 폴더만 빼고 그대로 받는다. 장치 번호도 옵션이라, 프로그램이 같은 장치들은 실행 파일도 같이 쓴다. 실행 파일인 장치와 해석기인 장치를 한 실행에 섞을 수 있다.
- **결과는 해석기와 비트까지 같다.** 더하는 차례가 같기 때문이다.
- **`--device-program` 과 함께 쓰면** 그 종류의 장치는 거기 준 프로그램이고, 나머지는 실행 파일이다.
- **실행 파일은 제 시스템을 안다.** 다른 시스템이나 다른 장치의 것이면 오류를 내고 멈춘다.
- **만들 때 `cargo` 와 Moonlet 의 소스가 필요하다.** Moonlet 이 crates.io 에 없기 때문이다. 소스는 `moonlet` 을 빌드한 곳에서 찾고, 다른 곳이면 `--moonlet <폴더>` 로 준다. `CARGO_TARGET_DIR` 을 정해 두면 컴파일한 라이브러리가 남아 다음부터 빠르다.
- **해석기가 아는 명령만** 만들 수 있다. 나머지는 컴파일하기 전에 목록으로 알려 준다. 나중에 `--device-program` 으로 바꿀 종류까지 모두 만들기 때문에, 다른 backend 만 아는 명령이 있는 시스템은 만들 수 없다 ([더 보기](#명령-더하기)).

## 명령 더하기

읽기, 검증, `split`, `join`, 비용 세기, 실행은 명령에게 정해진 몇 가지만 묻는다. 그래서 새 명령을 더할 때 이 crate 들은 고치지 않는다. 따로 있는 crate 로 만든 예가 둘 있다. [`examples/sort-top-k`](examples/sort-top-k) 는 장치마다 혼자 계산하는 `sort` 와 `top_k` 를, [`examples/reduce-scatter`](examples/reduce-scatter) 는 [통신 명령](#통신-명령-더하기)을 더한다.

계산 명령에는 정의 한 줄이면 된다. 정의는 피연산자, 속성, 그리고 축이 나뉘면 어떻게 되는지를 말한다.

**1. 파일에 정의를 적는다.** `whole over` 는 정렬하는 축이 한 조각이어야 한다는 뜻이고, 나머지 축 `*` 는 나뉘어도 된다. 아래에서는 `hidden` 이 나뉘어 있어서 `all_gather` 가 먼저 온다 ([`sort-split-hidden.ir`](examples/sort-top-k/systems/sort-split-hidden.ir)).

```
op sort x{*, over} → {*, over} whole over

program
  chip:ld1: load x ← ext → x : {tok:5, hidden:8/chip}
  nvswitch:ag1: all_gather x group=chip axis=hidden order=[0 1 2 3] → x.g : {tok:5, hidden:8} ^  after(chip:ld1)
  chip:s1: sort x.g[tok, hidden] over=hidden → y : {tok:5, hidden:8} ^  after(nvswitch:ag1)
  return y
```

이 문법은 임시다 ([SPEC 1.5](SPEC.md)). 여기까지만 해도 `moonlet check` 로 검사할 수 있다. 정의가 없거나, 통째여야 하는 축이 나뉘어 있으면 줄 번호와 함께 알려 준다. 명령은 수도 가질 수 있다. 정수는 `n=number`, 소수는 `eps=decimal` 로 적는다: `clip x{*} low=decimal high=decimal → {*}`.

**2. 계산을 짜서** backend 에 이름으로 더한다 ([`src/lib.rs`](examples/sort-top-k/src/lib.rs), [`src/main.rs`](examples/sort-top-k/src/main.rs)).

```rust
pub const SORT: &str = "sort x{*, over} → {*, over} whole over";

/// The CPU backend, with `sort` and `top_k` added.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_fn(def(SORT), |c, x| c.fill_padding(vec![sort(&read(c, x)?, over(c)?)])).expect("a new name");
    …
    all
}
```

```rust
fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&sort_top_k::backend())
}
```

**3. 정의를 시험한다.** `moonlet_runtime::check_rules` 는 작은 무작위 입력의 축을 하나씩 나누어 조각마다 따로 계산하고, 나누지 않은 결과와 맞댄다. 덧댄 축도 시험한다: 결과의 덧댄 칸은 0 이어야 하고, `fill_padding` 이 그렇게 만든다. `keep over` 라고 잘못 적은 `sort` 는 여기서 잡힌다 ([`tests/values.rs`](examples/sort-top-k/tests/values.rs)). 틀린 정의를 알아챌 수 있는 도구는 이것뿐이다.

**4. 돌린다.**

```console
$ moonlet split examples/sort-top-k/systems/sort-split-hidden.ir -o sort-parts
sort-parts: p0.prog run.plan system.ir
$ cargo build -q --manifest-path examples/sort-top-k/Cargo.toml --target-dir sort-target
$ moonlet run sort-parts --inputs examples/sort-top-k/inputs --results sort-out --device-program chip=sort-target/debug/sort-top-k
4 devices, one process each: 1708632 1708634 1708636 1708638
y : {tok:5, hidden:8} ^ → sort-out/y.npy
$ python3 -c "
> import numpy as np
> x, y = np.load('examples/sort-top-k/inputs/x.npy'), np.load('sort-out/y.npy')
> print((y == np.sort(x)).all())"
True
```

명령을 모르는 backend 는 실행하기 전에, 없는 명령의 목록을 내고 거절한다.

- **실행 파일.** `moonlet build` 는 기본 명령만 안다. 다른 명령은 소스를 내는 함수를 `moonlet_codegen::Emitters` 에 더하고 `sources_with` 를 부르는 프로그램을 직접 짜면 된다. 예에 들어 있다.
- **`op` 줄로 적을 수 없는 규칙** (`lookup`, `pad` 같은 명령) 은 Rust 함수로 단다: `OpDef::with_code` 와 `moonlet::ops::register`. 이때는 파일을 읽는 프로그램마다 등록해야 하고, `moonlet` 명령으로는 읽을 수 없다.

#### 통신 명령 더하기

`reduce_scatter` 는 장치마다 합에서 자기 조각만 받는 명령이다.

```
nvswitch:rs1: reduce_scatter y.p group=chip axis=tok op=sum → y : {tok:12/chip, ffn:16}  after(chip:m1)
```

`op` 줄로는 적을 수 없으므로 Rust 타입 하나에 trait 셋을 구현한다 ([`src/lib.rs`](examples/reduce-scatter/src/lib.rs)). `Instruction` 은 결과가 어떠해야 하는지, `Collective` 는 누가 참여하는지, `Exchange` 는 장치들이 무엇을 주고받는지를 답한다.

```rust
impl Instruction for ReduceScatter {
    fn syntax(&self) -> &Syntax { &self.0 }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> { Kind::Collective(self) }

    /// The partial sum over the level is gone, and the axis is split over the same digits.
    fn transfer(&self, op: &Op, inputs: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let (level, axis) = (op.level()?, op.axis("axis").ok()?);
        let digits = partial(inputs[0], op);
        let mut s = t.reduced(State::of(inputs[0]), level)?;
        let Some(a) = s.axes.iter_mut().find(|a| a.name == *axis) else {
            t.bad(Rule::OP2, format!("the input has no axis {axis}"));
            return None;
        };
        a.split.extend(digits);
        Some(Expected::Exact(s))
    }
}

impl Collective for ReduceScatter {
    fn party<'a>(&self, op: &'a Op, inputs: &[&Type], _: &Type) -> Party<'a> {
        Party::Pieces(partial(inputs[0], op))
    }

    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        line.instr().op.level().into_iter().for_each(|l| line.inner_first(l, t));
    }
}

impl Exchange for ReduceScatter {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, String> {
        let (x, axis) = (inputs[0], m.axis(m.op.axis("axis")?)?);
        let mut shape = x.shape().to_vec();
        shape[axis] /= m.call.group.len();
        let mut pieces = vec![];
        if let Some((sum, others)) = net.gather(&m.call, x)?.split_first_mut() {
            for y in others {
                sum.data_mut().iter_mut().zip(y.data()).for_each(|(a, b)| *a += b);
            }
            for k in 0..m.call.group.len() {
                let mut cells: Vec<_> = shape.iter().map(|n| 0..*n).collect();
                cells[axis] = k * shape[axis]..(k + 1) * shape[axis];
                pieces.push(sum.block(&cells));
            }
        }
        Ok(vec![net.scatter(&m.call, &pieces, &shape)?])
    }
}

fn definition() -> ReduceScatter {
    ReduceScatter(Syntax::names("reduce_scatter", 1).attr("group", AttrKind::Level).attr("axis", AttrKind::Axis).attr("op", AttrKind::ReduceOp))
}
```

- **표에 넣는다.** `let mut known = Instructions::standard(); known.add(definition())?;`. 시스템을 읽는 함수에 이 표를 넘긴다: `System::parse_with(file, text, &known)`, `moonlet_split::split_with(text, &known)`. 표는 그냥 값이라 여러 스레드가 함께 쓸 수 있다. `moonlet::ops::register` 는 기본 표에 넣는다. 이름에 `_with` 가 없는 함수는 기본 표를 쓴다.
- **backend 에 더한다.** `all.add_exchange(known.find("reduce_scatter").unwrap(), definition())`. 여기서 `all` 은 `moonlet_cpu::kernels()` 다. `main` 함수는 `moonlet_device::interpret_with(&all, &known)` 이다.
- **통신**은 `Transport` 로 한다: `send`, `recv`, `gather`, `scatter`, `all_reduce`, `all_gather`. 통신 방법을 새로 만들 때 꼭 구현할 것은 앞의 둘과 `stop` 뿐이고, 나머지는 더 빠른 길이 있을 때 덮어쓴다.
- **`moonlet` 명령은 이런 파일을 읽지 못한다.** 그 명령을 모르기 때문이고, 오류가 줄 번호와 할 일을 알려 준다. 그래서 예의 시험은 시스템을 직접 나누고 장치를 직접 띄운다 ([`tests/values.rs`](examples/reduce-scatter/tests/values.rs)). 프로세스 넷의 값을 나누지 않은 곱과 맞대고, `all_reduce` 한 뒤 자른 값과도 맞댄다.

```console
$ cargo test -q --manifest-path examples/reduce-scatter/Cargo.toml
```

`load`, `send`, `move` 와 같은 종류는 더할 수 없다. 값이 들어오는 곳, 값이 다른 묶음이나 다른 프로그램으로 가는 길이라서 프로그램의 구조에 속한다.

### 프로그램 고치기: 값이 같은지, 시간이 어디로 가는지

사람이나 프로그램이 시스템 IR 을 고쳐 빠르게 만들 때 쓸 명령이 둘 있다. 둘 다 시스템 파일을 받으므로 미리 나눌 필요가 없다.

**`moonlet compare`** 는 기준 파일과 고친 파일을 같은 입력으로 돌려 결과를 맞댄다. 여기서는 `hidden` 대신 `ffn` 을 나눴다.

```console
$ moonlet compare examples/matmul-2-chips.ir examples/matmul-2-chips-ffn.ir --random 1
seed 1: same
  largest difference 2.220446049250313e-16 at y[tok 7, ffn 5]: reference -1.8010417515160855, changed -1.8010417515160853; allowed 1.8845053754115683e-10
{"result": "same", "why": null, "value": "y", "largest_difference": 2.220446049250313e-16, "at": {"seed": 1, "cell": {"tok": 7, "ffn": 5}, "reference": -1.8010417515160855, "changed": -1.8010417515160853}, "allowed": 1.8845053754115683e-10, "same_bits": false, "hidden_cells": 0, "first_different": null, "notes": [], "tolerance": 1e-10, "seeds": [1]}
```

결과가 같을 때만 종료 코드가 0 이다. 기준 결과에서 가장 큰 칸의 10⁻¹⁰ 까지는 달라도 된다. 반올림에는 넉넉한 폭이다 (`--tolerance` 로 다른 비율을 준다). [`examples/two-products-wrong.ir`](examples/two-products-wrong.ir) 은 타입이 같은 두 값 가운데 틀린 쪽을 곱한다. 타입은 모두 맞아서 `check` 는 잡지 못한다.

```console
$ moonlet check examples/two-products-wrong.ir | tail -1
{"files": 1, "instrs": 9, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 1, "rules": {"RT1": 1}}}
$ moonlet compare examples/two-products.ir examples/two-products-wrong.ir --random 1
seed 1: different
  largest difference 3.5984578321582275 at y[tok 7, c 3]: reference 2.371087853219664, changed -1.2273699789385633; allowed 2.371087853219664e-10
first value of the same name that differs: y, made by chip:m3 in the reference and chip:m3 in the changed file
  largest difference 3.5984578321582275 at y[tok 7, c 3]; allowed 2.371087853219664e-10
  compared by name: 8 values besides the result; the same name is taken to mean the same value
{"result": "different", "why": null, "value": "y", "largest_difference": 3.5984578321582275, "at": {"seed": 1, "cell": {"tok": 7, "c": 3}, "reference": 2.371087853219664, "changed": -1.2273699789385633}, "allowed": 2.371087853219664e-10, "same_bits": false, "hidden_cells": 0, "first_different": {"value": "y", "reference_by": "chip:m3", "changed_by": "chip:m3", "cell": {"tok": 7, "c": 3}, "reference": 2.371087853219664, "changed": -1.2273699789385633}, "notes": [], "tolerance": 1e-10, "seeds": [1]}
```

- **seed 는 여럿 주는 것이 좋다**: `--random 1,2,3`. 직접 만든 입력은 `--inputs <폴더>` 로 준다. `lookup` 의 `ids` 가 되는 입력에는 줄 번호를 준다.
- **같아 보여도 증명하는 것이 없으면 성공이 아니다.** 결과가 모두 0 이거나 모두 같은 수일 때, 양쪽에 NaN 이 있을 때, 두 파일의 입력 · 축 · 크기가 달라 돌리지 못했을 때다. 답은 `nothing proven` 이나 `not compared` 이고, 까닭을 함께 적고, 종료 코드는 1 이다.
- **시험이지 증명이 아니다.** 그 입력에 대해서만 말해 준다.

**`moonlet time`** 은 시스템을 10 번 돌려 장치마다 명령마다 걸린 시간을 알려 준다. 마지막 줄은 같은 수와 더 자세한 수를 담은 JSON 인데 여기서는 뺐다.

```console
$ moonlet time examples/matmul-2-chips.ir --random 1 | sed '$d'
These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.
2 devices, 10 runs after one to warm up; all times in µs; middle half: the runs without the fastest and the slowest quarter

device  instruction                            median  middle half  waiting   own  waits for
0       chip:ld1      load (read file)           16.5    15.3–18.2           16.5
0       chip:ld2      load (read file)            7.6      6.9–7.8            7.6
0       chip:m1       matmul (compute)            1.6      1.3–1.8            1.6
0       nvswitch:ar1  all_reduce (collective)    30.3    23.1–50.1      4.3  22.8  device 1
1       chip:ld1      load (read file)           15.7    14.3–17.6           15.7
1       chip:ld2      load (read file)            7.5      7.5–7.7            7.5
1       chip:m1       matmul (compute)            1.7      1.3–1.9            1.7
1       nvswitch:ar1  all_reduce (collective)    30.2    27.3–35.5      0.0  30.2

device   all  files  compute  waiting  moving  rest   memory  values
0       60.1   24.1      1.6      4.3    22.8   7.4  4.2 MiB  2.0 KiB at nvswitch:ar1
1       56.1   23.2      1.7      0.0    30.2   1.0  4.3 MiB  2.0 KiB at nvswitch:ar1
memory: the most that the process had, with the program itself; values: the most that the values of the program need at once

longest without waiting and files: nvswitch:ar1 on device 1, 30.2 µs
a whole run: 70.6 µs (57.6–85.4)
  without clocks at the lines: 82.7 µs (69.6–89.3); reading the clocks takes at most 0.1 µs per device
not in it: 3214.1 µs to start the processes, to check the programs, and to connect
```

`own` 은 기다린 시간을 뺀 것, 곧 계산하거나 데이터를 옮긴 시간이다. pipeline 에서는 `waits for` 를 따라가면 다른 장치를 붙잡고 있는 장치가 나온다.

**이 시간은 컴퓨터 한 대의 CPU 와 loopback 통신의 것이다.** 실제 장비에서는 비율이 다르므로, 거기서 어느 배치가 나은지는 알려 주지 않는다. 허용 오차, 기다림, JSON 의 뜻은 [SPEC 8.3, 8.4](SPEC.md) 에 있다.

## Python 으로 모델 쓰기

[`crates/frontend/python`](crates/frontend/python/README.md) 의 패키지는 Python 함수로 쓴 모델을 읽어, `moonlet logical` 이 검사하는 logical 글을 만든다. 안내는 영어다.

## 라이브러리 쓰기

```toml
[dependencies]
moonlet = { path = "<이 폴더>/crates/moonlet" }
```

다음은 [`crates/moonlet/examples/inspect.rs`](crates/moonlet/examples/inspect.rs) 다.

```rust
//! Reads a system IR file, checks it, and prints what each binary does.
//!
//! ```text
//! cargo run -p moonlet --example inspect -- examples/matmul-2-chips.ir
//! ```

use moonlet::System;
use moonlet::verify::verify_system;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: inspect <system file>")?;
    let text = std::fs::read_to_string(&path)?;

    let system = System::parse(&path, &text)?;
    assert_eq!(System::parse(&path, &system.to_string())?, system); // what is printed reads back as the same

    for placed in &system.program.instrs {
        let made = &placed.instr.out;
        println!("{}: {} makes {} : {}", placed.binary, placed.instr.op.mnemonic(), made.name, made.ty);
    }
    let report = verify_system(&system)?;
    for v in &report.violations {
        println!("violation {v}");
    }
    println!("returns {}, {} violations", system.returns, report.violations.len());
    Ok(())
}
```

```console
$ cargo run -q -p moonlet --example inspect -- examples/matmul-2-chips.ir
chip: load makes x : {tok:8, hidden:4/chip}
chip: load makes W : {hidden:4/chip, ffn:16}
chip: matmul makes y.p : {tok:8, ffn:16} +chip
nvswitch: all_reduce makes y : {tok:8, ffn:16} ^
returns y, 0 violations
```

IR 을 만들어 내려면 타입을 채워 출력한다. `System::new` 가 명령을 정식 차례로 놓는다. `verify::transfer` 는 입력의 꼴에서 명령의 출력 상태를 낸다. 전체 API 는 `cargo doc --open` 으로 본다.

## Crate 들

```
crates/
  moonlet/    IR: 타입, 읽기, 쓰기, 토폴로지, 검증기
  frontend/   모델을 쓰고 읽기
    logical/  logical 파일을 읽고 검사하고 풀어 낸다
    python/   logical 파일을 쓰는 Python 패키지
  compiler/   장치의 프로그램 만들기
    compile/  모델, 토폴로지, 배치 → 시스템
    split/    시스템 → 장치마다 프로그램 하나
    cost/     명령마다의 사실, 어림한 시간
  runtime/    장치 하나의 프로세스
    runtime/  장치 프로그램 하나를 돌린다. 인터페이스 Backend 와 Transport
    device/   프로그램을 둘러싼 것: 옵션, 만남, 결과
    tcp/      transport 하나: 컴퓨터 한 대 안의 TCP
  backend/    장치 한 종류에서 계산하기
    cpu/      backend 하나: 계산 명령 모두, 단순한 반복문으로
    codegen/  장치 프로그램 → Rust 소스와 실행 파일
  tools/      명령 줄 도구
```

`crates/backend/cpu` 의 패키지 이름은 `moonlet-cpu` 이고 나머지도 같다. `crates/tools` 는 `moonlet-tools` 다. 이들을 둘러싼 폴더는 crate 가 아니라, 무엇이 함께 있는지만 말한다.

`moonlet` 와 `moonlet-logical` 은 서로도, 다른 crate 도 모른다. 둘을 잇는 것은 `moonlet-compile` 이다. `moonlet-split` 은 `moonlet` 만, `moonlet-runtime` 은 그 둘을 쓴다. `moonlet-cpu` 와 `moonlet-tcp` 는 `moonlet-runtime` 의 인터페이스를 구현하므로 다른 backend 나 transport 로 바꿀 수 있다. 만들어진 소스는 `moonlet-device` 에만 의존하고, 다른 종류의 장치를 맡는 프로그램도 이것을 쓴다. `moonlet-tools` 에는 아무것도 의존하지 않아야 한다.

crate 를 더하는 법:

1. `crates/<묶음>/<이름>/` 을 만들고 패키지 이름을 `moonlet-<이름>` 으로 한다. 네 묶음 안의 것은 모두 workspace 에 든다.
2. 그 `Cargo.toml` 에서 공통 칸을 물려받고 (`version.workspace = true`, `edition`, `rust-version`, `license`, `publish` 도 같게), `moonlet.workspace = true` 로 core 에 의존한다.
3. `LICENSE` 를 복사해 넣는다. 그래야 포장한 crate 에 들어간다.

장치 종류를 더하려면 `moonlet_runtime::Backend` 를 구현한 crate 를 만들어 `--device-program` 으로 준다 ([위](#종류가-다른-장치-임시)). 통신 방법을 더하려면 `moonlet_runtime::Transport` 를 구현한다. 명령 줄 도구는 늘 `moonlet-tcp` 를 쓰고, 고르는 옵션은 아직 없다. 명령을 더하는 데는 여기에 crate 가 필요 없다 ([위](#명령-더하기)).

앞으로 있을 수 있는 crate 는 다른 backend 와 transport, MLIR 다리다. 지금은 하나도 없다.

## 상태와 한계

초기 버전이다.

- **형식은 바뀔 수 있다.** 특히 한 level 을 여러 자릿수로 쓰는 줄 `split chip = chip⟨4⟩ × chip⟨2⟩` 은 임시 제안이고 ([SPEC 1.3](SPEC.md)), 한 파일에 프로그램을 여럿 두는 것 ([SPEC 1.4](SPEC.md)) 과 `op` 줄 ([SPEC 1.5](SPEC.md)) 은 임시 첫걸음이며, 정해지지 않은 물음이 12 개 있다 ([SPEC 6](SPEC.md)).
- **실행은 첫걸음이다.** `moonlet run` 과 `moonlet build` 는 컴퓨터 한 대의 CPU 에서 돈다. 둘 다 계산 명령을 모두 알고 ([무엇을 계산하는지](SPEC.md#33-compute-instructions-input-state--output-state)), 통신은 `all_reduce`, `all_gather`, `send`, `move` 를 안다. 범위 조건이 있는 `rename` 은 모른다. 지금까지 돌려 본 것은 곱, pipeline, 정규화 같은 작은 프로그램을 장치 18 개까지 쓴 것뿐이고, transformer 는 돌려 보지 않았다.
- **빠르게 만들지 않았다.** 계산은 단순한 반복문이고, 묶음 통신은 장치 하나를 거치며, 일을 겹쳐 하지 않는다. 장치 둘이 1024 × 1024 행렬을 곱하는 데 다섯 번씩 돌려 해석기 547–571 ms, 실행 파일 145–164 ms 였다. 프로세스 띄우기와 파일 읽기까지 넣고, 다른 일로 바쁜 컴퓨터에서 잰 어림이다.
- **실제 하드웨어용 backend 가 없고**, 실행 파일도 CPU 용이다. IR 에 원소의 종류가 없어서 원소는 늘 `f64` 다.
- **끝나지 않고 멈춰 있는 장치는 알아채지 못한다.** 나머지는 긴 계산을 기다리듯 그 장치를 기다린다.
- **이 IR 을 만들어 내는 프로그램은 들어 있지 않다.** 지금은 손으로 쓰거나 직접 짠 코드로 만든다.
- **검증기는 글이 서로 맞는지를 볼 뿐 의도는 모른다.** `add` 를 쓰려다 `mul` 을 쓴 것은 꼴이 같아서 알아채지 못한다 ([SPEC 4](SPEC.md)). 맞는 판이 있고 backend 가 둘 다 돌릴 수 있으면 `moonlet compare` 가 알아챈다.
- **잰 시간은 CPU 하나의 것이다.** chip 대신 프로세스, 연결 대신 loopback 이다. 실행 파일과 다른 장치 프로그램의 시간은 아직 재지 않는다.
- **예상 시간은 잰 시간과 맞댄 적이 없다.** `moonlet-cost` 는 이름 있는 프로그램이 든 파일을 읽지 않는다.
- 명령은 transformer 추론에 필요했던 것만 있다: 핵심 명령 18 가지와 프로그램 사이의 `move`. 명령은 통신 명령까지 [더할 수 있지만](#명령-더하기), `moonlet` 명령은 `op` 줄로 정의할 수 있는 것만 읽는다. 캐시 갱신, 여러 값 돌려주기, mixture-of-experts 의 갈래 고르기는 없다.

## 라이선스

Copyright The Moonlet Authors. Apache License 2.0 을 따른다. [LICENSE](LICENSE) 를 본다.
