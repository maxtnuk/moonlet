# 늘리기

명령, 장치 종류, 통신 방법, 컴파일러 pass, crate 를 더하는 법과 라이브러리로 쓰는 법이다. 여기 있는 crate 는 고치지 않아도 된다. 다만 더한 것을 `moonlet` 명령이 다 쓰지는 못한다. 그런 곳은 저마다 적었다.

## 명령 더하기

읽기, 검증, `split`, `join`, 비용 세기, 실행은 명령에게 정해진 몇 가지만 묻는다. 그래서 새 명령을 더할 때 이것들은 고치지 않는다. 따로 있는 crate 로 만든 예가 둘 있다. [`sort-top-k`](../../examples/sort-top-k) 는 장치마다 혼자 계산하는 `sort` 와 `top_k` 를, [`reduce-scatter`](../../examples/reduce-scatter) 는 [통신 명령](#통신-명령-더하기)을 더한다.

계산 명령에는 정의 한 줄이면 된다. 정의는 피연산자, 속성, 그리고 축이 나뉘면 어떻게 되는지를 말한다.

**1. 파일에 정의를 적는다.** `whole over` 는 정렬하는 축이 한 조각이어야 한다는 뜻이고, 나머지 축 `*` 는 나뉘어도 된다. 아래에서는 `hidden` 이 나뉘어 있어서 `all_gather` 가 먼저 온다 ([`sort-split-hidden.system.moonlet`](../../examples/sort-top-k/systems/sort-split-hidden.system.moonlet)).

```
op sort x{*, over} → {*, over} whole over

program
  chip:ld1: load x ← ext → x : {tok:5, hidden:8/chip} f64
  nvswitch:ag1: all_gather x group=chip axis=hidden order=[0 1 2 3] → x.g : {tok:5, hidden:8} f64 ^  after(chip:ld1)
  chip:s1: sort x.g[tok, hidden] over=hidden → y : {tok:5, hidden:8} f64 ^  after(nvswitch:ag1)
  return y
```

이 문법은 임시다 ([SPEC 1.5](../../SPEC.md#15-instructions-that-a-file-defines-provisional)). 여기까지만 해도 `moonlet check` 로 검사할 수 있다. 정의가 없거나, 통째여야 하는 축이 나뉘어 있으면 줄 번호와 함께 알려 준다. 명령은 수도 가질 수 있다. 정수는 `n=number`, 소수는 `eps=decimal` 로 적는다: `clip x{*} low=decimal high=decimal → {*}`. 결과마다 [원소 타입](../../SPEC.md#38-element-types) 을 적을 수 있고 (`less a{*}, b{*} → {*} i32`), 적지 않으면 피연산자의 것과 같다.

**2. 계산을 짜서** backend 에 이름으로 더한다 ([`src/lib.rs`](../../examples/sort-top-k/src/lib.rs), [`src/main.rs`](../../examples/sort-top-k/src/main.rs)).

```rust
pub const SORT: &str = "sort x{*, over} → {*, over} whole over";

/// The CPU backend, with `sort` and `top_k` added.
pub fn backend() -> Kernels {
    let mut all = moonlet_cpu::kernels();
    all.add_fn(def(SORT), |c, x| c.fill_padding(vec![sort(&*c.read(0, x)?, over(c.op)?)])).expect("a new name");
    …
    all
}
```

```rust
fn main() -> std::process::ExitCode {
    moonlet_device::interpret(&sort_top_k::backend())
}
```

`Compute` 는 이 장치가 그 줄에서 할 일을 말해 준다. `c.read(0, x)` 는 첫 피연산자에서 이 장치가 읽는 칸을 주고, `c.fill_padding` 은 덧댄 칸에 0 을 쓴다. `moonlet_runtime::AxisLines` 는 앞뒤에 어떤 축이 있든 한 축을 따라 놓인 칸을 찾는다. `def` 와 `over` 는 줄과 그 속성을 읽는 예제의 짧은 함수다.

위의 것은 파일의 일부다. 그대로 빌드되는 것이 필요하면 폴더 [`examples/sort-top-k`](../../examples/sort-top-k) 를 복사한다. 필요한 crate 는 [`Cargo.toml`](../../examples/sort-top-k/Cargo.toml) 에 있고, 다른 곳에 두면 경로만 다르다.

**3. 정의를 시험한다.** `moonlet_runtime::check_rules` 는 작은 무작위 입력의 축을 하나씩 나누어 조각마다 따로 계산하고, 나누지 않은 결과와 맞댄다. 덧댄 축도 시험한다: 결과의 덧댄 칸은 0 이어야 하고, `fill_padding` 이 그렇게 만든다. `keep over` 라고 잘못 적은 `sort` 는 여기서 잡힌다 ([`tests/values.rs`](../../examples/sort-top-k/tests/values.rs)). 틀린 정의를 알아챌 수 있는 도구는 이것뿐이다.

**4. 돌린다.**

```console
$ moonlet split examples/sort-top-k/systems/sort-split-hidden.system.moonlet -o sort-parts
sort-parts: p0.prog run.plan system.moonlet
$ cargo build -q --manifest-path examples/sort-top-k/Cargo.toml --target-dir sort-target
$ moonlet run sort-parts --inputs examples/sort-top-k/inputs --results sort-out --device-program chip=sort-target/debug/sort-top-k
4 devices, one process each: 1708632 1708634 1708636 1708638
y : {tok:5, hidden:8} f64 ^ → sort-out/y.npy
$ python3 -c "
> import numpy as np
> x, y = np.load('examples/sort-top-k/inputs/x.npy'), np.load('sort-out/y.npy')
> print((y == np.sort(x)).all())"
True
```

명령을 모르는 backend 는 실행하기 전에, 없는 명령의 목록을 내고 거절한다.

- **실행 파일.** `moonlet build` 는 기본 명령만 안다. 다른 명령은 소스를 내는 함수를 `moonlet_codegen::Emitters` 에 더하고 `sources_with` 를 부르는 프로그램을 직접 짜면 된다. 예에 들어 있다.
- **`op` 줄로 적을 수 없는 규칙** (`lookup`, `pad` 같은 명령) 은 Rust 함수로 단다: `OpDef::with_code` 와 `moonlet::ops::register`. 이때는 파일을 읽는 프로그램마다 등록해야 하고, `moonlet` 명령으로는 읽을 수 없다.
- **숫자에 일어나는 일**: 답하지 않으면 계산하는 명령으로 본다. `OpDef::with` 에 `ForTools` 를 주어 도구에 더 알릴 수 있다. `exact` 는 `sort` 처럼 아무 수도 반올림되지 않는다는 뜻이고, 그러면 `moonlet compare` 가 쓸데없이 넓은 차이를 허용하지 않는다. `cells_of: Some(0)` 은 결과의 칸이 첫 피연산자의 칸이라는 뜻이다. Rust 타입으로 만든 명령은 `Instruction::for_tools` 로 답한다. 검증기는 이것을 읽지 않는다.

[모델](../../crates/frontend/logical/README.md#operations-of-your-own)에도 같은 줄을 적고 `sort(x, over=…)` 로 부를 수 있다. `moonlet compile` 은 정의대로 배치하고 그 줄을 시스템 파일에 적는다 ([`strongest.logical.moonlet`](../../examples/sort-top-k/models/strongest.logical.moonlet)). Python 에서는 [함수 위에](../../crates/frontend/python/README.md#operations-of-your-own) 정의를 적는다: `@op("x{*, over} -> {*, over} whole over")`.

### 축을 어떻게 다루는지만 적는다

정의는 무엇을 계산하는지 말하지 않는다. 그래서 여기의 무엇도 계산할 줄 모르는 명령도 검증기는 검사할 수 있다. 다음은 그림 `x` 와 필터 `f` 의 합성곱이다 ([`conv-2-chips.system.moonlet`](../../examples/conv-2-chips.system.moonlet)):

```
op conv x{*, in, h, w}, f{in, out, a, b} → {*, out, oh, ow} keep out, sum in, whole h, whole w, whole a, whole b, oh ≤ h, ow ≤ w
```

```console
$ moonlet check examples/conv-2-chips.system.moonlet
examples/conv-2-chips.system.moonlet: 4 instructions, 0 violations, 0 notes
{"files": 1, "instrs": 4, "parse_errors": 0, "differ": 0, "violations": {"n": 0, "rules": {}}, "notes": {"n": 0, "rules": {}}}
```

| 나눈 축 | 되는가 |
|---|---|
| 그림 (`*`) 이나 필터 `out` | 된다. 결과도 똑같이 나뉜다 |
| 채널 `in` | 된다. 결과는 부분합이라, 이 파일처럼 `all_reduce` 가 뒤따른다 |
| 줄 `h` | 안 된다: `conv: axis row must exist and be neither split nor padded` |

피연산자가 부분합이어도 되는 것은 정의에 `linear` 가 있을 때뿐이다. 위의 줄 끝에 `linear x, linear f` 를 적으면 둘 가운데 하나는 부분합이어도 된다: 합 `x` 의 부분을 넣으면 합성곱은 결과의 부분을 낸다. 덧셈은 둘 다 부분합이어야 하므로 `linear (a, b)` 라고 적는다. 이것도 `check_rules` 가 시험한다.

`matmul`, `softmax` 같은 [표준 명령](../../SPEC.md#33-compute-instructions-input-state--output-state) 도 같은 식으로 적혀 있고, 같은 규칙 OP1 과 OP2 로 검사한다. 정의가 말하지 못하는 것:

- **이웃 칸.** 줄을 나누어 가진 장치는 옆 장치의 줄 몇 개가 필요하다. 그런 규칙은 없어서 `h` 는 통째다.
- **정확한 크기.** `oh ≤ h` 는 결과가 더 크지 않다는 것만 말한다. 8 줄에 크기 3 의 필터면 6 인데, 7 도 받아들인다.
- **축의 차례.** 정의에 어떤 차례로 적었든 결과의 축은 `x` 의 것, 그다음 `f` 에만 있는 것이다. 새 축은 옛 축의 자리에 온다.
- **맞는 말인지.** 규칙은 적은 사람의 주장이다. 구현이 있으면 `check_rules` 로 시험한다 (위의 3).

## 원소 타입 더하기

파서, 검증기, `split`, `join` 은 `bf16` 같은 원소 타입을 몇 가지 물음의 답으로만 안다 ([SPEC 3.8](../../SPEC.md#38-element-types)). 그래서 새 형식은 trait `DType` 을 구현한 타입 하나면 된다 ([`element_type.rs`](../../crates/moonlet/examples/element_type.rs)).

```rust
/// 4-bit numbers. 8 neighbours share a scale of one byte.
struct Grouped4;

impl DType for Grouped4 {
    fn name(&self) -> &str {
        "grouped4"
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells / 2 + cells / 8
    }

    fn block(&self) -> usize {
        8
    }

    fn adds(&self) -> bool {
        false
    }

    fn precision(&self) -> Precision {
        Precision::Digits(3)
    }
}
```

`moonlet::dtype::register(Grouped4)` 를 부르면 `W : {hidden:4096, ffn:16384/chip} grouped4(hidden)` 을 읽을 수 있고, 묶음을 자르는 나누기와 이 형식의 부분합은 어김이 된다. `register` 는 프로그램 전체에 더하고, `Instructions::dtypes_mut` 는 표 하나에만 더한다 (이름이 `_with` 로 끝나는 함수에 준다).

이 형식으로 계산하려면 칸이 어떻게 바이트가 되고 돌아오는지도 장치 프로그램이 알아야 한다. trait `moonlet_runtime::Codec` 이다. `encode` 가 반올림까지 하고 `decode` 가 되돌린다. `along` 은 묶음이 늘어선 축의 자리다. `Kernels::add_codec(Grouped4, Grouped4)` 로 backend 에 더한다. 다른 것은 바뀌지 않는다: backend 는 `f64` 로 계산하고, 반올림은 실행기가 한다. 온전한 예는 [`nvfp4`](../../examples/nvfp4) 다: 칸마다 4 비트, 16 칸마다 배율 하나, 값 전체에 배율 하나. `decode` 한 것은 다시 `encode` 해도 같아야 한다. 값이 여러 번 저장될 수 있기 때문이다. 0 이 없는 형식도 되지만, 덧댄 값에는 쓸 수 없다: 돌리기를 시작하기 전에 거절한다.

`moonlet` 명령과 `moonlet build` 의 실행 파일은 기본 형식만 안다.

## 메모리의 종류 더하기

`memory scratch of core  scratchpad size=512KiB  from dram` 같은 줄은 메모리의 종류를 부른다 ([SPEC 1.2](../../SPEC.md#12-the-system-file)). 검증기는 그 종류에게 누가 메모리를 채우는지, 줄에 어떤 열쇠를 적을 수 있는지, 조각 하나가 몇 바이트를 차지하는지 묻는다. 새 종류는 trait `moonlet::memory::MemoryKind` 를 가진 타입 하나이고, 원소 타입처럼 `moonlet::memory::register` 나 `Instructions::memories_mut` 로 더한다. 온전한 예는 `moonlet::memory` 의 문서에 있다: 줄마다 메모리의 새 줄에서 시작하는 종류다.

## 통신 명령 더하기

`reduce_scatter` 는 장치마다 합에서 자기 조각만 받는 명령이다.

```
nvswitch:rs1: reduce_scatter y.p group=chip axis=tok op=sum → y : {tok:12/chip, ffn:16} f64  after(chip:m1)
```

`op` 줄로는 적을 수 없으므로 Rust 타입 하나에 trait 셋을 구현한다 ([`src/lib.rs`](../../examples/reduce-scatter/src/lib.rs)). `Instruction` 은 결과가 어떠해야 하는지, `Collective` 는 누가 참여하는지, `Exchange` 는 장치들이 무엇을 주고받는지를 답한다.

```rust
impl Instruction for ReduceScatter {
    fn syntax(&self) -> &Syntax {
        &self.0
    }

    fn kind<'a>(&'a self, _: &'a Op) -> Kind<'a> {
        Kind::Collective(self)
    }

    /// The partial sum over the level is gone, and the axis is split over the same digits.
    fn transfer(&self, op: &Op, inputs: &[&Type], t: &mut Transfer) -> Option<Expected> {
        let (level, axis) = (op.level()?, op.axis("axis").ok()?);
        let x = State::of(inputs[0]);
        let digits = x.partial_over(level);
        let mut s = t.reduced(x, level)?;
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
        Party::Pieces(op.level().map_or(vec![], |l| State::of(inputs[0]).partial_over(l)))
    }

    fn check_topology(&self, line: &Line, t: &mut Transfer) {
        line.instr().op.level().into_iter().for_each(|l| line.inner_first(l, t));
    }
}

impl Exchange for ReduceScatter {
    fn run(&self, m: &Meeting, inputs: &[&Tensor], net: &mut dyn Transport) -> Result<Vec<Tensor>, Reason> {
        let (x, axis) = (inputs[0], m.axis(m.op.axis("axis")?)?);
        let mut shape = x.shape().to_vec();
        shape[axis] /= m.call.group.len();
        let mut pieces = vec![];
        if let Some((sum, others)) = net.gather(&m.call, x)?.split_first_mut() {
            for y in others {
                sum.data_mut().iter_mut().zip(y.data()).for_each(|(a, b)| *a += b);
            }
            let sum = m.call.format.round(sum.clone())?;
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
- **에러**는 아무 타입이나 된다: `?` 가 모두에 되고, `Err("…".into())` 처럼 글도 된다. 실행은 그 글을 내며 멈추고, 다른 장치도 그 글을 받는다.
- **통신**은 `Transport` 로 한다: `send`, `recv`, `send_all`, `gather`, `scatter`, `all_reduce`, `all_reduce_in`, `all_gather`. 통신 방법을 새로 만들 때 꼭 구현할 것은 앞의 둘과 `stop` 뿐이고, 나머지는 더 빠른 길이 있을 때 덮어쓴다. 더하는 차례를 약속하지 않는 라이브러리는 `all_reduce` 에 넣는다. 그것은 `order=any` 일 때 쓰이고, `all_reduce_in` 은 글에 적힌 차례를 지킨다. 보내는 수는 그 원소 타입에 있는 수여야 하므로, 합은 먼저 `m.call.format.round(sum)` 으로 반올림한다.
- **`moonlet` 명령은 이런 파일을 읽지 못한다.** 그 명령을 모르기 때문이고, 오류가 줄 번호와 할 일을 알려 준다. 같은 일을 Rust 에서 표를 넘겨 한다.

| 명령 | Rust 에서 |
|---|---|
| `check` | `System::parse_with` 다음에 `moonlet::verify::verify_system` |
| `split` | `moonlet_split::split_with` 다음에 `moonlet_device::write_folder` |
| `run` | `Parts::run_all`, 또는 장치 프로그램 자신 |
| `build` | `moonlet_codegen::sources_from` 다음에 `moonlet_codegen::build` |

글에서 결과까지는 이렇다 ([`from-text.rs`](../../examples/reduce-scatter/examples/from-text.rs)).

```rust
    let files = moonlet_split::split_with(TEXT, &known)?;
    write_folder(parts, &files)?;
    …
    let folders = Folders { inputs, results: folder.join("results"), record: None, limit: Duration::from_secs(30) };
    let mut results = Parts::read_with(parts, &files, &known)?.run_all(parts, &folders, &backend())?;
```

```console
$ cargo run -q --manifest-path examples/reduce-scatter/Cargo.toml --example from-text -- scattered
y has the shape [12, 16]
$ cargo build -q --manifest-path examples/reduce-scatter/Cargo.toml --target-dir sort-target
$ sort-target/debug/reduce-scatter run scattered/parts --inputs scattered/inputs --results scattered-again
4 devices, one process each: 1708640 1708642 1708644 1708646
y : {tok:12/chip, ffn:16} f64 → scattered-again/y.npy
$ cmp scattered/results/y.npy scattered-again/y.npy
```

`run_all` 은 같은 프로그램을 장치마다 하나씩 다시 띄운다. 그래서 그 `main` 함수는 첫 인수가 `run` 이면 `interpret_with` 를 불러야 한다. 이 일만 하는 장치 프로그램은 스스로 모든 장치를 돌릴 수도 있다: `--device` 를 빼면 `moonlet run` 의 인수를 받고 같은 것을 출력한다.

시험에서는 "같은 프로그램" 이 시험 자신이 된다. 거기서는 `run_all_with` 와 `Start::Program(env!("CARGO_BIN_EXE_…").into())` 을 쓴다. 예의 시험이 그렇게 하고 ([`tests/values.rs`](../../examples/reduce-scatter/tests/values.rs)), 프로세스 넷의 값을 나누지 않은 곱과 맞대고, `all_reduce` 한 뒤 자른 값과도 맞댄다.

`load`, `send`, `move`, `loop` 와 같은 종류는 더할 수 없다. 값이 들어오는 곳, 값이 다른 묶음이나 다른 프로그램으로 가는 길, 되풀이하는 줄이라서 프로그램의 구조에 속한다.

## Backend 더하기

*backend* 는 장치 한 종류에서 계산하는 것이다. [`moonlet_runtime::Backend`](../../crates/runtime/runtime/src/compute/backend.rs) 를 구현한 crate 로 만든다: 이름, 어떤 명령을 실행할 수 있는지, 그리고 실행. `main` 은 `moonlet_device::interpret(&MyBackend)` 한 줄이다.

어느 backend 든 결과의 덧댄 칸을 0 으로 두어야 한다. 뒤의 명령이 그렇다고 믿기 때문이다 ([SPEC 3.3](../../SPEC.md#33-compute-instructions-input-state--output-state)). 돌릴 때는 검사하지 않고, `check_rules` 가 작은 값으로 검사한다.

그 프로그램을 `moonlet run` 에 `--device-program <종류>=<파일>` 로 준다 ([돌리기](running.md#종류가-다른-장치)). CPU backend 에 명령 몇 개만 더하려면 [위](#명령-더하기) 처럼 `moonlet_cpu::kernels()` 에서 시작한다.

### Backend 가 제 메모리를 가질 때

`Backend` 는 입력을 호스트의 메모리에서 받고 결과도 거기에 돌려준다. GPU 처럼 값을 장치의 메모리에 두려면 [`moonlet_runtime::Device`](../../crates/runtime/runtime/src/store/device.rs) 를 대신 구현한다. 그 `open` 이 한 번 돌리는 동안의 메모리인 `Store` 를 준다:

| 함수 | 하는 일 |
|---|---|
| `make`, `free` | 값을 둘 자리를 정해진 메모리에서 찾는다. 값이 이제 필요 없다 |
| `write`, `read` | 호스트에서 베껴 온다. 호스트로 베낀다 |
| `run` | 명령 하나를 실행한다. 어디서 읽어 어디에 쓸지는 받는다 |
| `copy` | 장치 안에서, 메모리 사이에서도 베낀다. 없으면 호스트를 거친다 |
| `strided` | 이웃하지 않은 칸도 `run` 이 쓸 수 있는지. 없으면 실행기가 먼저 모아 베낀다 |
| `add` | 한 자리를 다른 자리에 더하고 반올림한다. [반복](running.md#조각을-도는-반복) 의 합에 쓴다. 없으면 호스트를 거친다 |
| `over` | 결과가 자리를 물려받아도 되는 피연산자들. 없으면 결과마다 새 자리를 잡는다 |

무엇을 어디에 둘지는 실행기가 정한다. 자리는 [`View`](../../crates/runtime/runtime/src/store/device.rs) 로 받는다: buffer, 첫 칸, 그리고 축마다 크기와 이웃 칸까지의 거리. 장치가 보지 않는 것:

- **덧댄 칸**: view 에는 실제 칸만 있고, 0 은 실행기가 쓴다.
- **칸을 옮기기만 하는 명령**: `copy`, `rename`, `unflatten`, `flatten`, `select`, `cut`, `pad`, `trim` 은 같은 칸을 다르게 본다. 결과에 덧댄 칸이 있거나 칸의 순서가 달라지면 베낀다. `join` 은 피연산자마다 한 번씩 베낀다.
- **통신**: 다른 장치로 가는 값은 읽어서 보내고, 받은 쪽에서 쓴다.

[`f32-memory`](../../examples/f32-memory) 가 그런 장치다. 메모리가 값마다 `Vec<f32>` 하나라서 어느 컴퓨터에서나 돈다. 아래는 그 `add` 다. 피연산자에 없는 축에서는 `over` 가 같은 칸을 다시 쓴다:

```rust
fn run(&mut self, c: &Compute, x: &[View], y: &[View]) -> Result<(), Reason> {
    let y = &y[0];
    let over = |k: usize, axes: &[Along]| -> Result<Vec<f32>, Reason> { Ok(self.cells(&x[k].over(axes)?).collect()) };
    let made: Vec<f32> = match c.op.mnemonic() {
        "add" => over(0, &y.axes)?.iter().zip(over(1, &y.axes)?).map(|(a, b)| a + b).collect(),
        …
    };
    self.put(y, made);
    Ok(())
}
```

`add` 라면 `over` 가 `[0, 1]` 이라고 말한다: 결과의 칸을 피연산자의 그 칸이 있던 자리에 써도 된다는 뜻이다. 실행기는 이 가운데 뒤에서 아무도 (다른 이름으로도) 읽지 않고, 타입과 모양과 메모리가 결과와 같은 첫 번째 것을 쓴다.

이런 장치는 제 메모리의 타입으로 계산하므로 끝자리가 CPU backend 와 다르다. 어떤 원소 타입이 있는지는 `codec` 이 말한다: `f32-memory` 는 `f64` 가 있는 프로그램을 시작하기 전에 거절한다. `check_rules` 는 `Device` 도 받고, 원소 타입에 맞는 만큼의 차이를 허용한다.

**메모리가 여럿일 때.** 토폴로지는 장치 하나에 메모리를 여럿 줄 수 있다 ([SPEC 3.10](../../SPEC.md#310-memory-provisional)). 기본 메모리 말고 어떤 이름의 메모리가 있는지는 `Device::memories` 가 말한다. 그 밖의 메모리에 있는 값이 있으면 프로그램을 시작하기 전에 거절한다. 이름은 토폴로지를 쓰는 사람이 고르므로, 장치를 만들 때 받는 것이 좋다: `Single::with("scratch", 512 << 10)`.

- `open` 은 토폴로지의 `memory` 줄마다 `Share` 를 하나 받는다: 그 줄과, 그 메모리를 함께 쓰는 장치의 수. 크기를 그 수로 나눈 `Share::bytes` 가 이 장치가 써도 되는 몫이다. `Share::find(shares, None)` 은 기본 메모리의 것이다. 값을 둘 자리가 없으면 `share.room(used, more)` 가 메모리의 이름과 크기를 말하는 오류를 준다. 장치가 실제로 가진 것이 더 적으면 그것도 지켜야 한다. `memory` 줄이 없으면 `Share` 도 없다. 혼자서도 몫보다 큰 값은 장치에 묻지 않고 시작하기 전에 거절한다.
- `make` 는 어느 메모리인지를 `room.memory` 로 받는다. 자리가 없으면 그 오류로 멈추고, 다른 장치들도 알게 된다. 검증기는 값의 크기를 더해 보았을 뿐이라 (ME4), 위반이 없는 프로그램에서도 생길 수 있다.
- 값이 다른 메모리로 갈 때는 실행기가 늘 베낀다. `pad` 와 `trim` 도 그렇다. 이름 있는 메모리에서는 값의 한 조각도 베낀다. 그러지 않으면 나머지가 검증기가 센 것보다 오래 남는다.
- 명령이 어느 메모리를 읽어도 되는지는 장치가 말한다. `f32-memory` 는 둘째 메모리가 있으면 `matmul`, `mul`, `add` 를 거기서만 계산한다. 다른 프로그램은 시작하기 전에 거절하고, 계산할 때 값이 정말 어디 있는지 다시 본다.

둘째 메모리는 크기가 정해진 `Vec<f32>` 하나다. 예제의 프로그램 `f32-scratch` 가 이것을 가진 장치다: `--device-program core=<파일>`.

제 메모리가 없는 `Backend` 는 CPU backend 와 표 `moonlet_cpu::kernels` 처럼 `imitates_memories` 에 그렇다고 답할 수 있다 (`Kernels::imitate_memories`). 그러면 타입이 무엇이라 하든 모든 값이 호스트의 메모리에 있다. 결과는 맞지만, 크기와 시간은 실제가 아니라고 쓰는 사람에게 알려야 한다.

아직 안 되는 것: 호스트를 거치지 않는 통신.

## 통신 방법 더하기

*transport* 는 통신하는 방법이다. [`moonlet_runtime::Transport`](../../crates/runtime/runtime/src/exchange/transport.rs) 를 구현한 crate 로 만든다. 명령 줄 도구는 늘 `moonlet-tcp` 를 쓰고, 고르는 옵션은 아직 없다.

## 컴파일러 pass 더하기

컴파일러는 pass 를 늘어놓은 것이고, 직접 짠 프로그램은 그 사이에 pass 를 더 넣을 수 있다. [`drop-unread`](../../examples/drop-unread) 는 아무도 읽지 않는 결과를 내는 명령을 지우는 pass 의 crate 다.

```rust
let mut passes = moonlet_compile::Pipeline::standard();
passes.insert_after("lower", drop_unread::DropUnread).unwrap();
```

pass 사이에 어떤 IR 들이 있는지는 [moonlet-compile (영어)](../../crates/compiler/compile/README.md#in-rust) 에 있다.

## 라이브러리 쓰기

```toml
[dependencies]
moonlet = { path = "<저장소>/crates/moonlet" }
```

[`inspect.rs`](../../crates/moonlet/examples/inspect.rs) 는 IR 파일을 읽어 검사하고, 바이너리마다 하는 일을 출력한다. 중심은 이것이다.

```rust
    let system = System::parse(&path, &text)?;
    …
    for placed in &system.program.instrs {
        let made = &placed.instr.out;
        println!("{}: {} makes {} : {}", placed.binary, placed.instr.op.mnemonic(), made.name, made.ty);
    }
    let report = verify_system(&system)?;
```

```console
$ cargo run -q -p moonlet --example inspect -- examples/matmul-2-chips.system.moonlet
chip: load makes x : {tok:8, hidden:4/chip} f64
chip: load makes W : {hidden:4/chip, ffn:16} f64
chip: matmul makes y.p : {tok:8, ffn:16} f64 +chip
nvswitch: all_reduce makes y : {tok:8, ffn:16} f64 ^
returns y, 0 violations
```

IR 을 만들어 내려면 타입을 채워 출력한다. `System::new` 가 명령을 정식 차례로 놓는다. `verify::transfer` 는 입력의 꼴에서 명령의 출력 상태를 낸다. 전체 API 는 `cargo doc --open` 으로 본다.

## Crate 들

```text
crates/
  moonlet/    IR: 타입, 읽기, 쓰기, 토폴로지, 검증기
  frontend/   모델을 쓰고 읽기
    logical/  logical 파일을 읽고 검사하고 풀어 낸다
    python/   logical 파일을 쓰는 Python 패키지
  compiler/   장치의 프로그램 만들기
    compile/  모델, 토폴로지, 배치 → 시스템
    same/     시스템이 모델이 말하는 것을 계산하는가
    follow/   PyTorch 프로그램이 시스템이 말하는 대로 했는가
    split/    시스템 → 장치마다 프로그램 하나
    cost/     명령마다의 사실, 어림한 시간
  runtime/    장치 하나의 프로세스
    runtime/  장치 프로그램 하나를 돌린다. 인터페이스 Backend, Device, Transport
    device/   프로그램을 둘러싼 것: 옵션, 만남, 결과
    tcp/      transport 하나: 컴퓨터 한 대 안의 TCP
  backend/    장치 한 종류에서 계산하기
    cpu/      backend 하나: 계산 명령 모두, 단순한 반복문으로
    codegen/  장치 프로그램 → Rust 소스와 실행 파일
  tools/      명령 줄 도구
  utils/      여러 crate 가 함께 쓰는 작은 것
```

`crates/backend/cpu` 의 패키지 이름은 `moonlet-cpu` 이고 나머지도 같다. `crates/tools` 와 `crates/utils` 는 `moonlet-tools` 와 `moonlet-utils` 다. 이들을 둘러싼 폴더는 crate 가 아니라, 무엇이 함께 있는지만 말한다.

`moonlet` 은 다른 crate 를 모른다. `moonlet-logical` 은 이름, 수, 원소 타입을 `moonlet` 에서 가져오고, 둘을 잇는 것은 `moonlet-compile` 이다. `moonlet-same` 도 그 둘을 쓰지만 컴파일러는 쓰지 않는다. 컴파일러의 잘못을 찾는 것이기 때문이다. `moonlet-follow` 는 기록을 `moonlet-same` 의 식과, 그룹을 `moonlet-split` 의 그룹과 맞댄다. `moonlet-split` 은 `moonlet` 만, `moonlet-runtime` 은 그 둘을 쓴다. `moonlet-cpu` 와 `moonlet-tcp` 는 `moonlet-runtime` 의 인터페이스를 구현하므로 다른 backend 나 transport 로 바꿀 수 있다. 만들어진 소스는 `moonlet-device` 에만 의존하고, 다른 종류의 장치를 맡는 프로그램도 이것을 쓴다. `moonlet-tools` 에는 아무것도 의존하지 않아야 한다. `moonlet-utils` 는 거꾸로다. 아무것에도 의존하지 않고, 프로그램이 무엇인지 모른다. `moonlet` 의 타입에 딸린 것은 거기에 두지 않고 그 타입의 메서드로 한다.

crate 를 더하는 법:

1. `crates/<묶음>/<이름>/` 을 만들고 패키지 이름을 `moonlet-<이름>` 으로 한다. 네 묶음 안의 것은 모두 workspace 에 든다.
2. 그 `Cargo.toml` 에서 공통 칸을 물려받고 (`version.workspace = true`, `edition`, `rust-version`, `license`, `publish` 도 같게), `moonlet.workspace = true` 로 core 에 의존한다.
3. `LICENSE` 를 복사해 넣는다. 그래야 포장한 crate 에 들어간다. 짧은 `README.md` 도 하나 준다.

바깥 라이브러리는 parser 의 `winnow`, 짧은 이름의 `smol_str`, 컴파일러의 스레드에 쓰는 `rayon`, Python 패키지의 `pyo3` 다.

고친 것을 넣기 전에는 모든 시험이 통과해야 한다.

```bash
cargo nextest run --workspace  # https://nexte.st; or: cargo test --workspace
```

앞으로 있을 수 있는 crate 는 다른 backend 와 transport, MLIR 다리다. 지금은 하나도 없다.
