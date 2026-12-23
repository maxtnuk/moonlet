# moonlet-cost: 명령마다의 사실과 예상 시간

[English](README.md)

Moonlet 시스템 IR 파일을 읽어 명령마다의 **사실**을 뽑고, **시간은 사용자가 짠 모델**이 정한다. 나오는 시간은 모두 **예상**이다. [얼마나 틀리는지](#잰-시간과-맞대기) 는 CPU 하나에서만 쟀다. 명령 하나씩의 시간만 다루고, 통신끼리 겹치는 것과 전체 걸리는 시간은 다루지 않는다.

```bash
# crates/compiler/cost 에서
cargo build
T=../../../target/debug/moonlet-cost
$T --constants example.constants tests/ir/ffn-node-chip.system.moonlet tests/ir/ffn-chip-node.system.moonlet   # 파일마다 표, 둘 이상이면 비교표
$T --facts tests/ir/ffn-node-chip.system.moonlet | python3 examples/model.py                                   # 사실만 JSON 으로
```

- 바이트는 파일에서 값마다 적힌 원소 타입에서 나온다. 이 두 파일의 `bf16` 은 칸 하나가 2 바이트다. 다른 타입이면 얼마인지 보려면 파일의 타입을 바꾼다.
- `example.constants` 의 값은 예시일 뿐이다. 잰 것도 제품 표에서 옮긴 것도 아니다. 제 하드웨어의 값으로 바꾼다.

## 모델 짜는 법

`CostModel` 의 두 함수를 채운다. 이 crate 는 고치지 않는다. 다 짠 예는 `examples/tree.rs` 다 (`cargo run --example tree -- <파일> …`).

```rust
use moonlet_cost::{models::slowest, *};

struct Mine;
impl CostModel for Mine {
    fn compute(&self, f: &ComputeFacts) -> Result<Seconds, NoTime> {
        Ok(f.muls.ok_or("no multiplication count")? as f64 / 1e14)
    }
    fn comm(&self, f: &CommFacts) -> Result<Seconds, NoTime> {
        Ok(slowest(&f.links, f.bytes_in as f64)?) // 가장 늦게 끝나는 연결: 바이트 × 함께 쓰는 수 ÷ bw
    }
}
// table::instrs(이름, &facts(&system)?, &[("mine", &Mine)]), table::compare(…)
```

시간을 정할 수 없으면 `Err(까닭)` 을 낸다. 표에는 `—` 로 나오고 합계 옆에 그런 명령의 수가 적힌다.

Rust 를 쓰지 않으면 `--facts` 의 JSON 을 읽는다. 칸 이름은 아래와 같고, 없는 값은 `null` 이다 (`examples/model.py`).

## 사실

| 계산 | |
|---|---|
| `kind` | 명령 이름 |
| `bytes_read`, `bytes_written` | 장치 하나가 읽고 쓰는 바이트. 덧댄 칸을 넣어 센다. `load` 는 바깥에서 읽으므로 읽음 0 |
| `muls` | 장치 하나의 곱셈 횟수. `rmsnorm`, `rmsnorm_apply`, `softmax`, `silu` 는 없음 (나눗셈, 제곱근, 지수가 섞임) |

| 통신 | |
|---|---|
| `kind` | `all_reduce`, `all_gather`, `scatter`, `broadcast`, `send`, `switch_reduce` |
| `bytes_in`, `bytes_out` | 장치 하나가 넣는 값과 받아 드는 값의 바이트. 덧댄 칸을 넣어 센다 |
| `group_size`, `groups` | 묶음 하나의 장치 수, 동시에 하는 묶음 수 |
| `links` | 지나는 연결: `kind`, `bw` (한 방향 GB/s, 모르면 없음), `sharing` (이 연결의 이 방향을 함께 쓰는 묶음 수), `count` (이런 연결의 수, 방향마다 셈) |
| `shape` | 묶음이 한 level 의 장치 모두일 때: `switch`, 또는 level 줄의 `ring` · `line` · `full`. 단계, level 의 일부, `send` 에는 없음 |
| `order` | 합의 `order=`, 글에 적힌 대로: `[0 1 2 3]`, `[[0 1] [2 3]]`, `any`. 더하지 않는 명령에는 없음 |

연결 하나가 몇 바이트를 나르는지는 방식 (ring, tree) 에 달려서 사실에 없다.

연결의 bw 는 소수도 된다. 1 Gb/s 이더넷은 0.125 GB/s 를 나른다:

```text
level pod = node × 2  eth bw=0.125
```

두 묶음이 연결 하나를 함께 쓰고 장치마다 상대에게서 128 바이트를 받는 `all_gather` 는 아래의 ring 식으로 128 × 2 ÷ (0.125 × 10⁹) = 2.048e-6 초다. JSON 에서 이 연결은 `{"kind": "eth", "bw": 0.125, "sharing": 2, …}` 다.

길은 shortest widest path 다: 가장 느린 연결이 가장 빠른 길, 그 가운데 가장 짧은 길, 그 가운데 원소 이름 차례로 첫 길.

묶음은 글의 `group=` 이 아니라 실제로 풀리는 자릿수로 센다. `+chip⟨4⟩` 만 남은 값의 `group=chip` 은 chip 이 8 개여도 4 개씩이다.

규칙을 어긴 글, 크기를 모르는 축, 묶음마다 장치 수가 다른 topology 는 까닭을 말하고 멈춘다.

## 정해지지 않은 것

다음은 임시로 고른 것이다. 맞는지 확인되지 않았고 바뀔 수 있다.

1. **묶음이 지나는 연결.** 장치가 셋 이상이면 묶음의 길이 하나로 정해지지 않는다. ring 의 차례를 고르지 않으려고, 묶음 안 모든 두 장치의 양쪽 길을 합친 것으로 센다. `scatter`, `broadcast` 는 root 에서 나가는 길만, `send` 는 보내는 쪽에서 받는 쪽으로만 센다.
2. **한 묶음이 같은 연결을 여러 번 지나는 것**은 `sharing` 에서 흐름 하나로 센다. 그런 topology 에서는 예상이 실제보다 짧을 수 있다.
3. **bw 없는 연결**은 빠르기를 견줄 수 없다. bw 있는 연결만으로 이어지면 그 길을 쓰고, 아니면 모든 연결에서 가장 짧은 길을 쓴다. 그 연결의 `bw` 는 없음으로 나온다.
4. **나란한 연결.** 같은 두 원소를 잇는 연결이 여럿이면 종류 이름 차례로 첫 것 하나만 쓴다.
5. **`switch_reduce`** 의 길도 같은 규칙으로 센다. 이 명령만의 식을 가진 모델은 들어 있지 않다.

## 예시 모델

| | 통신 | 계산 |
|---|---|---|
| `Basic` | 지연 + 바이트 × `sharing` ÷ bw. 바이트는 `Ring` 과 같음. 지연은 명령마다 한 번, 지나는 연결 종류 가운데 가장 큰 것 | 곱셈 시간과 메모리 시간 가운데 긴 쪽. 상수에 `bytes_per_s.<명령>` 줄이 있으면 바이트 ÷ 그 값. `load` 는 그 줄이 없으면 시간 없음 |
| `Ring` | 지연 없음. `order=any` 이거나 장치가 둘인 `all_reduce` 2(k−1)/k·S, `all_gather` (k−1)/k·S (S 는 값의 크기, `all_gather` 는 모은 뒤). 셋 이상의 `ring` 에서는 그 반, `full` 에서는 2/k·S 와 1/k·S. 장치가 셋 이상이고 차례가 목록인 `all_reduce` 는 [아래](#약속한-차례는-더-든다). 다른 통신은 식이 없음 | 다루지 않음 |
| `examples/tree.rs` | 차례와 상관없이 이진 나무로 모으고 퍼뜨림 | 다루지 않음 |
| `examples/model.py` | `Basic` 과 같은 꼴, JSON 만 읽음 | 다루지 않음 |

모양이 바이트를 바꾸는 까닭: 스위치나 `line` 에서는 데이터가 고리 하나를 돈다 (줄에서는 끝에서 처음으로 돌아오는 길이 같은 연결의 반대 방향을 쓴다). `ring` 은 방향마다 고리 하나씩, 데이터를 반씩 나른다. `full` 에서는 장치마다 자기 몫 1/k 를 다른 장치에 바로 보낸다.

### 약속한 차례는 더 든다

`moonlet compile` 은 모든 합에 `order=[0 1 2 3]` 같은 목록을 적으므로, 기본이 느린 쪽이다. 목록을 지키려고 `moonlet run` 에서는 묶음의 첫 장치가 모든 값을 받아 더하고, 합을 다른 장치마다 보낸다. 그러면 그 장치의 연결은 한 방향으로 (k−1)·S 바이트를 나른다. 장치 4 개, S = 1024 바이트면 목록은 3072 바이트, ring 으로 하는 `order=any` 는 1536 바이트다. 그러니 마지막 자리가 상관없으면 `order=any` 를 적는다. `ring` 에서 가장 바쁜 연결은 ⌊k/2⌋·S, `full` 에서는 S 를 나른다. 장치 둘은 더하는 길이 하나뿐이고, 스위치가 더하는 것 (`switch_reduce`) 은 차례가 무엇이든 예상이 같다.

- **바이트는 센 것이지 시간을 잰 것이 아니다.** 시험 하나가 TCP 로 이은 장치 4 개의 바이트를 센다. 목록은 식대로 3072 다.
- **ring 의 식은 ring 으로 하는 transport 의 것이다.** `Transport` 에 들어 있는 collective 는 `order=any` 도 첫 장치에 모으고, 같은 시험이 거기서도 3072 를 센다. 1536 은 자기 `all_reduce` 가 ring 인 transport 에서만 맞다. `all_gather` 도 거기서는 첫 장치를 거치지만, 예상은 늘 ring 의 것이다.
- **시간은 두 배까지 더 걸릴 수 있다.** 첫 장치는 값을 다 받은 뒤에 합을 보내므로, 연결의 두 방향이 함께 바쁘지 않다. 식은 한 방향만 센다.
- **여러 level 에 걸친 묶음** 에서는 모든 연결이 첫 장치의 연결만큼 나른다고 친다. 노드 사이의 연결은 그보다 적게 나른다.

## 잰 시간과 맞대기

`Basic` 을 `moonlet time` 과 맞댔다. 데스크톱 CPU 하나와 그 loopback 네트워크에서 명령 하나짜리 프로그램과 행렬 곱을 쟀고, 상수는 그 컴퓨터에 맞췄다. 다른 프로그램도 돌고 있어서 여러 번 잰 것 가운데 가장 작은 값을 썼다. GPU 나 진짜 네트워크에 대해서는 아무것도 말하지 않는다.

- **상수는 재서 넣어야 한다.** `example.constants` 의 값으로는 계산 시간이 많게는 3000 배 짧게 나온다.
- **`softmax` 와 `silu` 에는 따로 속도가 있어야 한다.** 곱셈 수가 없어 메모리 시간만 치면 11 배, 4.5 배 짧다. `bytes_per_s.softmax` 와 `bytes_per_s.silu` 를 적으면 16384 칸부터 `softmax` 는 2 %, `silu` 는 3 % 안으로 맞았다.
- **`matmul` 의 모양은 사실에 없다.** 곱셈이 똑같이 262144 번인데 8×64×512 는 36 µs, 512×512×1 은 1396 µs 였다. 그 CPU 는 결과의 마지막 축을 따라갈 때 빠르다.
- **파일에 흩어진 조각의 `load`** 도 사실에 없다. 조각의 부분들이 4 KiB 보다 멀리 떨어져 있으면 하나씩 읽는다.
- **원소 타입.** CPU 는 모두 `f64` 로 계산하고 반올림한다. 그래서 `f32` 는 두 배 빠르지 않고 오히려 느렸다.
- **작은 명령** 은 아무리 작아도 1–2 µs 걸린다. 식에는 이것이 없다.

**두 계획 가운데 어느 쪽이 빠른가?** 곱이나 `softmax` 를 나누는 방법 둘을 짝지어 10 % 넘게 다른 83 쌍을 보니, 예상의 합은 65 쌍을 맞히고 7 쌍은 같다고 했고 11 쌍은 틀렸다. 예상이 가장 짧은 계획은 가장 빠른 계획보다 많아야 1.5 배 걸렸다. `bytes_per_s.load` 가 없으면 63, 10, 10 쌍이고 3.3 배였다.

## 배치 둘의 비교 (예상)

식과 topology 는 같고 (`node 2 × chip 2`, nvswitch 900, ib 50) ffn 을 나누는 자릿수 차례만 다르다. 위 첫 명령이 낸 글의 끝부분이다.

- (1) tests/ir/ffn-node-chip.system.moonlet
- (2) tests/ir/ffn-chip-node.system.moonlet

| binary | kind | (1) count | (2) count | (1) basic estimate (s) | (2) basic estimate (s) | (1) ring estimate (s) | (2) ring estimate (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chip | load | 2 | 2 | — | — | — | — |
| chip | matmul | 1 | 1 | 8.000e-11 | 8.000e-11 | — | — |
| ib | all_gather | 1 | 1 | 5.005e-6 | 5.003e-6 | 5.120e-9 | 2.560e-9 |
| nvswitch | all_gather | 1 | 1 | 1.000e-6 | 1.000e-6 | 7.111e-11 | 1.422e-10 |
| total |  | 5 | 5 | 6.005e-6 (+ 2 without a time) | 6.003e-6 (+ 2 without a time) | 5.191e-9 (+ 3 without a time) | 2.702e-9 (+ 3 without a time) |

(2) 는 조각이 작을 때 느린 ib 를 먼저 지나, ring 의 식으로 ib 시간이 반이다. 이 작은 크기에서는 지연이 거의 전부라 basic 모델의 합계는 거의 같다.

## 라이선스

Apache-2.0. `LICENSE` 를 본다.
